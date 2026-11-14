"""Embedding execution coordinator (Day 7, Phase E1): embeds the pending chunks of ONE paper.

It only connects existing parts, without changing them:
  EmbeddingRepository.pending_batch / save_results (Phase C), embed_chunks (Phase D),
  EmbeddingProviderHolder (Phase D).

One run, for one (paper_id, owner_id) scope:

  scope check   short transaction, BEFORE the paper lock (E6): the paper must exist, belong to
                the owner and be 'processed'. A stranger gets NotFoundError without the lock
                ever being tried, so they cannot learn whether a run is in progress.
  paper lock    see "One run per paper at a time" below; then the scope is checked AGAIN inside
                the lock (the paper may have changed in between), and the paper's processed_at
                is remembered as the run's snapshot.
  loop:
    R  read       short REPEATABLE READ transaction: re-check the paper against the snapshot (E5),
                  then pending_batch(limit=batch_size, after=cursor, paper_id, owner_id), both in
                  ONE database snapshot -> committed and CLOSED before any model work
    I  infer      worker thread (asyncio.to_thread), NO database session open:
                  holder.get() (loads the model on first use) + embed_chunks()
    W  write      new short transaction: validate every record, save_results(), COMMIT;
                  any exception -> ROLLBACK of this batch only (earlier batches stay committed)
    progress      after the COMMIT, with no transaction open: one INFO log line and the optional
                  on_batch callback (E5)
    cursor        = (paper_id, chunk_index) of the last chunk read, so a chunk recorded as
                  'failed' in this run is not read again in this run (no retry loop)
  stop          no pending chunk left | max_batches reached | model unavailable | database error
                | the paper changed (E5)

Bounded retries (E3): a chunk is tried at most max_attempts times in total, across runs
(EMBEDDING_MAX_ATTEMPTS, default 3). paper_chunk_embeddings.attempts counts saved outcomes (first
save = 1, every later save to a non-embedded row +1). A 'failed' row with attempts >= max_attempts
is EXHAUSTED: it stays 'failed' (no new status, no migration), is no longer read as pending, and
is reported in EmbeddingRunResult.exhausted. Rolled-back batches never change attempts.
reset_exhausted() (E6) deletes the exhausted rows of one paper so its chunks can be tried again.

One run per paper at a time (E3): the whole run holds a PostgreSQL session-level advisory lock
for the paper, taken without waiting (pg_try_advisory_lock) on a DEDICATED connection in
AUTOCOMMIT mode, so it never holds a transaction open. A second run for the same paper raises
ConflictError before reading anything; other papers are unaffected. The lock connection is never
returned to the pool: after an explicit unlock it is invalidated (closed), so even if the unlock
fails, or the process dies, PostgreSQL drops the lock with the connection. status() only LOOKS
at pg_locks; it never takes the lock.

The paper changed (E5): stopped_reason = 'paper_changed' when, during the run, the paper was
deleted, is no longer 'processed' (a re-extraction is running), was re-extracted (processed_at
differs from the snapshot), or chunks read by the run vanished before their batch was saved.
Committed batches are kept; paper_chunks are never restored or modified.

Two kinds of numbers (E5):
  * per-run counters (EmbeddingRunResult.discovered ... batches_processed, EmbeddingProgress):
    what THIS run read and committed;
  * paper-state counters (EmbeddingRunResult.remaining_pending / exhausted, EmbeddingStatus):
    the paper's rows in the database at the moment they were counted, whatever runs wrote them.

Counts in the result come only from COMMITTED writes: a batch whose transaction is rolled
back adds nothing. Never touched: paper_chunks, paper text, existing 'embedded' rows (the
repository's guards: paper status, text sha256, ON CONFLICT ... WHERE status <> 'embedded').

There is no all-papers mode: every operation takes one paper_id AND its owner_id. The API (Phase E8,
app/api/v1/endpoints/embeddings.py) calls run_for_paper and status for the authenticated owner;
no CLI (Phase E9) or startup hook calls this yet.
"""

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.config import (
    EMBEDDING_BATCH_SIZE_MAX,
    EMBEDDING_BATCH_SIZE_MIN,
    EMBEDDING_MAX_ATTEMPTS_DEFAULT,
    EMBEDDING_MAX_ATTEMPTS_MAX,
    EMBEDDING_MAX_ATTEMPTS_MIN,
    Settings,
)
from app.core.exceptions import ConflictError, NotFoundError
from app.models.paper import Paper
from app.models.paper_chunk_embedding import EMBEDDING_STATUSES
from app.repositories.embedding_repository import (
    EmbeddingRecord,
    EmbeddingRepository,
    EmbeddingStatusCounts,
    PendingChunk,
    validate_record,
)
from app.repositories.paper_repository import PaperRepository
from app.services.embedding_batch import embed_chunks
from app.services.embedding_provider import EmbeddingModelUnavailable, EmbeddingProvider, EmbeddingProviderHolder

logger = logging.getLogger(__name__)

# Advisory-lock key per paper: a 64-bit hash of this namespace + the paper id.
_LOCK_NAMESPACE = "synthora:embedding-run:"
_TRY_LOCK_SQL = text("SELECT pg_try_advisory_lock(hashtextextended(:key, 0))")
_UNLOCK_SQL = text("SELECT pg_advisory_unlock(hashtextextended(:key, 0))")
# Is the lock for this key held by anyone? Read-only: it looks at pg_locks and never takes the
# lock. A bigint advisory key appears as classid = high 32 bits, objid = low 32 bits, objsubid = 1.
_LOCK_HELD_SQL = text(
    "SELECT EXISTS (SELECT 1 FROM pg_locks WHERE locktype = 'advisory' AND granted AND objsubid = 1 "
    "AND database = (SELECT oid FROM pg_database WHERE datname = current_database()) "
    "AND classid = ((hashtextextended(:key, 0) >> 32) & 4294967295)::oid "
    "AND objid = (hashtextextended(:key, 0) & 4294967295)::oid)"
)

StopReason = Literal["completed", "batch_limit", "model_unavailable", "database_error", "paper_changed"]
# What changed, when stopped_reason = 'paper_changed' (EmbeddingRunError.code, stage 'scope').
PaperChange = Literal["paper_missing", "paper_not_processed", "paper_reextracted", "chunks_changed"]

_PAPER_CHANGE_MESSAGES: dict[str, str] = {
    "paper_missing": "the paper was deleted during the run",
    "paper_not_processed": "the paper is no longer processed (a re-extraction is running)",
    "paper_reextracted": "the paper was re-extracted during the run",
    "chunks_changed": "chunks read by this run changed or were removed before they were saved",
}

ProgressCallback = Callable[["EmbeddingProgress"], None]


@dataclass(frozen=True, slots=True)
class EmbeddingRunError:
    """Why a run stopped early. Messages never contain chunk text or local paths."""

    stage: Literal["model", "read", "write", "scope"]
    code: str  # model: EmbeddingModelUnavailable.code; read/write: exception class; scope: PaperChange
    message: str


@dataclass(frozen=True, slots=True)
class EmbeddingRunResult:
    """Summary of one run.

    Per-run counters (this run only, COMMITTED batches only): embedded, skipped, failed,
    already_embedded, vanished, batches_processed. discovered = chunks READ by this run; when the
    run stops on a model or database error, the batch being processed was read but never saved,
    so then discovered = embedded + skipped + failed + already_embedded + vanished + that
    batch's chunks (otherwise the two sides are equal).

    Paper-state counters (the database after the run, whatever runs wrote it): remaining_pending,
    exhausted. None when they could not be counted (database error).
    """

    paper_id: uuid.UUID
    embedding_config: str
    discovered: int  # pending chunks read in this run (see above)
    embedded: int  # committed rows with status 'embedded'
    skipped: int  # committed rows with status 'skipped' (too_long or empty)
    failed: int  # committed rows with status 'failed' (retried by a later run until exhausted)
    already_embedded: int  # a valid embedding already existed and was kept unchanged
    vanished: int  # chunk deleted/changed or paper no longer 'processed' between read and write
    batches_processed: int  # batches whose write transaction committed
    stopped_reason: StopReason
    # Chunks a new run would pick up: no row yet, or 'failed' with attempts left. None if unknown.
    remaining_pending: int | None
    error: EmbeddingRunError | None = None
    duration_ms: int = 0
    exhausted: int | None = None  # 'failed' rows that used all max_attempts (never retried); None if unknown


@dataclass(frozen=True, slots=True)
class EmbeddingBatchCounts:
    """Committed outcomes, by kind. Counts only: never chunk text or vectors."""

    embedded: int = 0
    skipped: int = 0
    failed: int = 0
    already_embedded: int = 0
    vanished: int = 0


@dataclass(frozen=True, slots=True)
class EmbeddingProgress:
    """Passed to the on_batch callback after a batch has COMMITTED (per-run counters only)."""

    paper_id: uuid.UUID
    batch_number: int  # 1-based; equals the run's committed batches so far
    chunks_in_batch: int  # chunks read for this batch
    batch: EmbeddingBatchCounts  # this batch's committed outcomes
    run_discovered: int  # chunks read by the run so far
    run_totals: EmbeddingBatchCounts  # the run's committed outcomes so far, this batch included
    elapsed_ms: int  # since the run started (inside the paper lock)


@dataclass(frozen=True, slots=True)
class EmbeddingStatus:
    """Read-only snapshot of one paper's embedding state (paper-state counters), also the dry run:
    would_process is what a run started now would read. Taken without the paper lock and without
    loading the model, so run_in_progress may change right after it is read."""

    paper_id: uuid.UUID
    embedding_config: str
    paper_status: str  # uploaded | processing | processed | failed
    total_chunks: int
    embedded: int
    skipped_too_long: int
    skipped_empty: int
    retryable_failed: int  # 'failed' with attempts < max_attempts: a run retries these
    exhausted: int  # 'failed' with attempts >= max_attempts: only reset_exhausted() frees them
    not_attempted: int  # no row yet for this embedding configuration
    remaining_pending: int  # not_attempted + retryable_failed
    would_process: int  # remaining_pending if the paper is 'processed', else 0 (a run is refused)
    max_attempts: int
    run_in_progress: bool  # an embedding run holds this paper's lock right now
    model_files_present: bool  # the model files exist (not loaded, not hashed)

    @property
    def skipped(self) -> int:
        return self.skipped_too_long + self.skipped_empty

    @property
    def failed(self) -> int:
        return self.retryable_failed + self.exhausted


@dataclass(frozen=True, slots=True)
class _PaperState:
    retryable_failed: int
    exhausted: int
    not_attempted: int

    @property
    def remaining_pending(self) -> int:
        return self.not_attempted + self.retryable_failed


@dataclass(slots=True)
class _Totals:
    discovered: int = 0
    embedded: int = 0
    skipped: int = 0
    failed: int = 0
    already_embedded: int = 0
    vanished: int = 0
    batches: int = 0

    def counts(self) -> EmbeddingBatchCounts:
        return EmbeddingBatchCounts(self.embedded, self.skipped, self.failed, self.already_embedded, self.vanished)


@dataclass(frozen=True, slots=True)
class _Snapshot:
    """The paper as the run first saw it inside the lock; a re-extraction changes processed_at."""

    processed_at: datetime | None


class EmbeddingService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        holder: EmbeddingProviderHolder,
        *,
        batch_size: int,
        max_attempts: int = EMBEDDING_MAX_ATTEMPTS_DEFAULT,
    ) -> None:
        if not EMBEDDING_BATCH_SIZE_MIN <= batch_size <= EMBEDDING_BATCH_SIZE_MAX:
            raise ValueError(
                f"batch_size must be between {EMBEDDING_BATCH_SIZE_MIN} and {EMBEDDING_BATCH_SIZE_MAX}"
            )
        if not EMBEDDING_MAX_ATTEMPTS_MIN <= max_attempts <= EMBEDDING_MAX_ATTEMPTS_MAX:
            raise ValueError(
                f"max_attempts must be between {EMBEDDING_MAX_ATTEMPTS_MIN} and {EMBEDDING_MAX_ATTEMPTS_MAX}"
            )
        self._session_factory = session_factory
        self._holder = holder
        self._batch_size = batch_size
        self._max_attempts = max_attempts
        self._config = holder.spec.config_key

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        session_factory: async_sessionmaker[AsyncSession],
        holder: EmbeddingProviderHolder,
    ) -> "EmbeddingService":
        """The shared way to build the service (API and CLI): EMBEDDING_BATCH_SIZE and
        EMBEDDING_MAX_ATTEMPTS come from the settings."""
        return cls(
            session_factory,
            holder,
            batch_size=settings.embedding_batch_size,
            max_attempts=settings.embedding_max_attempts,
        )

    # --- public operations ---------------------------------------------------------------------------

    async def run_for_paper(
        self,
        paper_id: uuid.UUID,
        owner_id: uuid.UUID,
        *,
        max_batches: int | None = None,
        on_batch: ProgressCallback | None = None,
    ) -> EmbeddingRunResult:
        """Embed the pending chunks of one of the owner's processed papers.

        on_batch, if given, is called on the event loop after every COMMITTED batch, with no
        database transaction open, with an EmbeddingProgress (counts only). It must be quick and
        must not block. If it raises an Exception, that is logged (class name only) and the run
        continues; committed batches are never affected.

        Raises NotFoundError (missing or not the owner's; checked BEFORE the paper lock is tried),
        ConflictError (not 'processed', or another run for this paper is in progress), ValueError
        (bad arguments). Model unavailability, database errors and a paper that changed stop the
        run and are reported in the result; anything unexpected is logged and re-raised. The
        paper lock is released in every case.
        """
        _check_ids(paper_id, owner_id)
        if max_batches is not None and max_batches < 1:
            raise ValueError("max_batches must be at least 1")
        await self._check_scope(paper_id, owner_id)  # before the lock: strangers never reach it
        async with self._paper_lock(paper_id):
            return await self._locked_run(paper_id, owner_id, max_batches, on_batch)

    async def status(self, paper_id: uuid.UUID, owner_id: uuid.UUID) -> EmbeddingStatus:
        """Read-only status and dry run for one of the owner's papers, in any paper status.

        One short read-only transaction; no paper lock is taken (pg_locks is only read), the
        model is neither loaded nor hashed, and nothing is written. Raises NotFoundError for a
        missing paper or one that is not the owner's.
        """
        _check_ids(paper_id, owner_id)
        async with self._read_transaction() as session:
            paper = await PaperRepository(session).get_owned(paper_id, owner_id)
            if paper is None:
                raise NotFoundError("Paper not found.")
            counts = await EmbeddingRepository(session).status_counts_owned(paper_id, owner_id, self._config)
            in_progress = bool(
                (await session.execute(_LOCK_HELD_SQL, {"key": _lock_key(paper_id)})).scalar_one()
            )
            paper_status = paper.status
        model_files_present = await asyncio.to_thread(self._holder.files_present)  # two stat() calls
        state = self._paper_state(counts)
        return EmbeddingStatus(
            paper_id=paper_id,
            embedding_config=self._config,
            paper_status=paper_status,
            total_chunks=counts.total_chunks,
            embedded=counts.embedded,
            skipped_too_long=counts.skipped_too_long,
            skipped_empty=counts.skipped_empty,
            retryable_failed=state.retryable_failed,
            exhausted=state.exhausted,
            not_attempted=state.not_attempted,
            remaining_pending=state.remaining_pending,
            would_process=state.remaining_pending if paper_status == "processed" else 0,
            max_attempts=self._max_attempts,
            run_in_progress=in_progress,
            model_files_present=model_files_present,
        )

    async def reset_exhausted(self, paper_id: uuid.UUID, owner_id: uuid.UUID) -> int:
        """Delete this paper's EXHAUSTED rows (status 'failed', attempts >= max_attempts) for the
        active embedding configuration, so its chunks become pending again with a fresh attempt
        budget. Returns the exact number of rows deleted.

        Only paper_chunk_embeddings rows are deleted; embedded, skipped and retryable 'failed' rows,
        other papers and other configurations are never touched, nor is paper_chunks. Ownership is
        checked before the paper lock and again inside it; the lock is the same one a run holds,
        so a reset during a run raises ConflictError. The delete is one short transaction: a
        database error rolls it back completely and is re-raised.
        """
        _check_ids(paper_id, owner_id)
        await self._check_owned(paper_id, owner_id)  # before the lock
        async with self._paper_lock(paper_id):
            try:
                async with self._session_factory() as session, session.begin():
                    if await PaperRepository(session).get_owned(paper_id, owner_id) is None:
                        raise NotFoundError("Paper not found.")
                    deleted = await EmbeddingRepository(session).delete_exhausted(
                        self._config, paper_id=paper_id, owner_id=owner_id, max_attempts=self._max_attempts
                    )
            except SQLAlchemyError as exc:
                logger.error("Resetting exhausted embeddings for paper %s failed (%s); rolled back",
                             paper_id, type(exc).__name__)
                raise
        logger.info("Reset %d exhausted embedding row(s) for paper %s", deleted, paper_id)
        return deleted

    # --- the run ------------------------------------------------------------------------------------

    async def _locked_run(
        self,
        paper_id: uuid.UUID,
        owner_id: uuid.UUID,
        max_batches: int | None,
        on_batch: ProgressCallback | None,
    ) -> EmbeddingRunResult:
        started = time.perf_counter()
        snapshot = await self._check_scope(paper_id, owner_id)  # again, inside the lock

        try:
            totals, stopped, error = await self._run_batches(
                paper_id, owner_id, snapshot, max_batches, on_batch, started
            )
        except Exception as exc:
            # Unexpected: never swallowed. Earlier batches stay committed; the failing batch's
            # transaction (if any) was rolled back by its context manager.
            logger.error("Embedding run for paper %s failed unexpectedly (%s)", paper_id, type(exc).__name__)
            raise

        if stopped in ("completed", "batch_limit") and totals.vanished:
            # Chunks the run read were deleted or changed before their batch was saved.
            stopped, error = "paper_changed", _change_error("chunks_changed")

        remaining, exhausted = await self._remaining_pending(paper_id, owner_id)
        result = EmbeddingRunResult(
            paper_id=paper_id,
            embedding_config=self._config,
            discovered=totals.discovered,
            embedded=totals.embedded,
            skipped=totals.skipped,
            failed=totals.failed,
            already_embedded=totals.already_embedded,
            vanished=totals.vanished,
            batches_processed=totals.batches,
            stopped_reason=stopped,
            remaining_pending=remaining,
            error=error,
            duration_ms=_elapsed_ms(started),
            exhausted=exhausted,
        )
        log = logger.warning if error else logger.info
        log(
            "Embedding run paper=%s stopped=%s batches=%d embedded=%d skipped=%d failed=%d "
            "already_embedded=%d vanished=%d remaining_pending=%s exhausted=%s",
            paper_id, stopped, result.batches_processed, result.embedded, result.skipped, result.failed,
            result.already_embedded, result.vanished, result.remaining_pending, result.exhausted,
        )
        return result

    async def _run_batches(
        self,
        paper_id: uuid.UUID,
        owner_id: uuid.UUID,
        snapshot: _Snapshot,
        max_batches: int | None,
        on_batch: ProgressCallback | None,
        started: float,
    ) -> tuple[_Totals, StopReason, EmbeddingRunError | None]:
        totals = _Totals()
        cursor: tuple[uuid.UUID, int] | None = None
        provider: EmbeddingProvider | None = None

        while True:
            if max_batches is not None and totals.batches >= max_batches:
                return totals, "batch_limit", None
            try:
                change, batch = await self._read_batch(paper_id, owner_id, snapshot, cursor)
            except SQLAlchemyError as exc:
                return totals, "database_error", _db_error("read", exc)
            if change is not None:
                return totals, "paper_changed", _change_error(change)
            if not batch:
                return totals, "completed", None
            totals.discovered += len(batch)
            cursor = (batch[-1].paper_id, batch[-1].chunk_index)

            try:
                if provider is None:
                    provider = await asyncio.to_thread(self._holder.get)  # loads the model on first use
                # CPU-bound. Per-chunk inference/output failures come back as 'failed' records;
                # only a missing model is raised, and it is never recorded as failed chunks.
                records = await asyncio.to_thread(embed_chunks, provider, batch)
            except EmbeddingModelUnavailable as exc:
                return totals, "model_unavailable", EmbeddingRunError("model", exc.code, exc.message)

            try:
                outcome = await self._write_batch(records)
            except SQLAlchemyError as exc:
                return totals, "database_error", _db_error("write", exc)
            for name, value in outcome.items():
                setattr(totals, name, getattr(totals, name) + value)
            totals.batches += 1
            # The batch is COMMITTED and its session closed: report progress outside any transaction.
            self._report_progress(paper_id, len(batch), outcome, totals, on_batch, started)

    def _report_progress(
        self,
        paper_id: uuid.UUID,
        chunks_in_batch: int,
        outcome: dict[str, int],
        totals: _Totals,
        on_batch: ProgressCallback | None,
        started: float,
    ) -> None:
        batch = EmbeddingBatchCounts(**outcome)
        logger.info(
            "Embedding batch committed paper=%s batch=%d chunks=%d embedded=%d skipped=%d failed=%d "
            "already_embedded=%d vanished=%d",
            paper_id, totals.batches, chunks_in_batch, batch.embedded, batch.skipped, batch.failed,
            batch.already_embedded, batch.vanished,
        )
        if on_batch is None:
            return
        progress = EmbeddingProgress(
            paper_id=paper_id,
            batch_number=totals.batches,
            chunks_in_batch=chunks_in_batch,
            batch=batch,
            run_discovered=totals.discovered,
            run_totals=totals.counts(),
            elapsed_ms=_elapsed_ms(started),
        )
        try:
            on_batch(progress)
        except Exception as exc:  # the batch is already committed; the run goes on
            # Class name only: the callback's message is not ours to log.
            logger.warning("Embedding progress callback failed for paper %s batch %d (%s); the run continues",
                           paper_id, totals.batches, type(exc).__name__)

    # --- per-paper lock (held for the whole run, on a dedicated AUTOCOMMIT connection) ----------

    @asynccontextmanager
    async def _paper_lock(self, paper_id: uuid.UUID) -> AsyncIterator[None]:
        engine: AsyncEngine = self._session_factory.kw["bind"]
        key = _lock_key(paper_id)
        connection = await engine.connect()
        try:
            # AUTOCOMMIT: every statement commits immediately, so this connection is 'idle'
            # (never 'idle in transaction') while it holds the session-level lock.
            await connection.execution_options(isolation_level="AUTOCOMMIT")
            acquired = (await connection.execute(_TRY_LOCK_SQL, {"key": key})).scalar_one()
            if not acquired:
                raise ConflictError("An embedding run for this paper is already in progress.")
            try:
                yield
            finally:
                try:
                    await connection.execute(_UNLOCK_SQL, {"key": key})
                except SQLAlchemyError as exc:  # the invalidate() below still drops the lock
                    logger.warning("Could not release the embedding lock for paper %s (%s)", paper_id,
                                   type(exc).__name__)
        finally:
            # Never hand a connection that held (or may still hold) the lock back to the pool:
            # discard it, so PostgreSQL ends the session and drops any advisory lock with it.
            await connection.invalidate()
            await connection.close()

    # --- transactions (each one short; none is open while the model runs) ------------------------

    @asynccontextmanager
    async def _read_transaction(self) -> AsyncIterator[AsyncSession]:
        """A short REPEATABLE READ transaction: all its statements see ONE database snapshot, so
        the paper check and the chunk read (or the status counts) agree with each other."""
        async with self._session_factory() as session, session.begin():
            await session.connection(execution_options={"isolation_level": "REPEATABLE READ"})
            yield session

    async def _check_owned(self, paper_id: uuid.UUID, owner_id: uuid.UUID) -> Paper:
        async with self._session_factory() as session, session.begin():
            paper = await PaperRepository(session).get_owned(paper_id, owner_id)
        if paper is None:
            raise NotFoundError("Paper not found.")
        return paper

    async def _check_scope(self, paper_id: uuid.UUID, owner_id: uuid.UUID) -> _Snapshot:
        paper = await self._check_owned(paper_id, owner_id)
        if paper.status != "processed":
            raise ConflictError(f"Paper is '{paper.status}'; only processed papers can be embedded.")
        return _Snapshot(processed_at=paper.processed_at)

    async def _read_batch(
        self,
        paper_id: uuid.UUID,
        owner_id: uuid.UUID,
        snapshot: _Snapshot,
        cursor: tuple[uuid.UUID, int] | None,
    ) -> tuple[PaperChange | None, list[PendingChunk]]:
        async with self._read_transaction() as session:
            paper = await PaperRepository(session).get_owned(paper_id, owner_id)
            change = _paper_change(paper, snapshot)
            if change is not None:
                return change, []
            batch = await EmbeddingRepository(session).pending_batch(
                self._config,
                limit=self._batch_size,
                after=cursor,
                paper_id=paper_id,
                owner_id=owner_id,
                max_attempts=self._max_attempts,
            )
            return None, batch

    async def _write_batch(self, records: Sequence[EmbeddingRecord]) -> dict[str, int]:
        """All or nothing: every record is validated before the first write, and the batch is
        committed only if every save succeeds (session.begin() rolls back on any exception)."""
        for record in records:
            validate_record(record)
        counts = {"embedded": 0, "skipped": 0, "failed": 0, "already_embedded": 0, "vanished": 0}
        async with self._session_factory() as session, session.begin():
            repository = EmbeddingRepository(session)
            # One save_results() call per status, in the same transaction, so the committed
            # counts per status are exact (SaveOutcome reports totals per call).
            for status in EMBEDDING_STATUSES:
                group = [r for r in records if r.status == status]
                if not group:
                    continue
                outcome = await repository.save_results(self._config, group)
                counts[status] += outcome.written
                counts["already_embedded"] += outcome.already_embedded
                counts["vanished"] += outcome.vanished
        return counts  # reached only after a successful COMMIT

    async def _remaining_pending(self, paper_id: uuid.UUID, owner_id: uuid.UUID) -> tuple[int | None, int | None]:
        """(chunks a new run would pick up, exhausted 'failed' rows); (None, None) if unknown."""
        try:
            async with self._read_transaction() as session:
                counts = await EmbeddingRepository(session).status_counts_owned(paper_id, owner_id, self._config)
        except SQLAlchemyError:
            logger.warning("Could not count remaining chunks for paper %s", paper_id)
            return None, None
        state = self._paper_state(counts)
        return state.remaining_pending, state.exhausted

    def _paper_state(self, counts: EmbeddingStatusCounts) -> _PaperState:
        exhausted = sum(1 for p in counts.problems if p.status == "failed" and p.attempts >= self._max_attempts)
        return _PaperState(
            retryable_failed=counts.failed - exhausted, exhausted=exhausted, not_attempted=counts.pending
        )


def _check_ids(paper_id: uuid.UUID, owner_id: uuid.UUID) -> None:
    if not isinstance(paper_id, uuid.UUID) or not isinstance(owner_id, uuid.UUID):
        raise ValueError("paper_id and owner_id must be UUIDs")


def _lock_key(paper_id: uuid.UUID) -> str:
    return f"{_LOCK_NAMESPACE}{paper_id}"


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _paper_change(paper: Paper | None, snapshot: _Snapshot) -> PaperChange | None:
    if paper is None:
        return "paper_missing"
    if paper.status != "processed":
        return "paper_not_processed"
    if paper.processed_at != snapshot.processed_at:
        return "paper_reextracted"
    return None


def _change_error(change: PaperChange) -> EmbeddingRunError:
    return EmbeddingRunError("scope", change, _PAPER_CHANGE_MESSAGES[change])


def _db_error(stage: Literal["read", "write"], exc: SQLAlchemyError) -> EmbeddingRunError:
    # The class name only: driver messages can contain SQL parameters (chunk text, vectors).
    logger.error("Embedding run database error during %s: %s", stage, type(exc).__name__)
    action = "reading" if stage == "read" else "saving"
    return EmbeddingRunError(stage, type(exc).__name__, f"database error while {action} a batch")
