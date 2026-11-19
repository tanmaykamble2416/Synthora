"""RAG context builder (Day 9, Phase C): Day 8 retrieval hits -> the labelled sources of a prompt.

    hits (SearchHit, in retrieval order, from RetrievalService.search)
      -> drop repeated chunks, identical passages and empty text
      -> render each remaining passage (renderer INJECTED: this module never imports the prompt)
      -> count the rendered block's tokens and keep it if it fits the remaining budget
      -> label the kept sources S1, S2, ... in retrieval order, without gaps

Rules:
  * Whole passages only: a passage is included complete or not at all, never cut.
  * A passage that does not fit what is left of the budget is skipped, and later (smaller)
    passages are still tried ("budget_exhausted"); one larger than the whole budget is
    "exceeds_budget". Every excluded hit is reported with its reason.
  * Identical text (after collapsing whitespace and case folding) is kept once, at its
    best rank; later copies are "duplicate_text" with `duplicate_of` the kept label.
  * Labels go to INCLUDED sources only, so a model can only ever cite text it was shown.
  * Each source keeps its untouched SearchHit (all citation metadata, scores, ranks) and the
    exact rendered block that was counted, so the prompt sends precisely what was budgeted.

Token counting: BGE's local tokenizer.json (no ONNX model, never downloaded), checked against
the pinned SHA-256; if it is missing, unreadable or does not match, a conservative estimate,
ceil(UTF-8 bytes / 3), labelled "estimate:utf8_bytes/3". Either way the count approximates the
LLM's own tokenizer; `token_method` and `tokens_estimated` always say which was used.

build_context() and load_context_token_counter() are synchronous and CPU-bound (hashing,
tokenizing): async callers use build_context_async() / load_context_token_counter_async(), which
run them in a worker thread. Nothing here touches the database, the network or the logs' content:
only reasons and counts are logged, never text or file paths.
"""

import asyncio
import hashlib
import logging
import math
import threading
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal, Protocol

from app.repositories.retrieval_repository import ChunkMatch
from app.services.retrieval_service import SearchHit
from app.services.token_counting import TokenizerUnavailableError, load_local_tokenizer

logger = logging.getLogger(__name__)

ESTIMATE_METHOD = "estimate:utf8_bytes/3"
_ESTIMATE_BYTES_PER_TOKEN = 3

ExclusionReason = Literal["duplicate_chunk", "duplicate_text", "empty_text", "exceeds_budget", "budget_exhausted"]
# (label, chunk) -> the exact text block that will be placed in the prompt for that source.
SourceRenderer = Callable[[str, ChunkMatch], str]


# --- token counting ---------------------------------------------------------------------------------------


class ContextTokenCounter(Protocol):
    @property
    def method(self) -> str: ...

    @property
    def estimated(self) -> bool: ...

    def count(self, text: str) -> int: ...


@dataclass(frozen=True, slots=True)
class Utf8ByteEstimateCounter:
    """ceil(UTF-8 bytes / 3): above the real count for English (about 4 characters per token) and,
    because it counts bytes, also for non-Latin scripts (a CJK character is 3 bytes = 1 token)."""

    method: str = ESTIMATE_METHOD
    estimated: bool = True

    def count(self, text: str) -> int:
        return math.ceil(len(text.encode("utf-8")) / _ESTIMATE_BYTES_PER_TOKEN)


class TokenizerContextCounter:
    """Tokens of a real tokenizer, without special tokens ([CLS]/[SEP])."""

    estimated = False

    def __init__(self, name: str, encode: Callable[[str], Sequence[int]]) -> None:
        self._name = name
        self._encode = encode
        self._lock = threading.Lock()  # one tokenizer object shared by worker threads

    @property
    def method(self) -> str:
        return f"tokenizer:{self._name}"

    def count(self, text: str) -> int:
        with self._lock:
            return len(self._encode(text))


ESTIMATE_COUNTER = Utf8ByteEstimateCounter()


@lru_cache(maxsize=4)
def load_context_token_counter(
    tokenizer_path: Path, *, expected_sha256: str | None, name: str
) -> ContextTokenCounter:
    """The local tokenizer as a counter, or ESTIMATE_COUNTER (with one warning) when the file is
    missing, unreadable or not the pinned file. Decided once per process (cached): installing the
    model later takes effect after a restart."""
    path = Path(tokenizer_path)
    if not path.is_file():
        logger.warning("RAG context: tokenizer file not found; using %s", ESTIMATE_METHOD)
        return ESTIMATE_COUNTER
    if expected_sha256 is not None:
        try:
            digest = _sha256_file(path)
        except OSError:
            logger.warning("RAG context: tokenizer file could not be read; using %s", ESTIMATE_METHOD)
            return ESTIMATE_COUNTER
        if digest != expected_sha256:
            logger.warning("RAG context: tokenizer file does not match the pinned SHA-256; using %s", ESTIMATE_METHOD)
            return ESTIMATE_COUNTER
    try:
        tokenizer = load_local_tokenizer(path)  # truncation and padding switched off: full counts
    except TokenizerUnavailableError as exc:
        logger.warning("RAG context: tokenizer unavailable (%s); using %s", exc.reason, ESTIMATE_METHOD)
        return ESTIMATE_COUNTER
    return TokenizerContextCounter(name, lambda text: tokenizer.encode(text, add_special_tokens=False).ids)


async def load_context_token_counter_async(
    tokenizer_path: Path, *, expected_sha256: str | None, name: str
) -> ContextTokenCounter:
    """load_context_token_counter() in a worker thread (file hashing and loading block)."""
    return await asyncio.to_thread(
        load_context_token_counter, Path(tokenizer_path), expected_sha256=expected_sha256, name=name
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# --- the context ------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ContextSource:
    label: str  # "S1", "S2", ... in retrieval order, no gaps
    retrieval_rank: int  # 1-based position in the retrieval results
    hit: SearchHit  # untouched: ChunkMatch citation metadata, score, vector/keyword ranks
    rendered: str  # the exact block placed in the prompt
    token_count: int  # tokens of `rendered`


@dataclass(frozen=True, slots=True)
class ExcludedSource:
    chunk_id: uuid.UUID
    paper_id: uuid.UUID
    retrieval_rank: int
    reason: ExclusionReason
    token_count: int | None  # set for the two budget reasons
    duplicate_of: str | None  # the label of the kept copy (duplicates only; None if that copy was excluded)


@dataclass(frozen=True, slots=True)
class RagContext:
    sources: tuple[ContextSource, ...]
    excluded: tuple[ExcludedSource, ...]
    token_budget: int
    tokens_used: int  # sum of the included sources' token counts, never above token_budget
    token_method: str
    tokens_estimated: bool

    def source(self, label: str) -> ContextSource | None:
        """The included source with this label (Phase E maps citation markers through this)."""
        return next((s for s in self.sources if s.label == label), None)


def build_context(
    hits: Sequence[SearchHit],
    *,
    token_budget: int,
    counter: ContextTokenCounter,
    render: SourceRenderer,
) -> RagContext:
    """Deterministic: the same hits, budget, counter and renderer always give the same context."""
    if token_budget < 1:
        raise ValueError("token_budget must be at least 1")
    sources: list[ContextSource] = []
    excluded: list[ExcludedSource] = []
    labels_by_chunk: dict[uuid.UUID, str | None] = {}
    labels_by_text: dict[str, str | None] = {}
    used = 0

    def exclude(hit: SearchHit, rank: int, reason: ExclusionReason, *, tokens: int | None = None,
                duplicate_of: str | None = None) -> None:
        excluded.append(ExcludedSource(hit.chunk.chunk_id, hit.chunk.paper_id, rank, reason, tokens, duplicate_of))

    for rank, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        if chunk.chunk_id in labels_by_chunk:
            exclude(hit, rank, "duplicate_chunk", duplicate_of=labels_by_chunk[chunk.chunk_id])
            continue
        labels_by_chunk[chunk.chunk_id] = None
        if not chunk.text or not chunk.text.strip():
            exclude(hit, rank, "empty_text")
            continue
        text_key = _text_key(chunk.text)
        if text_key in labels_by_text:
            exclude(hit, rank, "duplicate_text", duplicate_of=labels_by_text[text_key])
            continue
        labels_by_text[text_key] = None

        label = f"S{len(sources) + 1}"  # the label it gets if it is included
        rendered = render(label, chunk)
        tokens = counter.count(rendered)
        if tokens > token_budget:
            exclude(hit, rank, "exceeds_budget", tokens=tokens)
            continue
        if used + tokens > token_budget:
            exclude(hit, rank, "budget_exhausted", tokens=tokens)  # later, smaller passages are still tried
            continue
        sources.append(ContextSource(label, rank, hit, rendered, tokens))
        used += tokens
        labels_by_chunk[chunk.chunk_id] = label
        labels_by_text[text_key] = label

    return RagContext(
        sources=tuple(sources), excluded=tuple(excluded), token_budget=token_budget, tokens_used=used,
        token_method=counter.method, tokens_estimated=counter.estimated,
    )


async def build_context_async(
    hits: Sequence[SearchHit],
    *,
    token_budget: int,
    counter: ContextTokenCounter,
    render: SourceRenderer,
) -> RagContext:
    """build_context() in a worker thread (tokenizing is CPU-bound)."""
    return await asyncio.to_thread(
        build_context, tuple(hits), token_budget=token_budget, counter=counter, render=render
    )


def _text_key(text: str) -> str:
    """Identity of a passage's text: whitespace collapsed, case folded, hashed."""
    return hashlib.sha256(" ".join(text.split()).casefold().encode("utf-8")).hexdigest()
