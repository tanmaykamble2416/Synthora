"""Operator CLI: recover background jobs no worker would pick up on its own (Day 10, Phase E).

    python -m app.worker.recover_jobs --dry-run          # show what would be recovered; changes nothing
    python -m app.worker.recover_jobs                    # re-dispatch / fail at the cap (bounded)
    python -m app.worker.recover_jobs --job-id <uuid>    # one job only
    python -m app.worker.recover_jobs --limit 50         # at most 50 jobs (1-1000, default 100)

Run from backend/. It covers exactly the cases of JobRepository.recover (never-published, lost
message, expired lease, at the retry cap). It never creates jobs, never touches papers, chunks or
embeddings, and runs nothing itself: re-dispatched jobs are executed by a worker. A real run needs
JOBS_ENABLED=true; --dry-run works either way (it only reads, and rolls back).

Exit codes: 0 done, 1 database or broker error, 2 refused (jobs disabled) or invalid arguments.
Output: job ids, counts and fixed labels only.
"""

import argparse
import logging
import sys
import uuid
from collections.abc import Sequence

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.services.job_dispatch import JobDispatcher

MAX_LIMIT = 1000
DEFAULT_LIMIT = 100

logger = logging.getLogger(__name__)


def _limit(value: str) -> int:
    number = int(value)
    if not 1 <= number <= MAX_LIMIT:
        raise argparse.ArgumentTypeError(f"must be between 1 and {MAX_LIMIT}")
    return number


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m app.worker.recover_jobs", description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="report what would be recovered; change nothing")
    parser.add_argument("--job-id", type=uuid.UUID, default=None, help="recover only this job")
    parser.add_argument("--limit", type=_limit, default=DEFAULT_LIMIT, help=f"at most this many jobs (1-{MAX_LIMIT})")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None, *, dispatcher: JobDispatcher | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level)
    if not args.dry_run and not settings.jobs_enabled:
        print("Refused: JOBS_ENABLED=false. Use --dry-run to inspect, or enable jobs first.")
        return 2

    from app.worker.runtime import run_recovery  # imported late: argument errors need no app imports

    try:
        report = run_recovery(job_id=args.job_id, limit=args.limit, dry_run=args.dry_run, dispatcher=dispatcher)
    except Exception as exc:  # noqa: BLE001 - reported with the class name only
        print(f"Recovery failed ({type(exc).__name__}); nothing was dispatched by this run.")
        return 1

    mode = "DRY RUN (nothing changed)" if report.dry_run else "recovery"
    print(f"Job {mode}: {len(report.candidates)} to dispatch, {len(report.failed)} at the retry cap")
    for job_id in report.candidates:
        if report.dry_run:
            state = "would re-dispatch"
        else:
            state = "re-dispatched" if job_id in report.dispatched else "NOT dispatched (broker unavailable)"
        print(f"  {job_id}  {state}")
    for job_id, code in report.failed:
        print(f"  {job_id}  {'would be marked' if report.dry_run else 'marked'} failed: {code}")
    if report.not_dispatched:
        print("Some jobs could not be published; they stay queued and a later recovery will retry them.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
