import { Link } from "react-router-dom";
import { JOB_ERROR_TEXT } from "@/api/errors";
import type { JobRead } from "@/api/types";
import { JobStatusBadge } from "@/components/StatusBadges";
import { formatDateTime, formatMs, formatRelative } from "@/lib/format";
import { jobKindLabel } from "@/lib/jobs";

const UUID_LIKE = /^[0-9a-f]{8}-[0-9a-f]{4}-/i;

/** Scalar entries of `result` only — it holds counts and fixed labels. Ids are left out. */
function resultSummary(result: Record<string, unknown> | null): string | null {
  if (!result) return null;
  const parts = Object.entries(result)
    .filter(([k, v]) => !k.endsWith("_id") && (typeof v === "number" || typeof v === "boolean" || (typeof v === "string" && !UUID_LIKE.test(v))))
    .slice(0, 6)
    .map(([k, v]) => `${k.replace(/_/g, " ")}: ${String(v)}`);
  return parts.length ? parts.join(" · ") : null;
}

function duration(job: JobRead): string | null {
  if (!job.started_at || !job.finished_at) return null;
  return formatMs(new Date(job.finished_at).getTime() - new Date(job.started_at).getTime());
}

/** One job as a list item. With `href`, the row's content links there (the <li> stays the list child). */
export function JobRow({ job, paperTitle, href }: { job: JobRead; paperTitle?: string | undefined; href?: string }) {
  const summary = resultSummary(job.result);
  const took = duration(job);
  const body = (
    <>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0">
          <div className="flex items-center gap-2 text-sm font-medium">
            {jobKindLabel(job.kind)}
            {paperTitle && <span className="truncate font-normal text-muted">· {paperTitle}</span>}
          </div>
          <div className="mt-0.5 text-[11px] text-subtle" title={formatDateTime(job.created_at)}>
            created {formatRelative(job.created_at)}
            {took && ` · took ${took}`}
            {job.retry_count > 0 && ` · ${job.retry_count} retries`}
            {job.kind === "embedding" && job.slices_completed > 0 && ` · ${job.slices_completed} slices`}
          </div>
        </div>
        <JobStatusBadge status={job.status} stalled={job.stalled} />
      </div>
      {job.error_code && <p className="mt-1.5 text-xs text-danger">{JOB_ERROR_TEXT[job.error_code]}</p>}
      {summary && <p className="mt-1.5 truncate font-mono text-[11px] text-subtle">{summary}</p>}
    </>
  );
  return (
    <li>
      {href ? (
        <Link to={href} className="block px-4 py-3 hover:bg-surface-2">
          {body}
        </Link>
      ) : (
        <div className="px-4 py-3">{body}</div>
      )}
    </li>
  );
}
