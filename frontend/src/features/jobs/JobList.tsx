import { JOB_ERROR_TEXT } from "@/api/errors";
import type { JobRead } from "@/api/types";
import { JobStatusBadge } from "@/components/StatusBadges";
import { formatDateTime, formatMs, formatRelative } from "@/lib/format";
import { jobKindLabel } from "@/lib/jobs";

/** Scalar entries of `result` only — it holds counts and fixed labels. */
function resultSummary(result: Record<string, unknown> | null): string | null {
  if (!result) return null;
  const parts = Object.entries(result)
    .filter(([, v]) => typeof v === "number" || typeof v === "string" || typeof v === "boolean")
    .slice(0, 6)
    .map(([k, v]) => `${k.replace(/_/g, " ")}: ${String(v)}`);
  return parts.length ? parts.join(" · ") : null;
}

function duration(job: JobRead): string | null {
  if (!job.started_at || !job.finished_at) return null;
  return formatMs(new Date(job.finished_at).getTime() - new Date(job.started_at).getTime());
}

export function JobRow({ job, paperTitle }: { job: JobRead; paperTitle?: string }) {
  const summary = resultSummary(job.result);
  const took = duration(job);
  return (
    <li className="px-4 py-3">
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
    </li>
  );
}
