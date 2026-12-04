import type { JobStatus, PaperRead } from "@/api/types";
import { Badge, type Tone } from "./ui";

/**
 * TS concept: `satisfies`. The object is checked against Record<..., ...> (every status present,
 * correct value types) while keeping its precise literal type for lookups.
 */
const PAPER_STATUS = {
  uploaded: { tone: "neutral", label: "Uploaded" },
  processing: { tone: "info", label: "Processing" },
  processed: { tone: "success", label: "Processed" },
  failed: { tone: "danger", label: "Failed" },
} satisfies Record<string, { tone: Tone; label: string }>;

export function PaperStatusBadge({ status }: { status: PaperRead["status"] }) {
  const entry = (PAPER_STATUS as Record<string, { tone: Tone; label: string }>)[status] ?? { tone: "neutral" as Tone, label: status };
  return (
    <Badge tone={entry.tone} dot>
      {entry.label}
    </Badge>
  );
}

const JOB_STATUS: Record<JobStatus, { tone: Tone; label: string }> = {
  queued: { tone: "warn", label: "Queued" },
  running: { tone: "info", label: "Running" },
  succeeded: { tone: "success", label: "Succeeded" },
  failed: { tone: "danger", label: "Failed" },
};

export function JobStatusBadge({ status, stalled }: { status: JobStatus; stalled?: boolean }) {
  if (stalled && status === "queued") {
    return (
      <Badge tone="warn" dot>
        Stalled
      </Badge>
    );
  }
  const entry = JOB_STATUS[status];
  return (
    <Badge tone={entry.tone} dot>
      {entry.label}
    </Badge>
  );
}
