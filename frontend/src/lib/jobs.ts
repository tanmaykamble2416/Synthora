import type { JobKind, JobRead } from "@/api/types";

export function jobKindLabel(kind: JobKind): string {
  return kind === "extraction" ? "Extraction" : "Embedding";
}

export const isActiveJob = (job: JobRead): boolean => job.status === "queued" || job.status === "running";
