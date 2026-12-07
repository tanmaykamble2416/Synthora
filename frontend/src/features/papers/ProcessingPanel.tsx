/**
 * Extraction + embedding controls for one paper.
 *
 * Primary path: background jobs (POST /papers/{id}/jobs), polled via GET /papers/{id}/jobs.
 * Fallback: the synchronous endpoints (POST /extract, POST /embeddings) — offered when the server
 * reports JOBS_UNAVAILABLE / BROKER_UNAVAILABLE, or on demand ("Run now").
 */

import { useEffect, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { Cpu, FileSearch, Layers, Play, Zap } from "lucide-react";
import { ApiError } from "@/api/client";
import { describeError, JOB_ERROR_TEXT, PAPER_FAILURE_TEXT } from "@/api/errors";
import { qk } from "@/api/queryKeys";
import type { JobKind, JobRead, PaperRead } from "@/api/types";
import { JobStatusBadge, PaperStatusBadge } from "@/components/StatusBadges";
import { useToast } from "@/components/Toaster";
import { Alert, Badge, Button, Card, ProgressBar, Skeleton } from "@/components/ui";
import { formatDateTime, formatMs, formatRelative } from "@/lib/format";
import { isActiveJob, jobKindLabel } from "@/lib/jobs";
import { useEmbeddingStatus, useInvalidatePaper, usePaperJobs, useSubmitJob, useSyncEmbed, useSyncExtract } from "./hooks";

const JOB_INFRA_CODES = new Set(["JOBS_UNAVAILABLE", "BROKER_UNAVAILABLE"]);

export function ProcessingPanel({ paper }: { paper: PaperRead }) {
  const { toast } = useToast();
  const jobs = usePaperJobs(paper.id);
  const activeJob = jobs.data?.items.find(isActiveJob) ?? null;
  const submit = useSubmitJob(paper.id);
  const syncExtract = useSyncExtract(paper.id);
  const syncEmbed = useSyncEmbed(paper.id);
  const invalidate = useInvalidatePaper();
  const queryClient = useQueryClient();
  const [jobsUnavailable, setJobsUnavailable] = useState<string | null>(null);

  const processed = paper.status === "processed";
  const syncBusy = syncExtract.isPending || syncEmbed.isPending;
  const embedding = useEmbeddingStatus(paper.id, {
    enabled: processed,
    poll: activeJob?.kind === "embedding" || syncEmbed.isPending,
  });

  // When a job starts or changes state, refresh the paper record (its status becomes "processing"
  // while extraction runs). When it leaves queued/running, refresh everything derived from it.
  const lastActive = useRef<JobRead | null>(null);
  useEffect(() => {
    const prev = lastActive.current;
    if (activeJob && (!prev || prev.id !== activeJob.id || prev.status !== activeJob.status)) {
      void queryClient.invalidateQueries({ queryKey: qk.paper(paper.id), exact: true });
    }
    if (prev && !activeJob) {
      const finished = jobs.data?.items.find((j) => j.id === prev.id);
      void invalidate(paper.id);
      if (finished?.status === "succeeded") toast("success", `${jobKindLabel(finished.kind)} finished`);
      if (finished?.status === "failed")
        toast("error", `${jobKindLabel(finished.kind)} failed`, finished.error_code ? JOB_ERROR_TEXT[finished.error_code] : undefined);
    }
    lastActive.current = activeJob;
  }, [activeJob, jobs.data, invalidate, paper.id, toast, queryClient]);

  function runJob(kind: JobKind) {
    setJobsUnavailable(null);
    submit.mutate(kind, {
      onSuccess: (job) => {
        if (isActiveJob(job)) toast("info", `${jobKindLabel(kind)} queued`, "The worker will pick it up shortly.");
        else if (job.status === "failed") toast("error", `${jobKindLabel(kind)} ended`, job.error_code ? JOB_ERROR_TEXT[job.error_code] : undefined);
        else toast("success", `${jobKindLabel(kind)} already complete`);
      },
      onError: (err) => {
        if (err instanceof ApiError && JOB_INFRA_CODES.has(err.code)) setJobsUnavailable(err.message);
        else toast("error", `Could not start ${jobKindLabel(kind).toLowerCase()}`, describeError(err).message);
      },
    });
  }

  function runSyncExtract() {
    syncExtract.mutate(undefined, {
      onSuccess: (s) =>
        s.status === "processed"
          ? toast("success", "Extraction complete", `${s.page_count} pages · ${s.section_count} sections · ${s.chunk_count} chunks`)
          : toast("error", "Extraction failed", s.failure_code ? (PAPER_FAILURE_TEXT[s.failure_code] ?? s.failure_code) : undefined),
      onError: (err) => toast("error", "Extraction failed", describeError(err).message),
    });
  }

  function runSyncEmbed() {
    syncEmbed.mutate(undefined, {
      onSuccess: (r) =>
        toast("success", "Embedding run finished", `${r.run.embedded} embedded · ${r.run.skipped} skipped · ${formatMs(r.run.duration_ms)}`),
      onError: (err) => toast("error", "Embedding failed", describeError(err).message),
    });
  }

  const blocked = Boolean(activeJob) || syncBusy || submit.isPending;
  const emb = embedding.data;
  const embeddedFraction = emb && emb.total_chunks > 0 ? emb.embedded / emb.total_chunks : 0;
  const canEmbed = processed && (emb ? emb.would_process > 0 : true);

  return (
    <Card className="p-4">
      <div className="mb-3 flex items-center justify-between">
        <h2 className="flex items-center gap-2 text-sm font-semibold">
          <Cpu className="h-4 w-4 text-accent" /> Processing
        </h2>
        <PaperStatusBadge status={paper.status} />
      </div>

      {jobsUnavailable && (
        <Alert tone="warn" className="mb-3" title="Background jobs unavailable">
          {jobsUnavailable} You can run the step directly instead (the request stays open until it finishes).
        </Alert>
      )}

      {activeJob && <ActiveJob job={activeJob} />}
      {syncBusy && (
        <div className="mb-3 rounded-lg border border-line bg-surface-2 p-3 text-sm">
          <div className="mb-2 flex items-center justify-between">
            <span>{syncExtract.isPending ? "Extracting (direct run)…" : "Embedding (direct run)…"}</span>
            <span className="text-xs text-subtle">may take a few minutes</span>
          </div>
          <ProgressBar indeterminate={!syncEmbed.isPending || !emb} value={embeddedFraction} />
        </div>
      )}

      {/* Extraction */}
      <div className="space-y-2 border-t border-line pt-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-sm font-medium">
            <FileSearch className="h-4 w-4 text-muted" /> Extraction
          </div>
          <div className="flex gap-1.5">
            <Button size="sm" icon={<Play className="h-3.5 w-3.5" />} disabled={blocked} loading={submit.isPending && submit.variables === "extraction"} onClick={() => runJob("extraction")}>
              {processed ? "Re-extract" : "Extract"}
            </Button>
            <Button size="sm" variant="outline" icon={<Zap className="h-3.5 w-3.5" />} disabled={blocked} onClick={runSyncExtract} title="Run synchronously in the API process">
              Run now
            </Button>
          </div>
        </div>
        <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-xs">
          <dt className="text-subtle">Structure</dt>
          <dd className="text-right">{paper.structure_source === "grobid" ? "GROBID" : paper.structure_source === "page_fallback" ? "Page fallback" : "—"}</dd>
          <dt className="text-subtle">GROBID</dt>
          <dd className="text-right">{paper.grobid_outcome ?? "—"}</dd>
          <dt className="text-subtle">Processed</dt>
          <dd className="text-right">{formatDateTime(paper.processed_at)}</dd>
        </dl>
        {paper.failure_code && (
          <Alert tone="danger" title="Extraction failed">
            {PAPER_FAILURE_TEXT[paper.failure_code] ?? paper.failure_code}
          </Alert>
        )}
        {paper.status === "processed" && paper.last_extraction_failure_code && (
          <Alert tone="warn" title="Last re-extraction failed">
            {PAPER_FAILURE_TEXT[paper.last_extraction_failure_code] ?? paper.last_extraction_failure_code}. The previous extraction is kept.
          </Alert>
        )}
      </div>

      {/* Embedding */}
      <div className="mt-3 space-y-2 border-t border-line pt-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-sm font-medium">
            <Layers className="h-4 w-4 text-muted" /> Embeddings
          </div>
          <div className="flex gap-1.5">
            <Button size="sm" icon={<Play className="h-3.5 w-3.5" />} disabled={blocked || !canEmbed} loading={submit.isPending && submit.variables === "embedding"} onClick={() => runJob("embedding")}>
              Embed
            </Button>
            <Button size="sm" variant="outline" icon={<Zap className="h-3.5 w-3.5" />} disabled={blocked || !canEmbed} onClick={runSyncEmbed} title="Run synchronously in the API process">
              Run now
            </Button>
          </div>
        </div>
        {!processed ? (
          <p className="text-xs text-subtle">Available after a successful extraction.</p>
        ) : embedding.isLoading ? (
          <Skeleton className="h-10" />
        ) : embedding.error ? (
          <p className="text-xs text-danger">{describeError(embedding.error).message}</p>
        ) : emb ? (
          <>
            <div className="flex items-center justify-between text-xs">
              <span className="text-muted">
                {emb.embedded} / {emb.total_chunks} chunks embedded
              </span>
              {emb.run_in_progress && <Badge tone="info" dot>run active</Badge>}
            </div>
            <ProgressBar value={embeddedFraction} tone={emb.remaining_pending === 0 && emb.total_chunks > 0 ? "success" : "accent"} />
            <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-xs">
              <dt className="text-subtle">Pending</dt>
              <dd className="text-right">{emb.remaining_pending}</dd>
              <dt className="text-subtle">Skipped (too long / empty)</dt>
              <dd className="text-right">
                {emb.skipped_too_long} / {emb.skipped_empty}
              </dd>
              <dt className="text-subtle">Failed (retryable / exhausted)</dt>
              <dd className="text-right">
                {emb.retryable_failed} / {emb.exhausted}
              </dd>
              <dt className="text-subtle">Model files</dt>
              <dd className="text-right">{emb.model_files_present ? "present" : <span className="text-danger">missing</span>}</dd>
            </dl>
            <p className="truncate font-mono text-[10px] text-subtle" title={emb.embedding_config}>
              {emb.embedding_config}
            </p>
          </>
        ) : null}
      </div>
    </Card>
  );
}

function ActiveJob({ job }: { job: JobRead }) {
  return (
    <div className="mb-3 rounded-lg border border-info/30 bg-info-soft/40 p-3 text-sm">
      <div className="mb-2 flex items-center justify-between gap-2">
        <span className="font-medium">{jobKindLabel(job.kind)} job</span>
        <JobStatusBadge status={job.status} stalled={job.stalled} />
      </div>
      <ProgressBar indeterminate />
      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-subtle">
        <span>queued {formatRelative(job.created_at)}</span>
        {job.started_at && <span>started {formatRelative(job.started_at)}</span>}
        {job.kind === "embedding" && <span>{job.slices_completed} slices done</span>}
        {job.retry_count > 0 && <span>retry {job.retry_count}</span>}
        {!job.dispatched && <span className="text-warn">not yet confirmed by the queue</span>}
      </div>
      {job.stalled && (
        <p className="mt-2 text-xs text-warn">No worker has picked this job up yet. Check that the Celery worker is running; submitting again re-dispatches it.</p>
      )}
    </div>
  );
}
