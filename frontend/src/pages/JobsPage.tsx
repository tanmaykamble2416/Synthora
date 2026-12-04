/**
 * Jobs across the workspace. The backend has no "all my jobs" endpoint, only per-paper lists
 * (GET /papers/{id}/jobs), so this page fans out over the workspace's papers (max 100) and merges
 * the newest jobs. `useQueries` runs one query per paper and polls while anything is active.
 */

import { useMemo } from "react";
import { useQueries } from "@tanstack/react-query";
import { Activity } from "lucide-react";
import { jobsApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import type { JobRead } from "@/api/types";
import { ErrorState } from "@/components/ErrorState";
import { Card, EmptyState, PageHeader, Skeleton } from "@/components/ui";
import { JobRow } from "@/features/jobs/JobList";
import { isActiveJob, useAllPapers } from "@/features/papers/hooks";
import { useWorkspaceId } from "@/features/workspaces/hooks";
import { paperDisplayTitle } from "@/lib/format";
import { Link } from "react-router-dom";

const PER_PAPER = 10;

export function JobsPage() {
  const workspaceId = useWorkspaceId();
  const papers = useAllPapers(workspaceId);
  const paperList = useMemo(() => papers.data?.items ?? [], [papers.data]);

  const results = useQueries({
    queries: paperList.map((p) => ({
      queryKey: qk.paperJobs(p.id),
      queryFn: () => jobsApi.listForPaper(p.id, { limit: PER_PAPER }),
      refetchInterval: (query: { state: { data?: { items: JobRead[] } | undefined } }) =>
        query.state.data?.items.some(isActiveJob) ? 2000 : 15_000,
    })),
  });

  const titles = useMemo(() => new Map(paperList.map((p) => [p.id, paperDisplayTitle(p)])), [paperList]);
  const jobs = results
    .flatMap((r) => r.data?.items ?? [])
    .sort((a, b) => b.created_at.localeCompare(a.created_at));
  const active = jobs.filter(isActiveJob);
  const finished = jobs.filter((j) => !isActiveJob(j));
  const loading = papers.isLoading || results.some((r) => r.isLoading);
  const firstError = papers.error ?? results.find((r) => r.error)?.error;

  return (
    <>
      <PageHeader
        eyebrow="Background processing"
        title="Jobs"
        description="Extraction and embedding jobs run in the Celery worker. Active jobs refresh every 2 seconds."
      />
      {firstError && <ErrorState error={firstError} className="mb-4" onRetry={() => void papers.refetch()} />}
      {loading && <Skeleton className="h-40" />}
      {!loading && jobs.length === 0 && !firstError && (
        <EmptyState
          icon={<Activity className="h-5 w-5" />}
          title="No jobs yet"
          description={
            paperList.length === 0 ? (
              "Upload a paper first."
            ) : (
              <>
                Open a paper from the <Link to={`/w/${workspaceId}`} className="text-accent hover:underline">library</Link> and start an extraction or embedding.
              </>
            )
          }
        />
      )}
      {active.length > 0 && (
        <section className="mb-6">
          <h2 className="mb-2 text-sm font-semibold">Active · {active.length}</h2>
          <Card>
            <ul className="divide-y divide-line">
              {active.map((job) => (
                <Link key={job.id} to={`/w/${workspaceId}/papers/${job.paper_id}`} className="block hover:bg-surface-2">
                  <JobRow job={job} paperTitle={titles.get(job.paper_id)} />
                </Link>
              ))}
            </ul>
          </Card>
        </section>
      )}
      {finished.length > 0 && (
        <section>
          <h2 className="mb-2 text-sm font-semibold">Recent · {finished.length}</h2>
          <Card>
            <ul className="divide-y divide-line">
              {finished.slice(0, 50).map((job) => (
                <Link key={job.id} to={`/w/${workspaceId}/papers/${job.paper_id}`} className="block hover:bg-surface-2">
                  <JobRow job={job} paperTitle={titles.get(job.paper_id)} />
                </Link>
              ))}
            </ul>
          </Card>
        </section>
      )}
      {papers.data && papers.data.total > papers.data.items.length && (
        <p className="mt-3 text-xs text-subtle">Showing jobs for the newest {papers.data.items.length} of {papers.data.total} papers.</p>
      )}
    </>
  );
}
