import { useCallback } from "react";
import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { jobsApi, papersApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import type { JobKind, PaperUpdate, Uuid } from "@/api/types";
import { isActiveJob } from "@/lib/jobs";

export const PAPERS_PAGE_SIZE = 20;

export function usePapers(workspaceId: Uuid, offset: number, opts: { poll?: boolean } = {}) {
  return useQuery({
    queryKey: qk.papersPage(workspaceId, offset, PAPERS_PAGE_SIZE),
    queryFn: () => papersApi.list(workspaceId, { limit: PAPERS_PAGE_SIZE, offset }),
    placeholderData: keepPreviousData,
    // While any paper is mid-extraction the list refreshes itself.
    refetchInterval: (query) =>
      opts.poll !== false && query.state.data?.items.some((p) => p.status === "processing") ? 5000 : false,
  });
}

/** All papers of a workspace (up to 100, the backend's max page) — for filters and the jobs page. */
export function useAllPapers(workspaceId: Uuid) {
  return useQuery({
    queryKey: [...qk.papers(workspaceId), "all"],
    queryFn: () => papersApi.list(workspaceId, { limit: 100, offset: 0 }),
  });
}

export function usePaper(paperId: Uuid, opts: { poll?: boolean } = {}) {
  return useQuery({
    queryKey: qk.paper(paperId),
    queryFn: () => papersApi.get(paperId),
    refetchInterval: (query) => (opts.poll && query.state.data?.status === "processing" ? 3000 : false),
  });
}

export function useUpdatePaper(paperId: Uuid) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (data: PaperUpdate) => papersApi.update(paperId, data),
    onSuccess: (paper) => {
      qc.setQueryData(qk.paper(paperId), paper);
      return qc.invalidateQueries({ queryKey: qk.papers(paper.workspace_id) });
    },
  });
}

export function useDeletePaper() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ paperId }: { paperId: Uuid; workspaceId: Uuid }) => papersApi.remove(paperId),
    onSuccess: (_v, { paperId, workspaceId }) => {
      qc.removeQueries({ queryKey: qk.paper(paperId) });
      return qc.invalidateQueries({ queryKey: qk.papers(workspaceId) });
    },
  });
}

export function useEmbeddingStatus(paperId: Uuid, opts: { enabled: boolean; poll: boolean }) {
  return useQuery({
    queryKey: qk.embeddingStatus(paperId),
    queryFn: () => papersApi.embeddingStatus(paperId),
    enabled: opts.enabled,
    refetchInterval: (query) => (opts.poll || query.state.data?.run_in_progress ? 3000 : false),
  });
}

export { isActiveJob };

export function usePaperJobs(paperId: Uuid, limit = 10) {
  return useQuery({
    queryKey: qk.paperJobs(paperId),
    queryFn: () => jobsApi.listForPaper(paperId, { limit }),
    refetchInterval: (query) => (query.state.data?.items.some(isActiveJob) ? 2000 : false),
  });
}

export function useSubmitJob(paperId: Uuid) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (kind: JobKind) => jobsApi.submit(paperId, kind),
    onSuccess: () => qc.invalidateQueries({ queryKey: qk.paperJobs(paperId) }),
  });
}

/** Refreshes everything derived from a paper after processing finishes. */
export function useInvalidatePaper() {
  const qc = useQueryClient();
  // Stable identity (useCallback) so effects that depend on it don't re-run every render.
  return useCallback((paperId: Uuid) => qc.invalidateQueries({ queryKey: ["papers", paperId] }), [qc]);
}

export function useSyncExtract(paperId: Uuid) {
  const invalidate = useInvalidatePaper();
  return useMutation({ mutationFn: () => papersApi.extract(paperId), onSettled: () => invalidate(paperId) });
}

export function useSyncEmbed(paperId: Uuid) {
  const invalidate = useInvalidatePaper();
  return useMutation({ mutationFn: () => papersApi.embed(paperId), onSettled: () => invalidate(paperId) });
}
