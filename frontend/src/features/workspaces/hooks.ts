/**
 * Workspace data hooks (React Query).
 *
 * TS concept: these hooks have no explicit return annotations — React Query infers
 * `UseQueryResult<Page<WorkspaceRead>, Error>` from the `queryFn` return type declared in
 * endpoints.ts. Types flow from one place (types.ts) to every component.
 */

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useParams } from "react-router-dom";
import { workspacesApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import type { WorkspaceCreate, WorkspaceUpdate, Uuid } from "@/api/types";

/** The backend caps limit at 100; the sidebar shows the newest 100 workspaces. */
export const WORKSPACE_LIST_LIMIT = 100;

export function useWorkspaces() {
  return useQuery({ queryKey: qk.workspaces, queryFn: () => workspacesApi.list({ limit: WORKSPACE_LIST_LIMIT }) });
}

export function useWorkspace(id: Uuid | undefined) {
  return useQuery({
    queryKey: qk.workspace(id ?? "none"),
    queryFn: () => workspacesApi.get(id as Uuid),
    enabled: Boolean(id),
  });
}

/** The workspace id from the URL (/w/:workspaceId/...). Throws if used outside those routes. */
export function useWorkspaceId(): Uuid {
  const { workspaceId } = useParams();
  if (!workspaceId) throw new Error("useWorkspaceId used outside a /w/:workspaceId route");
  return workspaceId;
}

export function useCreateWorkspace() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (data: WorkspaceCreate) => workspacesApi.create(data),
    onSuccess: () => qc.invalidateQueries({ queryKey: qk.workspaces }),
  });
}

export function useUpdateWorkspace() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ id, data }: { id: Uuid; data: WorkspaceUpdate }) => workspacesApi.update(id, data),
    onSuccess: (ws) => {
      qc.setQueryData(qk.workspace(ws.id), ws);
      return qc.invalidateQueries({ queryKey: qk.workspaces, exact: true });
    },
  });
}

export function useDeleteWorkspace() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: Uuid) => workspacesApi.remove(id),
    onSuccess: (_void, id) => {
      qc.removeQueries({ queryKey: qk.workspace(id) });
      return qc.invalidateQueries({ queryKey: qk.workspaces, exact: true });
    },
  });
}
