/**
 * One function per backend route, grouped by router. Paths and bodies match
 * backend/app/api/v1/endpoints/*.py exactly.
 *
 * TS concept: `satisfies` / explicit return types. Each function's return type is spelled out
 * (`Promise<Page<PaperRead>>`) so a mismatch with `request<T>` is caught at the definition,
 * and React Query hooks infer their `data` type from it automatically.
 */

import { ApiError, buildUrl, notifyUnauthorized, request, toApiError, tokenStore } from "./client";
import type {
  DatabaseHealthResponse,
  EmbeddingHealthResponse,
  EmbeddingRunResponse,
  EmbeddingStatusResponse,
  ExtractionSummary,
  GrobidHealthResponse,
  JobKind,
  JobRead,
  LivenessResponse,
  Page,
  PaperChunkRead,
  PaperPageRead,
  PaperRead,
  PaperReferenceRead,
  PaperSectionRead,
  PaperUpdate,
  RagAskRequest,
  RagAskResponse,
  SearchRequest,
  SearchResponse,
  TokenResponse,
  UserCreate,
  UserRead,
  UserUpdate,
  Uuid,
  WorkspaceCreate,
  WorkspaceRead,
  WorkspaceUpdate,
} from "./types";

export interface PageParams {
  limit?: number;
  offset?: number;
}

export const authApi = {
  register: (data: UserCreate): Promise<UserRead> =>
    request("/auth/register", { method: "POST", json: data, auth: false }),
  /** OAuth2 password form: the email goes in the `username` field. */
  login: (email: string, password: string): Promise<TokenResponse> =>
    request("/auth/login", { method: "POST", form: { username: email, password }, auth: false }),
};

export const usersApi = {
  me: (): Promise<UserRead> => request("/users/me"),
  update: (data: UserUpdate): Promise<UserRead> => request("/users/me", { method: "PATCH", json: data }),
};

export const workspacesApi = {
  list: (params: PageParams = {}): Promise<Page<WorkspaceRead>> => request("/workspaces", { query: { ...params } }),
  get: (id: Uuid): Promise<WorkspaceRead> => request(`/workspaces/${id}`),
  create: (data: WorkspaceCreate): Promise<WorkspaceRead> => request("/workspaces", { method: "POST", json: data }),
  update: (id: Uuid, data: WorkspaceUpdate): Promise<WorkspaceRead> =>
    request(`/workspaces/${id}`, { method: "PATCH", json: data }),
  remove: (id: Uuid): Promise<void> => request(`/workspaces/${id}`, { method: "DELETE" }),
};

export const papersApi = {
  list: (workspaceId: Uuid, params: PageParams = {}): Promise<Page<PaperRead>> =>
    request(`/workspaces/${workspaceId}/papers`, { query: { ...params } }),
  get: (id: Uuid): Promise<PaperRead> => request(`/papers/${id}`),
  update: (id: Uuid, data: PaperUpdate): Promise<PaperRead> => request(`/papers/${id}`, { method: "PATCH", json: data }),
  remove: (id: Uuid): Promise<void> => request(`/papers/${id}`, { method: "DELETE" }),

  /**
   * Multipart upload (field "file"). Uses XMLHttpRequest because fetch() cannot report upload
   * progress. Resolves with the created PaperRead (201) or rejects with ApiError.
   */
  upload: (workspaceId: Uuid, file: File, onProgress?: (fraction: number) => void): Promise<PaperRead> =>
    new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", buildUrl(`/workspaces/${workspaceId}/papers`));
      xhr.setRequestHeader("Accept", "application/json");
      const token = tokenStore.get();
      if (token) xhr.setRequestHeader("Authorization", `Bearer ${token}`);
      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable && onProgress) onProgress(event.loaded / event.total);
      };
      xhr.onerror = () => reject(new ApiError(0, "NETWORK_ERROR", "Network error during upload."));
      xhr.onload = () => {
        let body: unknown = null;
        try {
          body = xhr.responseText ? JSON.parse(xhr.responseText) : null;
        } catch {
          body = null;
        }
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(body as PaperRead);
          return;
        }
        if (xhr.status === 401) notifyUnauthorized();
        reject(toApiError(xhr.status, body, xhr.statusText));
      };
      const form = new FormData();
      form.append("file", file, file.name);
      xhr.send(form);
    }),

  extract: (id: Uuid): Promise<ExtractionSummary> => request(`/papers/${id}/extract`, { method: "POST" }),
  pages: (id: Uuid, params: PageParams = {}): Promise<Page<PaperPageRead>> =>
    request(`/papers/${id}/pages`, { query: { ...params } }),
  sections: (id: Uuid, params: PageParams = {}): Promise<Page<PaperSectionRead>> =>
    request(`/papers/${id}/sections`, { query: { ...params } }),
  chunks: (id: Uuid, params: PageParams = {}): Promise<Page<PaperChunkRead>> =>
    request(`/papers/${id}/chunks`, { query: { ...params } }),
  references: (id: Uuid, params: PageParams = {}): Promise<Page<PaperReferenceRead>> =>
    request(`/papers/${id}/references`, { query: { ...params } }),

  embeddingStatus: (id: Uuid): Promise<EmbeddingStatusResponse> => request(`/papers/${id}/embeddings`),
  embed: (id: Uuid, maxBatches?: number): Promise<EmbeddingRunResponse> =>
    request(`/papers/${id}/embeddings`, { method: "POST", query: { max_batches: maxBatches } }),
};

export const jobsApi = {
  submit: (paperId: Uuid, kind: JobKind): Promise<JobRead> =>
    request(`/papers/${paperId}/jobs`, { method: "POST", json: { kind } }),
  listForPaper: (paperId: Uuid, params: PageParams & { kind?: JobKind } = {}): Promise<Page<JobRead>> =>
    request(`/papers/${paperId}/jobs`, { query: { ...params } }),
  get: (jobId: Uuid): Promise<JobRead> => request(`/jobs/${jobId}`),
};

export const searchApi = {
  search: (body: SearchRequest, signal?: AbortSignal): Promise<SearchResponse> =>
    request("/search", { method: "POST", json: body, signal }),
};

export const ragApi = {
  ask: (body: RagAskRequest, signal?: AbortSignal): Promise<RagAskResponse> =>
    request("/rag/ask", { method: "POST", json: body, signal }),
};

export const healthApi = {
  live: (): Promise<LivenessResponse> => request("/health", { auth: false }),
  db: (): Promise<DatabaseHealthResponse> => request("/health/db", { auth: false }),
  grobid: (): Promise<GrobidHealthResponse> => request("/health/grobid", { auth: false }),
  embeddings: (): Promise<EmbeddingHealthResponse> => request("/health/embeddings", { auth: false }),
};
