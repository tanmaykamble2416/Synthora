/**
 * Central React Query keys. `as const` turns each array into a readonly tuple of literal types,
 * so keys are typo-proof and invalidation by prefix (e.g. ["papers", id]) is predictable.
 */
import type { JobKind, Uuid } from "./types";

export const qk = {
  me: ["me"] as const,
  workspaces: ["workspaces"] as const,
  workspace: (id: Uuid) => ["workspaces", id] as const,
  papers: (workspaceId: Uuid) => ["workspaces", workspaceId, "papers"] as const,
  papersPage: (workspaceId: Uuid, offset: number, limit: number) => ["workspaces", workspaceId, "papers", { offset, limit }] as const,
  paper: (id: Uuid) => ["papers", id] as const,
  paperPart: (id: Uuid, part: "pages" | "sections" | "chunks" | "references", offset: number) => ["papers", id, part, offset] as const,
  embeddingStatus: (id: Uuid) => ["papers", id, "embeddings"] as const,
  paperJobs: (id: Uuid, kind?: JobKind) => ["papers", id, "jobs", kind ?? "all"] as const,
  job: (id: Uuid) => ["jobs", id] as const,
  health: ["health"] as const,
};
