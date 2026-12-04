/**
 * Maps backend error codes (backend/app/core/exceptions.py) and job error codes
 * (schemas/job.py JobErrorCode) to user-facing text.
 *
 * TS concept: `Record<JobErrorCode, string>` forces an entry for EVERY member of the union:
 * if the backend adds a code and we add it to the type, the compiler flags this table.
 */

import { ApiError } from "./client";
import type { JobErrorCode } from "./types";

const API_ERROR_HINTS: Record<string, string> = {
  AUTHENTICATION_FAILED: "Your session is invalid or expired. Please sign in again.",
  DATABASE_UNAVAILABLE: "The database is unavailable. Check that PostgreSQL is running.",
  DATABASE_EXTENSION_MISSING: "The pgvector extension is missing in the database.",
  GROBID_UNAVAILABLE: "GROBID is enabled but unreachable.",
  EMBEDDING_MODEL_UNAVAILABLE: "The local embedding model is unavailable on the server. Keyword search still works.",
  LLM_NOT_CONFIGURED: "No LLM is configured on the server (LLM_PROVIDER=disabled).",
  LLM_UNAVAILABLE: "The LLM provider is unreachable. Check that Ollama is running.",
  LLM_TIMEOUT: "The LLM did not answer in time. Try fewer passages (lower top-k) or retry.",
  LLM_INVALID_RESPONSE: "The LLM returned an unusable response. Retry the question.",
  RAG_CONTEXT_OVERFLOW: "No retrieved passage fits the context budget.",
  JOBS_UNAVAILABLE: "Background jobs are disabled on the server (JOBS_ENABLED=false). Use the direct actions instead.",
  BROKER_UNAVAILABLE: "The job queue (Redis) is unavailable, so the job could not be queued.",
  JOB_CONFLICT: "Another job is already active for this paper.",
  PAPER_BUSY: "An extraction of this paper is already running.",
  PAPER_NOT_PROCESSED: "The paper must be extracted before it can be embedded.",
  EMBEDDING_RUN_ACTIVE: "An embedding run for this paper is already active.",
  PAYLOAD_TOO_LARGE: "The file is larger than the server's upload limit.",
  UNSUPPORTED_MEDIA_TYPE: "Only PDF files (.pdf, application/pdf) can be uploaded.",
  BACKEND_UNREACHABLE: "The SYNTHORA API is not reachable. Is uvicorn running on port 8000?",
  NETWORK_ERROR: "Network error: could not reach the SYNTHORA API.",
};

/** The backend's message is already user-safe; we prefer it and add a hint only for infra errors. */
export function describeError(error: unknown): { title: string; message: string; code: string | null } {
  if (error instanceof ApiError) {
    const hint = API_ERROR_HINTS[error.code];
    const validation = error.code === "VALIDATION_ERROR" ? formatValidation(error.details) : null;
    return {
      title: titleFor(error),
      message: validation ?? (error.message || hint || "Unexpected error."),
      code: error.code,
    };
  }
  if (error instanceof Error) return { title: "Something went wrong", message: error.message, code: null };
  return { title: "Something went wrong", message: "Unexpected error.", code: null };
}

export function errorHint(error: unknown): string | null {
  return error instanceof ApiError ? (API_ERROR_HINTS[error.code] ?? null) : null;
}

function titleFor(error: ApiError): string {
  if (error.status === 0 || error.code === "BACKEND_UNREACHABLE") return "Cannot reach the server";
  if (error.status === 401) return "Not signed in";
  if (error.status === 404) return "Not found";
  if (error.status === 409) return "Conflict";
  if (error.status === 413) return "File too large";
  if (error.status === 415) return "Unsupported file";
  if (error.status === 422) return "Invalid request";
  if (error.status >= 500) return "Service unavailable";
  return "Request failed";
}

function formatValidation(details: Array<Record<string, unknown>> | null): string | null {
  if (!details || details.length === 0) return null;
  return details
    .map((d) => {
      const loc = Array.isArray(d.loc) ? d.loc.filter((p) => p !== "body").join(".") : "";
      const msg = typeof d.msg === "string" ? d.msg : "invalid value";
      return loc ? `${loc}: ${msg}` : msg;
    })
    .join("; ");
}

export const JOB_ERROR_TEXT: Record<JobErrorCode, string> = {
  dispatch_failed: "Could not be handed to the job queue.",
  retries_exhausted: "Failed after the maximum number of retries.",
  worker_lost: "The worker stopped while running this job.",
  internal_error: "An internal error occurred in the worker.",
  database_error: "A database error stopped the job.",
  broker_unavailable: "The job queue (Redis) was unavailable.",
  extraction_failed: "Extraction failed for this PDF.",
  superseded: "Replaced by a newer job or a direct run.",
  paper_busy: "The paper was busy with another extraction.",
  paper_not_processed: "The paper was not extracted yet.",
  paper_changed: "The paper was re-extracted or deleted during the run.",
  model_unavailable: "The embedding model was unavailable.",
  embedding_run_active: "Another embedding run was active.",
  conflict: "Conflicted with another operation on the paper.",
};

export const PAPER_FAILURE_TEXT: Record<string, string> = {
  file_missing: "The stored PDF file is missing.",
  pdf_corrupted: "The PDF is corrupted or unreadable.",
  pdf_encrypted: "The PDF is encrypted.",
  too_many_pages: "The PDF has more pages than the server allows.",
  extraction_error: "Extraction failed with an internal error.",
};
