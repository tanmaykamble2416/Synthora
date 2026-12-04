/**
 * TypeScript mirrors of the backend's Pydantic schemas (backend/app/schemas/*.py).
 *
 * TS concepts used here:
 *  - `type X = "a" | "b"` is a *string-literal union*: the compiler only accepts those exact strings,
 *    like Python's `Literal["a", "b"]`. A `switch` over it can be checked for exhaustiveness.
 *  - `T | null` mirrors `Optional[T]` / `T | None`: the backend always SENDS these keys (FastAPI
 *    serialises None as null), so they are `null`-able rather than optional (`?:`).
 *  - `Page<T>` is a *generic*: one definition reused for every list endpoint, like `Page[T]` in Python.
 *  - UUIDs and datetimes arrive as JSON strings; the aliases document intent without runtime cost.
 */

export type Uuid = string;
/** ISO-8601 timestamp, e.g. "2026-11-19T10:15:00.123456Z". */
export type IsoDateTime = string;

// --- common.py / error.py ------------------------------------------------------------------------

export interface Page<T> {
  items: T[];
  total: number;
  limit: number;
  offset: number;
}

export interface ErrorBody {
  code: string;
  message: string;
  details?: Array<Record<string, unknown>> | null;
}

export interface ErrorResponse {
  error: ErrorBody;
}

// --- auth.py / user.py ---------------------------------------------------------------------------

export interface TokenResponse {
  access_token: string;
  token_type: "bearer";
  expires_in: number;
}

export interface UserRead {
  id: Uuid;
  email: string;
  full_name: string | null;
  is_active: boolean;
  created_at: IsoDateTime;
}

export interface UserCreate {
  email: string;
  password: string;
  full_name?: string | null;
}

export interface UserUpdate {
  full_name?: string | null;
  password?: string;
  current_password?: string;
}

// --- workspace.py --------------------------------------------------------------------------------

export interface WorkspaceRead {
  id: Uuid;
  name: string;
  description: string | null;
  created_at: IsoDateTime;
  updated_at: IsoDateTime;
}

export interface WorkspaceCreate {
  name: string;
  description?: string | null;
}

export type WorkspaceUpdate = Partial<WorkspaceCreate>;

// --- paper.py ------------------------------------------------------------------------------------

/** models/paper.py PAPER_STATUSES. The schema types it as `str`; these are the DB-enforced values. */
export type PaperStatus = "uploaded" | "processing" | "processed" | "failed";
export type StructureSource = "grobid" | "page_fallback";
export type GrobidOutcome = "used" | "disabled" | "unavailable" | "timeout" | "invalid_response" | "error";

export interface Author {
  name: string;
  affiliation: string | null;
}

export interface PaperRead {
  id: Uuid;
  workspace_id: Uuid;
  original_filename: string;
  sha256: string;
  file_size_bytes: number;
  page_count: number | null;
  /** Typed as `string` in Pydantic; usually one of PaperStatus. */
  status: PaperStatus | (string & {});
  failure_code: string | null;
  title: string | null;
  abstract: string | null;
  authors: Author[] | null;
  publication_year: number | null;
  doi: string | null;
  venue: string | null;
  processed_at: IsoDateTime | null;
  structure_source: StructureSource | null;
  grobid_outcome: GrobidOutcome | null;
  last_extraction_failure_code: string | null;
  last_extraction_attempt_at: IsoDateTime | null;
  created_at: IsoDateTime;
  updated_at: IsoDateTime;
}

/** PaperUpdate: send only the fields that changed; `null` clears a field. */
export interface PaperUpdate {
  title?: string | null;
  abstract?: string | null;
  authors?: Array<{ name: string; affiliation?: string | null }> | null;
  publication_year?: number | null;
  doi?: string | null;
  venue?: string | null;
}

// --- extraction.py / structure.py ----------------------------------------------------------------

export interface ExtractionSummary {
  paper_id: Uuid;
  status: "processed" | "failed";
  paper_status: "processed" | "failed";
  failure_code: string | null;
  retained_previous_extraction: boolean;
  page_count: number;
  text_pages: number;
  low_text_pages: number;
  empty_pages: number;
  needs_ocr_pages: number;
  total_characters: number;
  total_words: number;
  structure_source: StructureSource | null;
  grobid_outcome: GrobidOutcome | null;
  section_count: number;
  chunk_count: number;
  reference_count: number;
  metadata_fields_filled: string[];
  processed_at: IsoDateTime | null;
}

export interface PaperPageRead {
  page_number: number;
  text: string;
  char_count: number;
  word_count: number;
  extraction_status: "text" | "low_text" | "empty";
  needs_ocr: boolean;
}

export interface PaperSectionRead {
  id: Uuid;
  order_index: number;
  level: number;
  section_number: string | null;
  heading: string | null;
  section_type: string;
  text: string;
  page_start: number;
  page_end: number;
}

export type ContentType = "text" | "table";

export interface PaperChunkRead {
  chunk_index: number;
  section_id: Uuid | null;
  section_number: string | null;
  section_heading: string | null;
  section_type: string | null;
  content_type: ContentType | null;
  text: string;
  token_count: number;
  token_count_method: string;
  page_start: number;
  page_end: number;
}

export interface PaperReferenceRead {
  ref_index: number;
  raw_text: string | null;
  title: string | null;
  authors: string[] | null;
  publication_year: number | null;
  venue: string | null;
  doi: string | null;
  page_start: number | null;
  page_end: number | null;
}

// --- embedding.py (status + run) -----------------------------------------------------------------

export interface EmbeddingStatusResponse {
  paper_id: Uuid;
  embedding_config: string;
  paper_status: string;
  total_chunks: number;
  embedded: number;
  skipped: number;
  skipped_too_long: number;
  skipped_empty: number;
  failed: number;
  retryable_failed: number;
  exhausted: number;
  not_attempted: number;
  remaining_pending: number;
  would_process: number;
  max_attempts: number;
  run_in_progress: boolean;
  model_files_present: boolean;
}

export interface EmbeddingRunResponse {
  paper_id: Uuid;
  embedding_config: string;
  run: {
    discovered: number;
    embedded: number;
    skipped: number;
    failed: number;
    already_embedded: number;
    vanished: number;
    batches_processed: number;
    duration_ms: number;
    stopped_reason: string;
    stop_detail: { stage: string; code: string; message: string } | null;
  };
  paper: { remaining_pending: number | null; exhausted: number | null };
}

// --- retrieval.py --------------------------------------------------------------------------------

export type SearchMode = "vector" | "keyword" | "hybrid";

export interface SearchRequest {
  query: string;
  mode?: SearchMode;
  workspace_id?: Uuid | null;
  paper_id?: Uuid | null;
  top_k?: number;
}

export interface SearchResult {
  chunk_id: Uuid;
  paper_id: Uuid;
  workspace_id: Uuid;
  paper_title: string | null;
  paper_filename: string;
  section_heading: string | null;
  section_number: string | null;
  chunk_index: number;
  content_type: ContentType | null;
  text: string;
  page_start: number;
  page_end: number;
  score: number;
  retrieval_method: SearchMode;
  vector_rank: number | null;
  keyword_rank: number | null;
  vector_similarity: number | null;
  keyword_score: number | null;
}

export interface SearchResponse {
  query: string;
  mode: SearchMode;
  embedding_config: string;
  total_results: number;
  results: SearchResult[];
}

// --- rag.py --------------------------------------------------------------------------------------

export type RagStatus = "answered" | "insufficient_evidence" | "no_relevant_sources";
export type CitationWarningCode =
  | "unknown_source"
  | "malformed_marker"
  | "uncited_answer"
  | "answer_truncated"
  | "prompt_possibly_truncated";
export type ExclusionReason = "duplicate_chunk" | "duplicate_text" | "empty_text" | "exceeds_budget" | "budget_exhausted";

export type RagAskRequest = SearchRequest;

export interface RagSource {
  label: string;
  retrieval_rank: number;
  chunk_id: Uuid;
  paper_id: Uuid;
  workspace_id: Uuid;
  paper_title: string | null;
  paper_filename: string;
  section_heading: string | null;
  section_number: string | null;
  chunk_index: number;
  content_type: ContentType | null;
  page_start: number;
  page_end: number;
  text: string;
  score: number;
  vector_rank: number | null;
  keyword_rank: number | null;
  token_count: number;
}

export interface RagCitation {
  citation_id: string;
  occurrences: number;
  /** Python code-point offset — NOT a JS string index. Do not slice `answer` with it. */
  first_position: number;
  chunk_id: Uuid;
  paper_id: Uuid;
  paper_title: string | null;
  section_heading: string | null;
  page_start: number;
  page_end: number;
}

export interface RagCitationWarning {
  code: CitationWarningCode;
  marker: string | null;
  label: string | null;
  message: string;
}

export interface RagAskResponse {
  query: string;
  status: RagStatus;
  answer: string;
  insufficient_evidence: boolean;
  llm_called: boolean;
  citations: RagCitation[];
  sources: RagSource[];
  uncited_labels: string[];
  citation_warnings: RagCitationWarning[];
  retrieval: { mode: SearchMode; top_k: number; embedding_config: string; hits_retrieved: number };
  context: {
    token_budget: number;
    tokens_used: number;
    token_method: string;
    tokens_estimated: boolean;
    excluded: Array<{
      chunk_id: Uuid;
      paper_id: Uuid;
      retrieval_rank: number;
      reason: ExclusionReason;
      token_count: number | null;
      duplicate_of: string | null;
    }>;
  } | null;
  generation: {
    provider: string;
    model: string;
    finish_reason: string | null;
    prompt_version: string | null;
    prompt_tokens_estimate: number | null;
    reported_input_tokens: number | null;
    reported_output_tokens: number | null;
    latency_ms: number;
  } | null;
  timing: { retrieval_ms: number; generation_ms: number; total_ms: number };
}

// --- job.py --------------------------------------------------------------------------------------

export type JobKind = "extraction" | "embedding";
export type JobStatus = "queued" | "running" | "succeeded" | "failed";
export type JobErrorCode =
  | "dispatch_failed"
  | "retries_exhausted"
  | "worker_lost"
  | "internal_error"
  | "database_error"
  | "broker_unavailable"
  | "extraction_failed"
  | "superseded"
  | "paper_busy"
  | "paper_not_processed"
  | "paper_changed"
  | "model_unavailable"
  | "embedding_run_active"
  | "conflict";

export interface JobRead {
  id: Uuid;
  paper_id: Uuid;
  kind: JobKind;
  status: JobStatus;
  error_code: JobErrorCode | null;
  /** Counts and fixed labels only; shape differs per kind, so it stays a loose record. */
  result: Record<string, unknown> | null;
  retry_count: number;
  slices_completed: number;
  dispatched: boolean;
  stalled: boolean;
  next_attempt_at: IsoDateTime;
  created_at: IsoDateTime;
  started_at: IsoDateTime | null;
  finished_at: IsoDateTime | null;
}

// --- health.py -----------------------------------------------------------------------------------

export interface LivenessResponse {
  status: "ok";
  app_name: string;
  version: string;
  environment: string;
}

export interface DatabaseHealthResponse {
  status: "ok";
  database: string;
  server_version: string;
  pgvector_version: string;
  latency_ms: number;
}

export interface EmbeddingHealthResponse {
  status: "ok";
  model: string;
  revision: string;
  dimension: number;
  max_input_tokens: number;
  pooling: string;
  embedding_config: string;
  loaded: boolean;
}

export interface GrobidHealthResponse {
  status: "ok" | "disabled";
  latency_ms: number | null;
}
