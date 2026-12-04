/**
 * Thin typed HTTP client over fetch.
 *
 * TS concepts:
 *  - `request<T>()` is a generic function: the caller states the response type
 *    (`request<UserRead>(...)`) and gets `Promise<UserRead>` back. The cast happens in ONE place,
 *    here, at the network boundary; nothing else in the app uses `as`.
 *  - `class ApiError extends Error` lets callers narrow with `err instanceof ApiError`, after which
 *    TS knows `err.status` and `err.code` exist.
 *  - `unknown` (not `any`) is used for parsed JSON we have not validated yet: TS forces a check
 *    before property access.
 */

import type { ErrorResponse } from "./types";

export const API_PREFIX = "/api/v1";

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: Array<Record<string, unknown>> | null;

  constructor(status: number, code: string, message: string, details: Array<Record<string, unknown>> | null = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

/** Type guard: `value is ErrorResponse` tells TS the shape when it returns true. */
function isErrorResponse(value: unknown): value is ErrorResponse {
  if (typeof value !== "object" || value === null || !("error" in value)) return false;
  const error = (value as { error: unknown }).error;
  return typeof error === "object" && error !== null && "code" in error && "message" in error;
}

// --- token storage -------------------------------------------------------------------------------

const TOKEN_KEY = "synthora.token";

interface StoredToken {
  token: string;
  /** epoch ms */
  expiresAt: number;
}

let current: StoredToken | null = readStoredToken();
const unauthorizedListeners = new Set<() => void>();

function readStoredToken(): StoredToken | null {
  try {
    const raw = localStorage.getItem(TOKEN_KEY);
    if (!raw) return null;
    const parsed: unknown = JSON.parse(raw);
    if (
      typeof parsed === "object" && parsed !== null &&
      "token" in parsed && typeof parsed.token === "string" &&
      "expiresAt" in parsed && typeof parsed.expiresAt === "number" &&
      parsed.expiresAt > Date.now()
    ) {
      return { token: parsed.token, expiresAt: parsed.expiresAt };
    }
  } catch {
    /* storage unavailable or corrupt: treat as logged out */
  }
  return null;
}

export const tokenStore = {
  get(): string | null {
    if (current && current.expiresAt <= Date.now()) tokenStore.clear();
    return current?.token ?? null;
  },
  expiresAt(): number | null {
    return current?.expiresAt ?? null;
  },
  set(token: string, expiresInSeconds: number): void {
    current = { token, expiresAt: Date.now() + expiresInSeconds * 1000 };
    try {
      localStorage.setItem(TOKEN_KEY, JSON.stringify(current));
    } catch {
      /* in-memory only */
    }
  },
  clear(): void {
    current = null;
    try {
      localStorage.removeItem(TOKEN_KEY);
    } catch {
      /* ignore */
    }
  },
  /** Called whenever an authenticated request gets 401 (expired / revoked token). */
  onUnauthorized(listener: () => void): () => void {
    unauthorizedListeners.add(listener);
    return () => unauthorizedListeners.delete(listener);
  },
};

// --- request -------------------------------------------------------------------------------------

type Query = Record<string, string | number | boolean | null | undefined>;

export interface RequestOptions {
  method?: "GET" | "POST" | "PATCH" | "DELETE";
  /** JSON body (serialised) — mutually exclusive with `form` / `formData`. */
  json?: unknown;
  /** application/x-www-form-urlencoded body (OAuth2 login). */
  form?: Record<string, string>;
  /** multipart body (uploads). The browser sets the boundary header itself. */
  formData?: FormData;
  query?: Query;
  signal?: AbortSignal;
  /** Default true. Login/register pass false. */
  auth?: boolean;
}

/** Also used by uploads (XHR) to build identical URLs. */
export function buildUrl(path: string, query?: Query): string {
  const url = `${API_PREFIX}${path}`;
  if (!query) return url;
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (value !== undefined && value !== null && value !== "") params.set(key, String(value));
  }
  const qs = params.toString();
  return qs ? `${url}?${qs}` : url;
}

/** Converts any non-2xx response into an ApiError carrying the backend's {error:{code,message}}. */
export function toApiError(status: number, body: unknown, statusText: string): ApiError {
  if (isErrorResponse(body)) {
    return new ApiError(status, body.error.code, body.error.message, body.error.details ?? null);
  }
  // The backend wraps EVERY error (even unhandled 500s) in the envelope above, so a 5xx without
  // it comes from the dev proxy: the API process is down (Vite answers 500/502/504).
  if (status >= 500) {
    return new ApiError(status, "BACKEND_UNREACHABLE", "The SYNTHORA API is not reachable. Is uvicorn running on port 8000?");
  }
  return new ApiError(status, "HTTP_ERROR", statusText || `Request failed with status ${status}.`);
}

export function notifyUnauthorized(): void {
  tokenStore.clear();
  unauthorizedListeners.forEach((listener) => listener());
}

export async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { method = "GET", json, form, formData, query, signal, auth = true } = options;
  const headers: Record<string, string> = { Accept: "application/json" };
  let body: BodyInit | undefined;

  if (json !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(json);
  } else if (form) {
    body = new URLSearchParams(form);
  } else if (formData) {
    body = formData;
  }

  const token = auth ? tokenStore.get() : null;
  if (token) headers.Authorization = `Bearer ${token}`;

  let response: Response;
  try {
    response = await fetch(buildUrl(path, query), { method, headers, body, signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiError(0, "NETWORK_ERROR", "Network error: could not reach the SYNTHORA API.");
  }

  if (response.status === 204) return undefined as T;

  const text = await response.text();
  let parsed: unknown = null;
  if (text) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = null;
    }
  }

  if (!response.ok) {
    const error = toApiError(response.status, parsed, response.statusText);
    if (response.status === 401 && auth) notifyUnauthorized();
    throw error;
  }
  return parsed as T;
}
