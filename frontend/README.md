# SYNTHORA frontend

React 18 + TypeScript (strict) + Vite 6 + Tailwind CSS 4 + TanStack Query.

## Run

```bash
# 1. backend (from backend/): uvicorn app.main:app --reload       -> 127.0.0.1:8000
# 2. Celery worker, Redis, Postgres, Ollama as described in the root README
# 3. frontend
cd frontend
npm install
npm run dev        # http://127.0.0.1:5173
```

The backend has no CORS middleware, so the browser never calls port 8000 directly: Vite proxies
`/api/*` to `SYNTHORA_API_TARGET` (default `http://127.0.0.1:8000`) with a 10-minute timeout for
synchronous extraction, embedding and RAG. A production deployment must serve the built `dist/`
behind the same origin as the API (reverse proxy) or the backend must add CORS.

## Scripts

| Script | What it does |
|---|---|
| `npm run dev` | Dev server with HMR and the API proxy |
| `npm run typecheck` | `tsc -b` in strict mode (`noUncheckedIndexedAccess`, `verbatimModuleSyntax`) |
| `npm run lint` | ESLint (typescript-eslint, react-hooks) |
| `npm test` | Vitest unit tests (API client, citation parsing, formatting) |
| `npm run build` | Typecheck + production bundle in `dist/` |

## Layout

```
src/api/        types.ts (mirrors backend/app/schemas), client.ts (fetch + ApiError + token),
                endpoints.ts (one function per route), errors.ts (code -> message), queryKeys.ts
src/auth/       AuthProvider (JWT, expiry timer, 401 -> logout), route guards
src/components/ UI primitives, toasts, error state, status badges, health indicator
src/features/   workspaces, papers (upload, processing, content tabs, metadata), search, jobs
src/pages/      route components
src/lib/        formatting, citation segmentation, theme, job helpers
```

## Notes

- Auth: OAuth2 password form login; access token kept in localStorage with its expiry. There is no
  refresh token, so the app signs out at expiry or on any 401.
- RAG answers are model-generated and rendered as plain text only. `[S#]` markers are matched
  against the returned `sources` labels; `citations[].first_position` (a Python code-point offset)
  is not used for slicing.
- Processing uses background jobs (`POST /papers/{id}/jobs`) by default; the synchronous
  `/extract` and `/embeddings` endpoints are available as "Run now".
- The backend exposes no PDF download endpoint, so papers are shown as extracted pages/sections.
