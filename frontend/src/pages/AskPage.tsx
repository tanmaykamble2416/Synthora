/**
 * RAG: ask a question answered from this workspace's papers, with [S#] citations.
 *
 * Safety: `answer` and warning markers are model-generated and untrusted. They are rendered only
 * as React text nodes (never dangerouslySetInnerHTML). Citation metadata comes from `sources`
 * (retrieval), never from model text.
 */

import { useMemo, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useMutation } from "@tanstack/react-query";
import { ChevronDown, Clock, MessageSquareQuote, SendHorizontal, ShieldAlert } from "lucide-react";
import { ApiError } from "@/api/client";
import { ragApi } from "@/api/endpoints";
import type { RagAskResponse, RagSource } from "@/api/types";
import { ErrorState } from "@/components/ErrorState";
import { Alert, Badge, Button, Card, EmptyState, PageHeader, ProgressBar, Textarea } from "@/components/ui";
import { ScopeControls, type Scope } from "@/features/search/ScopeControls";
import { useWorkspaceId } from "@/features/workspaces/hooks";
import { segmentAnswer } from "@/lib/citations";
import { cn, formatMs, pageRange } from "@/lib/format";

const RAG_TOP_K_MAX = 20;

export function AskPage() {
  const workspaceId = useWorkspaceId();
  const [params] = useSearchParams();
  const [question, setQuestion] = useState("");
  const [scope, setScope] = useState<Scope>({ mode: "hybrid", paperId: params.get("paper"), topK: 8 });
  const abortRef = useRef<AbortController | null>(null);

  const ask = useMutation({
    mutationFn: (q: string) => {
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;
      return ragApi.ask({ query: q, mode: scope.mode, top_k: scope.topK, workspace_id: workspaceId, paper_id: scope.paperId }, controller.signal);
    },
  });

  function submit(e?: FormEvent) {
    e?.preventDefault();
    const q = question.trim();
    if (q && !ask.isPending) ask.mutate(q);
  }

  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) submit();
  }

  const aborted = ask.error instanceof DOMException && ask.error.name === "AbortError";

  return (
    <>
      <PageHeader eyebrow="Retrieval-augmented generation" title="Ask your library" description="Answers are generated only from passages retrieved from your papers, and cite them." />
      <form onSubmit={submit} className="space-y-3">
        <Card className="p-2 focus-within:border-accent">
          <Textarea
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={onKeyDown}
            maxLength={1000}
            rows={3}
            placeholder="e.g. What evaluation metrics do these papers use for retrieval quality?"
            className="resize-none border-0 bg-transparent focus:ring-0"
            autoFocus
          />
          <div className="flex items-center justify-between gap-2 px-1 pb-1">
            <span className="text-[11px] text-subtle">{question.length}/1000 · Ctrl+Enter to send</span>
            <div className="flex gap-2">
              {ask.isPending && (
                <Button variant="ghost" size="sm" onClick={() => abortRef.current?.abort()}>
                  Cancel
                </Button>
              )}
              <Button type="submit" size="sm" icon={<SendHorizontal className="h-3.5 w-3.5" />} loading={ask.isPending} disabled={!question.trim()}>
                Ask
              </Button>
            </div>
          </div>
        </Card>
        <ScopeControls workspaceId={workspaceId} value={scope} onChange={setScope} maxTopK={RAG_TOP_K_MAX} />
      </form>

      <div className="mt-6">
        {ask.isPending && (
          <Card className="p-5">
            <div className="mb-3 flex items-center gap-2 text-sm text-muted">
              <MessageSquareQuote className="h-4 w-4 text-accent" />
              Retrieving passages and generating an answer with the local model…
            </div>
            <ProgressBar indeterminate />
            <p className="mt-3 text-xs text-subtle">A local LLM can take from several seconds to a few minutes.</p>
          </Card>
        )}
        {ask.error && !aborted && <AskError error={ask.error} onRetry={() => ask.variables && ask.mutate(ask.variables)} />}
        {aborted && <Alert tone="info">Request cancelled.</Alert>}
        {ask.isIdle && (
          <EmptyState
            icon={<MessageSquareQuote className="h-5 w-5" />}
            title="Ask a research question"
            description="SYNTHORA retrieves the most relevant passages from your processed papers and asks the configured LLM to answer from them only, citing each source as [S1], [S2], …"
          />
        )}
        {ask.data && <AnswerView data={ask.data} workspaceId={workspaceId} />}
      </div>
    </>
  );
}

function AskError({ error, onRetry }: { error: unknown; onRetry: () => void }) {
  if (error instanceof ApiError && error.code === "LLM_NOT_CONFIGURED") {
    return (
      <Alert tone="warn" title="No language model configured">
        The server has <code className="font-mono">LLM_PROVIDER=disabled</code>. Configure an OpenAI-compatible provider (e.g. Ollama) to enable answers. Search still works.
      </Alert>
    );
  }
  return <ErrorState error={error} onRetry={onRetry} />;
}

function AnswerView({ data, workspaceId }: { data: RagAskResponse; workspaceId: string }) {
  const [active, setActive] = useState<string | null>(null);
  const sourceRefs = useRef(new Map<string, HTMLLIElement>());
  const labels = useMemo(() => new Set(data.sources.map((s) => s.label)), [data.sources]);
  const segments = useMemo(() => segmentAnswer(data.answer, labels), [data.answer, labels]);
  const cited = useMemo(() => new Set(data.citations.map((c) => c.citation_id)), [data.citations]);

  function focusSource(label: string) {
    setActive(label);
    sourceRefs.current.get(label)?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  return (
    <div className="grid gap-6 xl:grid-cols-[1fr_360px]">
      <div className="min-w-0 space-y-4">
        {data.status === "no_relevant_sources" && (
          <Alert tone="warn" title="No relevant sources found">
            Nothing usable was retrieved, so the model was not called. Make sure papers are extracted and embedded, try Keyword mode, or rephrase.
          </Alert>
        )}
        {data.status === "insufficient_evidence" && (
          <Alert tone="warn" title="Insufficient evidence">
            The model reported that the retrieved passages are not enough to answer this question.
          </Alert>
        )}

        <Card className="p-5">
          <div className="mb-3 flex items-center justify-between gap-2">
            <h2 className="text-xs font-semibold tracking-wide text-subtle uppercase">Answer</h2>
            <StatusBadge status={data.status} />
          </div>
          {/* Plain text only: React escapes every segment. */}
          <div className="text-[15px] leading-7 whitespace-pre-wrap">
            {segments.map((seg, i) =>
              seg.kind === "text" ? (
                <span key={i}>{seg.text}</span>
              ) : (
                <button
                  key={i}
                  type="button"
                  onClick={() => focusSource(seg.label)}
                  onMouseEnter={() => setActive(seg.label)}
                  className={cn(
                    "mx-0.5 inline-flex -translate-y-px items-center rounded px-1.5 py-0 align-baseline font-mono text-[11px] font-semibold transition-colors",
                    active === seg.label ? "bg-accent text-accent-fg" : "bg-accent-soft text-accent hover:bg-accent hover:text-accent-fg",
                  )}
                  aria-label={`Source ${seg.label}`}
                >
                  {seg.label}
                </button>
              ),
            )}
          </div>
          <div className="mt-4 flex items-start gap-2 rounded-md bg-surface-2 px-3 py-2 text-[11px] text-subtle">
            <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            A citation shows which passage a statement refers to; it does not prove the statement is correct or supported by that passage. Verify against the source.
          </div>
        </Card>

        {data.citation_warnings.length > 0 && (
          <Alert tone="warn" title="Citation warnings">
            <ul className="mt-1 list-disc space-y-0.5 pl-4 text-xs">
              {data.citation_warnings.map((w, i) => (
                <li key={i}>
                  {w.message}
                  {w.marker && (
                    <>
                      {" "}
                      <code className="font-mono">{w.marker}</code>
                    </>
                  )}
                </li>
              ))}
            </ul>
          </Alert>
        )}

        <Diagnostics data={data} />
      </div>

      <aside className="space-y-2 xl:sticky xl:top-0 xl:max-h-[calc(100vh-4rem)] xl:self-start xl:overflow-y-auto">
        <h2 className="text-xs font-semibold tracking-wide text-subtle uppercase">
          Sources <span className="font-normal">· {data.sources.length}</span>
        </h2>
        {data.sources.length === 0 ? (
          <p className="text-sm text-muted">No passages were sent to the model.</p>
        ) : (
          <ol className="space-y-2">
            {data.sources.map((s) => (
              <SourceCard
                key={s.label}
                source={s}
                cited={cited.has(s.label)}
                active={active === s.label}
                workspaceId={workspaceId}
                onHover={() => setActive(s.label)}
                refCallback={(el) => {
                  if (el) sourceRefs.current.set(s.label, el);
                  else sourceRefs.current.delete(s.label);
                }}
              />
            ))}
          </ol>
        )}
      </aside>
    </div>
  );
}

function StatusBadge({ status }: { status: RagAskResponse["status"] }) {
  if (status === "answered") return <Badge tone="success" dot>Answered</Badge>;
  if (status === "insufficient_evidence") return <Badge tone="warn" dot>Insufficient evidence</Badge>;
  return <Badge dot>No sources</Badge>;
}

function SourceCard({
  source: s,
  cited,
  active,
  workspaceId,
  onHover,
  refCallback,
}: {
  source: RagSource;
  cited: boolean;
  active: boolean;
  workspaceId: string;
  onHover: () => void;
  refCallback: (el: HTMLLIElement | null) => void;
}) {
  const [expanded, setExpanded] = useState(false);
  return (
    <li ref={refCallback} onMouseEnter={onHover}>
      <Card className={cn("p-3 transition-colors", active ? "border-accent ring-2 ring-accent-soft" : "", !cited && "opacity-70")}>
        <div className="mb-1.5 flex items-center justify-between gap-2">
          <span className={cn("rounded px-1.5 font-mono text-[11px] font-semibold", cited ? "bg-accent-soft text-accent" : "bg-surface-3 text-subtle")}>{s.label}</span>
          <span className="text-[11px] text-subtle">{cited ? pageRange(s.page_start, s.page_end) : `not cited · ${pageRange(s.page_start, s.page_end)}`}</span>
        </div>
        <Link to={`/w/${workspaceId}/papers/${s.paper_id}`} className="line-clamp-2 text-sm font-medium hover:text-accent">
          {s.paper_title || s.paper_filename}
        </Link>
        {s.section_heading && (
          <div className="mt-0.5 truncate text-xs text-subtle">
            {s.section_number ? `${s.section_number} ` : ""}
            {s.section_heading}
          </div>
        )}
        <p className={cn("mt-2 text-xs leading-relaxed whitespace-pre-wrap text-muted", !expanded && "line-clamp-5")}>{s.text}</p>
        <div className="mt-1.5 flex items-center justify-between">
          <button type="button" className="text-[11px] text-accent hover:underline" onClick={() => setExpanded((e) => !e)}>
            {expanded ? "Show less" : "Show full passage"}
          </button>
          <span className="font-mono text-[10px] text-subtle">
            rank {s.retrieval_rank} · {s.token_count} tok
          </span>
        </div>
      </Card>
    </li>
  );
}

function Diagnostics({ data }: { data: RagAskResponse }) {
  const [open, setOpen] = useState(false);
  return (
    <Card>
      <button type="button" onClick={() => setOpen((o) => !o)} className="flex w-full items-center justify-between px-4 py-3 text-left text-sm">
        <span className="flex items-center gap-2 text-muted">
          <Clock className="h-4 w-4" />
          {formatMs(data.timing.total_ms)} total · {data.retrieval.hits_retrieved} retrieved · {data.sources.length} used
          {data.generation && ` · ${data.generation.model}`}
        </span>
        <ChevronDown className={cn("h-4 w-4 text-subtle transition-transform", open && "rotate-180")} />
      </button>
      {open && (
        <div className="grid gap-4 border-t border-line px-4 py-3 text-xs sm:grid-cols-3">
          <DiagGroup
            title="Retrieval"
            rows={[
              ["Mode", data.retrieval.mode],
              ["Top-k", data.retrieval.top_k],
              ["Hits", data.retrieval.hits_retrieved],
              ["Time", formatMs(data.timing.retrieval_ms)],
            ]}
          />
          <DiagGroup
            title="Context"
            rows={
              data.context
                ? [
                    ["Tokens", `${data.context.tokens_used} / ${data.context.token_budget}${data.context.tokens_estimated ? " (est.)" : ""}`],
                    ["Counter", data.context.token_method],
                    ["Excluded", data.context.excluded.length],
                    ["Uncited", data.uncited_labels.join(", ") || "none"],
                  ]
                : [["Context", "none"]]
            }
          />
          <DiagGroup
            title="Generation"
            rows={
              data.generation
                ? [
                    ["Provider", data.generation.provider],
                    ["Model", data.generation.model],
                    ["Finish", data.generation.finish_reason ?? "—"],
                    ["Tokens in/out", `${data.generation.reported_input_tokens ?? "?"} / ${data.generation.reported_output_tokens ?? "?"}`],
                    ["Latency", formatMs(data.generation.latency_ms)],
                  ]
                : [["LLM called", data.llm_called ? "yes" : "no"]]
            }
          />
          {data.context && data.context.excluded.length > 0 && (
            <div className="sm:col-span-3">
              <div className="mb-1 font-medium text-muted">Excluded passages</div>
              <ul className="space-y-0.5 font-mono text-[11px] text-subtle">
                {data.context.excluded.map((e) => (
                  <li key={`${e.chunk_id}-${e.retrieval_rank}`}>
                    rank {e.retrieval_rank}: {e.reason.replace(/_/g, " ")}
                    {e.duplicate_of && ` (duplicate of ${e.duplicate_of})`}
                    {e.token_count !== null && ` · ${e.token_count} tok`}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </Card>
  );
}

function DiagGroup({ title, rows }: { title: string; rows: Array<[string, string | number]> }) {
  return (
    <div>
      <div className="mb-1 font-medium text-muted">{title}</div>
      <dl className="space-y-0.5">
        {rows.map(([k, v]) => (
          <div key={k} className="flex justify-between gap-2">
            <dt className="text-subtle">{k}</dt>
            <dd className="truncate text-right font-mono" title={String(v)}>
              {v}
            </dd>
          </div>
        ))}
      </dl>
    </div>
  );
}
