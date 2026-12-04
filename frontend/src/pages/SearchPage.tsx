import { useState, type FormEvent } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useMutation } from "@tanstack/react-query";
import { Search as SearchIcon, SearchX } from "lucide-react";
import { searchApi } from "@/api/endpoints";
import type { SearchResponse, SearchResult } from "@/api/types";
import { ErrorState } from "@/components/ErrorState";
import { Badge, Button, Card, EmptyState, Input, PageHeader, Skeleton } from "@/components/ui";
import { ScopeControls, type Scope } from "@/features/search/ScopeControls";
import { useWorkspaceId } from "@/features/workspaces/hooks";
import { pageRange } from "@/lib/format";

const SEARCH_TOP_K_MAX = 50;
const QUERY_MAX = 1000;

export function SearchPage() {
  const workspaceId = useWorkspaceId();
  const [params] = useSearchParams();
  const [query, setQuery] = useState("");
  const [scope, setScope] = useState<Scope>({ mode: "hybrid", paperId: params.get("paper"), topK: 10 });

  const search = useMutation({
    mutationFn: (q: string) =>
      searchApi.search({ query: q, mode: scope.mode, top_k: scope.topK, workspace_id: workspaceId, paper_id: scope.paperId }),
  });

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    const q = query.trim();
    if (q) search.mutate(q);
  }

  return (
    <>
      <PageHeader eyebrow="Retrieval" title="Search" description="Find passages across the processed papers in this workspace." />
      <form onSubmit={onSubmit} className="space-y-3">
        <div className="relative">
          <SearchIcon className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-subtle" />
          <Input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            maxLength={QUERY_MAX}
            placeholder='e.g. "contrastive loss" for retrieval, or: how do transformers handle long context?'
            className="h-11 pr-28 pl-10 text-[15px]"
            autoFocus
          />
          <Button type="submit" size="sm" className="absolute top-1/2 right-2 -translate-y-1/2" loading={search.isPending} disabled={!query.trim()}>
            Search
          </Button>
        </div>
        <ScopeControls workspaceId={workspaceId} value={scope} onChange={setScope} maxTopK={SEARCH_TOP_K_MAX} />
      </form>

      <div className="mt-6">
        {search.isPending && (
          <div className="space-y-3">
            {[0, 1, 2].map((i) => (
              <Skeleton key={i} className="h-28" />
            ))}
          </div>
        )}
        {search.error && <ErrorState error={search.error} onRetry={() => search.variables && search.mutate(search.variables)} />}
        {search.isIdle && (
          <EmptyState
            icon={<SearchIcon className="h-5 w-5" />}
            title="Search your library"
            description="Hybrid combines semantic and keyword retrieval. Keyword mode supports quotes for phrases, OR, and -word to exclude."
          />
        )}
        {search.data && <Results data={search.data} workspaceId={workspaceId} />}
      </div>
    </>
  );
}

function Results({ data, workspaceId }: { data: SearchResponse; workspaceId: string }) {
  if (data.total_results === 0)
    return (
      <EmptyState
        icon={<SearchX className="h-5 w-5" />}
        title="No matching passages"
        description={data.mode === "keyword" ? "Try different terms, or switch to Semantic or Hybrid." : "Only processed and embedded papers are searched semantically. Try Keyword mode or other wording."}
      />
    );
  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs text-subtle">
        <span>
          {data.total_results} result{data.total_results === 1 ? "" : "s"} · {data.mode}
        </span>
        <span className="truncate font-mono" title={data.embedding_config}>
          {data.embedding_config}
        </span>
      </div>
      <ol className="space-y-3">
        {data.results.map((r, i) => (
          <ResultCard key={r.chunk_id} result={r} rank={i + 1} workspaceId={workspaceId} />
        ))}
      </ol>
    </div>
  );
}

function ResultCard({ result: r, rank, workspaceId }: { result: SearchResult; rank: number; workspaceId: string }) {
  return (
    <li>
      <Card className="p-4">
        <div className="mb-2 flex flex-wrap items-start justify-between gap-2">
          <div className="min-w-0">
            <Link to={`/w/${workspaceId}/papers/${r.paper_id}`} className="text-sm font-medium hover:text-accent">
              <span className="mr-2 font-mono text-xs text-subtle">{rank}.</span>
              {r.paper_title || r.paper_filename}
            </Link>
            <div className="mt-0.5 text-xs text-subtle">
              {r.section_heading ? `${r.section_number ? r.section_number + " " : ""}${r.section_heading} · ` : ""}
              {pageRange(r.page_start, r.page_end)}
              {r.content_type === "table" && " · table"}
            </div>
          </div>
          <div className="flex shrink-0 flex-wrap items-center gap-1.5 font-mono text-[11px]">
            <Badge tone="accent" className="font-mono">score {r.score.toFixed(4)}</Badge>
            {r.vector_rank !== null && (
              <Badge className="font-mono">
                vec #{r.vector_rank}
                {r.vector_similarity !== null && ` · ${r.vector_similarity.toFixed(3)}`}
              </Badge>
            )}
            {r.keyword_rank !== null && <Badge className="font-mono">kw #{r.keyword_rank}</Badge>}
          </div>
        </div>
        <p className="line-clamp-6 text-sm leading-relaxed whitespace-pre-wrap text-fg/90">{r.text}</p>
      </Card>
    </li>
  );
}
