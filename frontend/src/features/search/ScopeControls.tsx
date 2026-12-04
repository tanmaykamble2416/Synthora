import type { SearchMode, Uuid } from "@/api/types";
import { Segmented, Select } from "@/components/ui";
import { useAllPapers } from "@/features/papers/hooks";
import { paperDisplayTitle } from "@/lib/format";

const MODE_OPTIONS: ReadonlyArray<{ key: SearchMode; label: string; title: string }> = [
  { key: "hybrid", label: "Hybrid", title: "Vector + keyword, fused by Reciprocal Rank Fusion" },
  { key: "vector", label: "Semantic", title: "Cosine similarity over embeddings (embedded chunks only)" },
  { key: "keyword", label: "Keyword", title: "PostgreSQL full-text search: \"phrases\", OR, -exclude" },
];

export interface Scope {
  mode: SearchMode;
  paperId: Uuid | null;
  topK: number;
}

/** Scope = the current workspace, optionally narrowed to one processed paper. */
export function ScopeControls({ workspaceId, value, onChange, maxTopK }: { workspaceId: Uuid; value: Scope; onChange: (s: Scope) => void; maxTopK: number }) {
  const papers = useAllPapers(workspaceId);
  const processed = papers.data?.items.filter((p) => p.status === "processed") ?? [];
  const topKOptions = [3, 5, 8, 10, 15, 20, 30, 50].filter((n) => n <= maxTopK);
  return (
    <div className="flex flex-wrap items-center gap-2">
      <Segmented options={MODE_OPTIONS} value={value.mode} onChange={(mode) => onChange({ ...value, mode })} size="sm" />
      <Select
        aria-label="Scope"
        className="h-8 w-auto max-w-[280px] text-xs"
        value={value.paperId ?? ""}
        onChange={(e) => onChange({ ...value, paperId: e.target.value || null })}
      >
        <option value="">All papers in this workspace</option>
        {processed.map((p) => (
          <option key={p.id} value={p.id}>
            {paperDisplayTitle(p).slice(0, 80)}
          </option>
        ))}
        {value.paperId && !processed.some((p) => p.id === value.paperId) && <option value={value.paperId}>Selected paper</option>}
      </Select>
      <Select aria-label="Top K" className="h-8 w-auto text-xs" value={value.topK} onChange={(e) => onChange({ ...value, topK: Number(e.target.value) })}>
        {topKOptions.map((n) => (
          <option key={n} value={n}>
            top {n}
          </option>
        ))}
      </Select>
    </div>
  );
}
