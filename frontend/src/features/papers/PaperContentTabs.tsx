/**
 * Tabs for the extracted content of a paper: sections, chunks, pages, references, jobs.
 * Each tab is a paginated query that only runs while the tab is visible.
 */

import { useState, type ReactNode } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { BookMarked, FileText, Layers, ListTree, ScanLine } from "lucide-react";
import { papersApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import type { Page, PaperRead } from "@/api/types";
import { ErrorState } from "@/components/ErrorState";
import { Badge, Card, EmptyState, Pagination, Skeleton, Tabs } from "@/components/ui";
import { JobRow } from "@/features/jobs/JobList";
import { pageRange } from "@/lib/format";
import { usePaperJobs } from "./hooks";

type TabKey = "sections" | "chunks" | "pages" | "references" | "jobs";
type Part = Exclude<TabKey, "jobs">;

const PAGE_SIZE: Record<Part, number> = { sections: 25, chunks: 20, pages: 10, references: 50 };

/** Generic paginated list: `T` is inferred from `fetcher`'s return type. */
function PagedList<T>({
  paperId,
  part,
  fetcher,
  render,
  empty,
}: {
  paperId: string;
  part: Part;
  fetcher: (offset: number, limit: number) => Promise<Page<T>>;
  render: (item: T) => ReactNode;
  empty: ReactNode;
}) {
  const [offset, setOffset] = useState(0);
  const limit = PAGE_SIZE[part];
  const query = useQuery({
    queryKey: qk.paperPart(paperId, part, offset),
    queryFn: () => fetcher(offset, limit),
    placeholderData: keepPreviousData,
  });
  if (query.isLoading)
    return (
      <div className="space-y-2">
        {[0, 1, 2].map((i) => (
          <Skeleton key={i} className="h-20" />
        ))}
      </div>
    );
  if (query.error) return <ErrorState error={query.error} onRetry={() => void query.refetch()} />;
  if (!query.data || query.data.total === 0) return <>{empty}</>;
  return (
    <div>
      <div className={query.isPlaceholderData ? "opacity-60" : ""}>
        <div className="space-y-2">{query.data.items.map(render)}</div>
      </div>
      <Pagination total={query.data.total} limit={limit} offset={offset} onChange={setOffset} disabled={query.isFetching} />
    </div>
  );
}

export function PaperContentTabs({ paper }: { paper: PaperRead }) {
  const [tab, setTab] = useState<TabKey>("sections");
  const jobs = usePaperJobs(paper.id);
  const notProcessed = paper.status !== "processed";
  const notYet = (
    <EmptyState icon={<ScanLine className="h-5 w-5" />} title="Not extracted yet" description="Run extraction to populate this view." />
  );

  return (
    <div>
      <Tabs<TabKey>
        value={tab}
        onChange={setTab}
        tabs={[
          { key: "sections", label: "Sections" },
          { key: "chunks", label: "Chunks" },
          { key: "pages", label: "Pages", count: paper.page_count ?? undefined },
          { key: "references", label: "References" },
          { key: "jobs", label: "Jobs", count: jobs.data?.total },
        ]}
      />
      <div className="pt-4">
        {tab === "sections" &&
          (notProcessed ? notYet : (
            <PagedList
              key="sections"
              paperId={paper.id}
              part="sections"
              fetcher={(offset, limit) => papersApi.sections(paper.id, { offset, limit })}
              empty={
                <EmptyState
                  icon={<ListTree className="h-5 w-5" />}
                  title="No sections"
                  description={paper.structure_source === "page_fallback" ? "This paper was processed with the page fallback (GROBID was not used), so it has page-based chunks but no sections." : "No sections were detected."}
                />
              }
              render={(s) => (
                <Card key={s.id} className="p-3">
                  <details>
                    <summary className="flex cursor-pointer list-none items-center justify-between gap-3">
                      <span className="min-w-0 truncate text-sm font-medium" style={{ paddingLeft: `${Math.max(0, s.level - 1) * 14}px` }}>
                        {s.section_number && <span className="mr-1.5 text-subtle">{s.section_number}</span>}
                        {s.heading || <span className="text-muted italic">Untitled</span>}
                      </span>
                      <span className="flex shrink-0 items-center gap-2">
                        <Badge>{s.section_type}</Badge>
                        <span className="text-[11px] text-subtle">{pageRange(s.page_start, s.page_end)}</span>
                      </span>
                    </summary>
                    <p className="mt-2 text-sm leading-relaxed whitespace-pre-wrap text-muted">{s.text || "—"}</p>
                  </details>
                </Card>
              )}
            />
          ))}

        {tab === "chunks" &&
          (notProcessed ? notYet : (
            <PagedList
              key="chunks"
              paperId={paper.id}
              part="chunks"
              fetcher={(offset, limit) => papersApi.chunks(paper.id, { offset, limit })}
              empty={<EmptyState icon={<Layers className="h-5 w-5" />} title="No chunks" />}
              render={(c) => (
                <Card key={c.chunk_index} className="p-3">
                  <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-subtle">
                    <span className="truncate">
                      <span className="font-mono">#{c.chunk_index}</span>
                      {c.section_heading && <> · {c.section_number ? `${c.section_number} ` : ""}{c.section_heading}</>}
                    </span>
                    <span className="flex items-center gap-2">
                      {c.content_type === "table" && <Badge tone="info">table</Badge>}
                      <span>{pageRange(c.page_start, c.page_end)}</span>
                      <span title={c.token_count_method}>{c.token_count} tok</span>
                    </span>
                  </div>
                  <p className="line-clamp-6 text-sm leading-relaxed whitespace-pre-wrap">{c.text}</p>
                </Card>
              )}
            />
          ))}

        {tab === "pages" &&
          (notProcessed ? notYet : (
            <PagedList
              key="pages"
              paperId={paper.id}
              part="pages"
              fetcher={(offset, limit) => papersApi.pages(paper.id, { offset, limit })}
              empty={<EmptyState icon={<FileText className="h-5 w-5" />} title="No pages" />}
              render={(p) => (
                <Card key={p.page_number} className="p-3">
                  <details>
                    <summary className="flex cursor-pointer list-none items-center justify-between gap-2 text-sm">
                      <span className="font-medium">Page {p.page_number}</span>
                      <span className="flex items-center gap-2 text-[11px] text-subtle">
                        {p.needs_ocr && <Badge tone="warn">needs OCR</Badge>}
                        {p.extraction_status !== "text" && <Badge>{p.extraction_status.replace("_", " ")}</Badge>}
                        {p.word_count} words
                      </span>
                    </summary>
                    <pre className="mt-2 max-h-96 overflow-auto font-sans text-sm leading-relaxed whitespace-pre-wrap text-muted">{p.text || "(no text)"}</pre>
                  </details>
                </Card>
              )}
            />
          ))}

        {tab === "references" &&
          (notProcessed ? notYet : (
            <PagedList
              key="references"
              paperId={paper.id}
              part="references"
              fetcher={(offset, limit) => papersApi.references(paper.id, { offset, limit })}
              empty={<EmptyState icon={<BookMarked className="h-5 w-5" />} title="No references" description="References are parsed by GROBID; none were found for this paper." />}
              render={(r) => (
                <div key={r.ref_index} className="flex gap-3 rounded-lg border border-line bg-surface px-3 py-2.5 text-sm">
                  <span className="w-6 shrink-0 text-right font-mono text-xs text-subtle">{r.ref_index + 1}</span>
                  <div className="min-w-0">
                    {r.title ? (
                      <>
                        <div className="font-medium">{r.title}</div>
                        <div className="text-xs text-muted">
                          {[r.authors?.slice(0, 4).join(", "), r.venue, r.publication_year].filter(Boolean).join(" · ")}
                        </div>
                      </>
                    ) : (
                      <div className="text-muted">{r.raw_text ?? "—"}</div>
                    )}
                    {r.doi && (
                      <a className="text-xs text-accent hover:underline" href={`https://doi.org/${encodeURIComponent(r.doi).replace(/%2F/g, "/")}`} target="_blank" rel="noreferrer noopener">
                        doi:{r.doi}
                      </a>
                    )}
                  </div>
                </div>
              )}
            />
          ))}

        {tab === "jobs" &&
          (jobs.isLoading ? (
            <Skeleton className="h-20" />
          ) : jobs.error ? (
            <ErrorState error={jobs.error} onRetry={() => void jobs.refetch()} />
          ) : !jobs.data || jobs.data.items.length === 0 ? (
            <EmptyState title="No background jobs" description="Jobs appear here when you extract or embed in the background." />
          ) : (
            <Card>
              <ul className="divide-y divide-line">
                {jobs.data.items.map((job) => (
                  <JobRow key={job.id} job={job} />
                ))}
              </ul>
            </Card>
          ))}
      </div>
    </div>
  );
}
