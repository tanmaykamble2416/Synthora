import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { FileText, MessageSquareQuote, Pencil, Search } from "lucide-react";
import { ErrorState } from "@/components/ErrorState";
import { PaperStatusBadge } from "@/components/StatusBadges";
import { Button, Card, EmptyState, PageHeader, Pagination, Skeleton } from "@/components/ui";
import { PAPERS_PAGE_SIZE, usePapers } from "@/features/papers/hooks";
import { UploadZone } from "@/features/papers/UploadZone";
import { useWorkspace, useWorkspaceId } from "@/features/workspaces/hooks";
import { WorkspaceDialog } from "@/features/workspaces/WorkspaceDialog";
import { formatBytes, formatRelative, paperDisplayTitle } from "@/lib/format";

export function LibraryPage() {
  const workspaceId = useWorkspaceId();
  const workspace = useWorkspace(workspaceId);
  const [offset, setOffset] = useState(0);
  const papers = usePapers(workspaceId, offset);
  const [editOpen, setEditOpen] = useState(false);
  const navigate = useNavigate();

  if (workspace.error) return <ErrorState error={workspace.error} onRetry={() => void workspace.refetch()} />;

  return (
    <>
      <PageHeader
        eyebrow="Library"
        title={workspace.data?.name ?? <Skeleton className="h-6 w-64" />}
        description={workspace.data?.description || "Upload papers, extract their structure, embed them, then search and ask."}
        actions={
          <>
            <Button variant="ghost" size="sm" icon={<Pencil className="h-3.5 w-3.5" />} onClick={() => setEditOpen(true)} disabled={!workspace.data}>
              Edit
            </Button>
            <Button variant="outline" size="sm" icon={<Search className="h-3.5 w-3.5" />} onClick={() => navigate(`/w/${workspaceId}/search`)}>
              Search
            </Button>
            <Button size="sm" icon={<MessageSquareQuote className="h-3.5 w-3.5" />} onClick={() => navigate(`/w/${workspaceId}/ask`)}>
              Ask
            </Button>
          </>
        }
      />

      <UploadZone workspaceId={workspaceId} />

      <section className="mt-6">
        <div className="mb-2 flex items-center justify-between">
          <h2 className="text-sm font-semibold">
            Papers {papers.data && <span className="font-normal text-subtle">· {papers.data.total}</span>}
          </h2>
          {papers.isFetching && !papers.isLoading && <span className="text-xs text-subtle">Refreshing…</span>}
        </div>

        {papers.isLoading && (
          <div className="space-y-2">
            {[0, 1, 2, 3].map((i) => (
              <Skeleton key={i} className="h-14" />
            ))}
          </div>
        )}
        {papers.error && <ErrorState error={papers.error} onRetry={() => void papers.refetch()} />}
        {papers.data && papers.data.total === 0 && (
          <EmptyState
            icon={<FileText className="h-5 w-5" />}
            title="No papers yet"
            description="Upload a PDF above. After extraction and embedding it becomes searchable and answerable."
          />
        )}
        {papers.data && papers.data.items.length > 0 && (
          <Card className="overflow-hidden">
            <div className="hidden grid-cols-[1fr_110px_70px_80px_110px] gap-4 border-b border-line bg-surface-2 px-4 py-2 text-[11px] font-medium tracking-wide text-subtle uppercase md:grid">
              <span>Paper</span>
              <span>Status</span>
              <span className="text-right">Year</span>
              <span className="text-right">Pages</span>
              <span className="text-right">Added</span>
            </div>
            <ul className="divide-y divide-line">
              {papers.data.items.map((paper) => (
                <li key={paper.id}>
                  <Link
                    to={`/w/${workspaceId}/papers/${paper.id}`}
                    className="grid grid-cols-1 gap-1 px-4 py-3 transition-colors hover:bg-surface-2 md:grid-cols-[1fr_110px_70px_80px_110px] md:items-center md:gap-4"
                  >
                    <div className="min-w-0">
                      <div className="truncate font-medium">{paperDisplayTitle(paper)}</div>
                      <div className="truncate text-xs text-subtle">
                        {paper.authors && paper.authors.length > 0
                          ? paper.authors.slice(0, 3).map((a) => a.name).join(", ") + (paper.authors.length > 3 ? " et al." : "")
                          : paper.original_filename}
                        {" · "}
                        {formatBytes(paper.file_size_bytes)}
                      </div>
                    </div>
                    <div>
                      <PaperStatusBadge status={paper.status} />
                    </div>
                    <div className="text-xs text-muted md:text-right">{paper.publication_year ?? "—"}</div>
                    <div className="text-xs text-muted md:text-right">{paper.page_count ?? "—"}</div>
                    <div className="text-xs text-subtle md:text-right">{formatRelative(paper.created_at)}</div>
                  </Link>
                </li>
              ))}
            </ul>
          </Card>
        )}
        {papers.data && (
          <Pagination total={papers.data.total} limit={PAPERS_PAGE_SIZE} offset={offset} onChange={setOffset} disabled={papers.isFetching} />
        )}
      </section>

      {workspace.data && <WorkspaceDialog open={editOpen} onClose={() => setEditOpen(false)} workspace={workspace.data} />}
    </>
  );
}
