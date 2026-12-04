import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { ArrowLeft, ExternalLink, MessageSquareQuote, Pencil, Search, Trash2 } from "lucide-react";
import { describeError } from "@/api/errors";
import { ErrorState } from "@/components/ErrorState";
import { useToast } from "@/components/Toaster";
import { Button, Card, Modal, Skeleton } from "@/components/ui";
import { EditPaperDialog } from "@/features/papers/EditPaperDialog";
import { useDeletePaper, usePaper } from "@/features/papers/hooks";
import { PaperContentTabs } from "@/features/papers/PaperContentTabs";
import { ProcessingPanel } from "@/features/papers/ProcessingPanel";
import { useWorkspaceId } from "@/features/workspaces/hooks";
import { formatBytes, formatDate, paperDisplayTitle } from "@/lib/format";

export function PaperDetailPage() {
  const workspaceId = useWorkspaceId();
  const { paperId = "" } = useParams();
  const paper = usePaper(paperId, { poll: true });
  const [editOpen, setEditOpen] = useState(false);
  const [deleteOpen, setDeleteOpen] = useState(false);
  const del = useDeletePaper();
  const navigate = useNavigate();
  const { toast } = useToast();

  const back = (
    <Link to={`/w/${workspaceId}`} className="mb-4 inline-flex items-center gap-1.5 text-xs text-muted hover:text-fg">
      <ArrowLeft className="h-3.5 w-3.5" /> Library
    </Link>
  );

  if (paper.isLoading)
    return (
      <>
        {back}
        <Skeleton className="mb-3 h-8 w-2/3" />
        <Skeleton className="h-48" />
      </>
    );
  if (paper.error || !paper.data)
    return (
      <>
        {back}
        <ErrorState error={paper.error} onRetry={() => void paper.refetch()} />
      </>
    );

  const p = paper.data;
  return (
    <>
      {back}
      <div className="grid gap-6 lg:grid-cols-[1fr_340px]">
        <div className="min-w-0 space-y-6">
          <header>
            <h1 className="text-xl leading-snug font-semibold tracking-tight">{paperDisplayTitle(p)}</h1>
            {p.authors && p.authors.length > 0 && (
              <p className="mt-2 text-sm text-muted">
                {p.authors.map((a, i) => (
                  <span key={`${a.name}-${i}`} title={a.affiliation ?? undefined}>
                    {a.name}
                    {i < p.authors!.length - 1 ? ", " : ""}
                  </span>
                ))}
              </p>
            )}
            <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-subtle">
              {p.venue && <span>{p.venue}</span>}
              {p.publication_year && <span>{p.publication_year}</span>}
              {p.doi && (
                <a href={`https://doi.org/${p.doi}`} target="_blank" rel="noreferrer noopener" className="inline-flex items-center gap-1 text-accent hover:underline">
                  doi:{p.doi} <ExternalLink className="h-3 w-3" />
                </a>
              )}
              <span>{p.original_filename}</span>
              <span>{formatBytes(p.file_size_bytes)}</span>
              {p.page_count !== null && <span>{p.page_count} pages</span>}
              <span>added {formatDate(p.created_at)}</span>
            </div>
            <div className="mt-4 flex flex-wrap gap-2">
              <Button variant="outline" size="sm" icon={<Pencil className="h-3.5 w-3.5" />} onClick={() => setEditOpen(true)}>
                Edit metadata
              </Button>
              <Button variant="outline" size="sm" icon={<Search className="h-3.5 w-3.5" />} onClick={() => navigate(`/w/${workspaceId}/search?paper=${p.id}`)} disabled={p.status !== "processed"}>
                Search this paper
              </Button>
              <Button variant="outline" size="sm" icon={<MessageSquareQuote className="h-3.5 w-3.5" />} onClick={() => navigate(`/w/${workspaceId}/ask?paper=${p.id}`)} disabled={p.status !== "processed"}>
                Ask this paper
              </Button>
              <Button variant="ghost" size="sm" icon={<Trash2 className="h-3.5 w-3.5" />} onClick={() => setDeleteOpen(true)}>
                Delete
              </Button>
            </div>
          </header>

          {p.abstract && (
            <Card className="p-4">
              <h2 className="mb-2 text-xs font-semibold tracking-wide text-subtle uppercase">Abstract</h2>
              <p className="text-sm leading-relaxed whitespace-pre-wrap">{p.abstract}</p>
            </Card>
          )}

          <PaperContentTabs paper={p} />
        </div>

        <aside className="space-y-4 lg:sticky lg:top-0 lg:self-start">
          <ProcessingPanel paper={p} />
          <Card className="p-4 text-xs">
            <h2 className="mb-2 font-semibold text-fg">File</h2>
            <dl className="grid grid-cols-[90px_1fr] gap-y-1">
              <dt className="text-subtle">SHA-256</dt>
              <dd className="truncate font-mono" title={p.sha256}>
                {p.sha256}
              </dd>
              <dt className="text-subtle">Paper ID</dt>
              <dd className="truncate font-mono" title={p.id}>
                {p.id}
              </dd>
            </dl>
          </Card>
        </aside>
      </div>

      <EditPaperDialog paper={p} open={editOpen} onClose={() => setEditOpen(false)} />
      <Modal
        open={deleteOpen}
        onClose={() => setDeleteOpen(false)}
        title="Delete paper?"
        description={`“${paperDisplayTitle(p)}”, its stored PDF, extracted content and embeddings will be permanently deleted.`}
        footer={
          <>
            <Button variant="ghost" onClick={() => setDeleteOpen(false)}>
              Cancel
            </Button>
            <Button
              variant="danger"
              loading={del.isPending}
              onClick={() =>
                del.mutate(
                  { paperId: p.id, workspaceId },
                  {
                    onSuccess: () => {
                      toast("success", "Paper deleted");
                      navigate(`/w/${workspaceId}`, { replace: true });
                    },
                    onError: (err) => toast("error", "Could not delete paper", describeError(err).message),
                  },
                )
              }
            >
              Delete permanently
            </Button>
          </>
        }
      >
        <p className="text-sm text-muted">This cannot be undone.</p>
      </Modal>
    </>
  );
}
