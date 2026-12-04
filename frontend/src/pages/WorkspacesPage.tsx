import { useState } from "react";
import { Link, Navigate } from "react-router-dom";
import { FolderOpen, FolderPlus, Pencil, Trash2 } from "lucide-react";
import type { WorkspaceRead } from "@/api/types";
import { ErrorState } from "@/components/ErrorState";
import { useToast } from "@/components/Toaster";
import { Button, Card, EmptyState, Modal, PageHeader, Skeleton } from "@/components/ui";
import { useDeleteWorkspace, useWorkspaces } from "@/features/workspaces/hooks";
import { WorkspaceDialog } from "@/features/workspaces/WorkspaceDialog";
import { formatDate } from "@/lib/format";
import { describeError } from "@/api/errors";

/** "/" — jump to the most recent workspace, or show onboarding. */
export function HomeRedirect() {
  const { data, isLoading, error, refetch } = useWorkspaces();
  if (isLoading) return <Skeleton className="h-40 w-full" />;
  if (error) return <ErrorState error={error} onRetry={() => void refetch()} />;
  const first = data?.items[0];
  if (first) return <Navigate to={`/w/${first.id}`} replace />;
  return <WorkspacesPage />;
}

export function WorkspacesPage() {
  const { data, isLoading, error, refetch } = useWorkspaces();
  const [dialog, setDialog] = useState<{ open: boolean; workspace?: WorkspaceRead }>({ open: false });
  const [toDelete, setToDelete] = useState<WorkspaceRead | null>(null);
  const del = useDeleteWorkspace();
  const { toast } = useToast();

  return (
    <>
      <PageHeader
        title="Workspaces"
        description="Each workspace is a separate, searchable collection of papers."
        actions={
          <Button icon={<FolderPlus className="h-4 w-4" />} onClick={() => setDialog({ open: true })}>
            New workspace
          </Button>
        }
      />
      {isLoading && (
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {[0, 1, 2].map((i) => (
            <Skeleton key={i} className="h-32" />
          ))}
        </div>
      )}
      {error && <ErrorState error={error} onRetry={() => void refetch()} />}
      {data && data.items.length === 0 && (
        <EmptyState
          icon={<FolderOpen className="h-5 w-5" />}
          title="Create your first workspace"
          description="Group the papers of a project or literature review, then upload PDFs to extract, embed, search and ask questions."
          action={
            <Button icon={<FolderPlus className="h-4 w-4" />} onClick={() => setDialog({ open: true })}>
              New workspace
            </Button>
          }
        />
      )}
      {data && data.items.length > 0 && (
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {data.items.map((ws) => (
            <Card key={ws.id} className="group flex flex-col p-4 transition-colors hover:border-subtle">
              <Link to={`/w/${ws.id}`} className="min-w-0 flex-1">
                <h3 className="truncate font-medium">{ws.name}</h3>
                <p className="mt-1 line-clamp-2 text-sm text-muted">{ws.description || "No description"}</p>
              </Link>
              <div className="mt-4 flex items-center justify-between text-xs text-subtle">
                <span>Created {formatDate(ws.created_at)}</span>
                <div className="flex gap-1 opacity-70 group-hover:opacity-100">
                  <Button variant="ghost" size="icon" aria-label="Edit workspace" onClick={() => setDialog({ open: true, workspace: ws })}>
                    <Pencil className="h-3.5 w-3.5" />
                  </Button>
                  <Button variant="ghost" size="icon" aria-label="Delete workspace" onClick={() => setToDelete(ws)}>
                    <Trash2 className="h-3.5 w-3.5" />
                  </Button>
                </div>
              </div>
            </Card>
          ))}
        </div>
      )}
      {data && data.total > data.items.length && (
        <p className="mt-3 text-xs text-subtle">Showing the newest {data.items.length} of {data.total} workspaces.</p>
      )}

      <WorkspaceDialog open={dialog.open} workspace={dialog.workspace} onClose={() => setDialog({ open: false })} />
      <Modal
        open={toDelete !== null}
        onClose={() => setToDelete(null)}
        title="Delete workspace?"
        description={toDelete ? `“${toDelete.name}” and ALL of its papers, extracted content and embeddings will be permanently deleted.` : undefined}
        footer={
          <>
            <Button variant="ghost" onClick={() => setToDelete(null)}>
              Cancel
            </Button>
            <Button
              variant="danger"
              loading={del.isPending}
              onClick={() => {
                if (!toDelete) return;
                del.mutate(toDelete.id, {
                  onSuccess: () => {
                    toast("success", "Workspace deleted");
                    setToDelete(null);
                  },
                  onError: (err) => toast("error", "Could not delete workspace", describeError(err).message),
                });
              }}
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
