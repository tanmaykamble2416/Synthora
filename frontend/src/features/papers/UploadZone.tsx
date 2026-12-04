/**
 * Drag-and-drop PDF upload with per-file progress. Files upload one after another (the backend
 * hashes and stores each file; parallel uploads would only compete for the same disk).
 */

import { useRef, useState, type DragEvent } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { CheckCircle2, FileUp, UploadCloud, XCircle } from "lucide-react";
import { papersApi } from "@/api/endpoints";
import { describeError } from "@/api/errors";
import { qk } from "@/api/queryKeys";
import type { PaperRead, Uuid } from "@/api/types";
import { Button, ProgressBar } from "@/components/ui";
import { cn, formatBytes } from "@/lib/format";

/** Server default MAX_UPLOAD_SIZE_MB=25. The server is authoritative; this only warns early. */
const CLIENT_SIZE_HINT_MB = 25;

type UploadItem =
  | { id: string; file: File; state: "pending" }
  | { id: string; file: File; state: "uploading"; progress: number }
  | { id: string; file: File; state: "done"; paper: PaperRead }
  | { id: string; file: File; state: "error"; message: string };

export function UploadZone({ workspaceId, onUploaded }: { workspaceId: Uuid; onUploaded?: (paper: PaperRead) => void }) {
  const [items, setItems] = useState<UploadItem[]>([]);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const qc = useQueryClient();
  const busy = items.some((i) => i.state === "uploading" || i.state === "pending");

  const patch = (id: string, next: UploadItem) => setItems((all) => all.map((i) => (i.id === id ? next : i)));

  async function start(files: File[]) {
    const queued: UploadItem[] = files.map((file) => ({ id: `${file.name}-${file.size}-${Math.random()}`, file, state: "pending" }));
    setItems((all) => [...queued, ...all.filter((i) => i.state !== "done" && i.state !== "error")]);
    for (const item of queued) {
      const { file, id } = item;
      if (!file.name.toLowerCase().endsWith(".pdf")) {
        patch(id, { id, file, state: "error", message: "Not a .pdf file." });
        continue;
      }
      patch(id, { id, file, state: "uploading", progress: 0 });
      try {
        const paper = await papersApi.upload(workspaceId, file, (progress) => patch(id, { id, file, state: "uploading", progress }));
        patch(id, { id, file, state: "done", paper });
        onUploaded?.(paper);
      } catch (err) {
        patch(id, { id, file, state: "error", message: describeError(err).message });
      }
    }
    await qc.invalidateQueries({ queryKey: qk.papers(workspaceId) });
  }

  function onDrop(e: DragEvent) {
    e.preventDefault();
    setDragging(false);
    const files = Array.from(e.dataTransfer.files);
    if (files.length) void start(files);
  }

  return (
    <div className="space-y-2">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={cn(
          "flex flex-col items-center justify-center gap-2 rounded-xl border border-dashed px-6 py-7 text-center transition-colors",
          dragging ? "border-accent bg-accent-soft" : "border-line bg-surface hover:border-subtle",
        )}
      >
        <UploadCloud className={cn("h-6 w-6", dragging ? "text-accent" : "text-subtle")} />
        <div className="text-sm">
          <span className="font-medium">Drop PDFs here</span> <span className="text-muted">or</span>{" "}
          <Button variant="outline" size="sm" icon={<FileUp className="h-3.5 w-3.5" />} onClick={() => inputRef.current?.click()} disabled={busy}>
            Browse files
          </Button>
        </div>
        <p className="text-xs text-subtle">PDF only · up to {CLIENT_SIZE_HINT_MB} MB each (server limit) · duplicates are rejected per workspace</p>
        <input
          ref={inputRef}
          type="file"
          accept="application/pdf,.pdf"
          multiple
          hidden
          onChange={(e) => {
            const files = Array.from(e.target.files ?? []);
            e.target.value = "";
            if (files.length) void start(files);
          }}
        />
      </div>

      {items.length > 0 && (
        <ul className="space-y-1.5">
          {items.map((item) => (
            <li key={item.id} className="flex items-center gap-3 rounded-lg border border-line bg-surface px-3 py-2 text-sm">
              {item.state === "done" ? (
                <CheckCircle2 className="h-4 w-4 shrink-0 text-success" />
              ) : item.state === "error" ? (
                <XCircle className="h-4 w-4 shrink-0 text-danger" />
              ) : (
                <FileUp className="h-4 w-4 shrink-0 text-muted" />
              )}
              <div className="min-w-0 flex-1">
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate">{item.file.name}</span>
                  <span className="shrink-0 text-xs text-subtle">{formatBytes(item.file.size)}</span>
                </div>
                {item.state === "uploading" && (
                  <div className="mt-1.5">
                    <ProgressBar value={item.progress} indeterminate={item.progress >= 1} />
                    {item.progress >= 1 && <div className="mt-1 text-[11px] text-subtle">Verifying and storing…</div>}
                  </div>
                )}
                {item.state === "pending" && <div className="text-xs text-subtle">Waiting…</div>}
                {item.state === "error" && <div className="text-xs text-danger">{item.message}</div>}
                {item.state === "done" && <div className="text-xs text-success">Uploaded — ready to extract</div>}
              </div>
            </li>
          ))}
          {!busy && (
            <li className="text-right">
              <Button variant="ghost" size="sm" onClick={() => setItems([])}>
                Clear
              </Button>
            </li>
          )}
        </ul>
      )}
    </div>
  );
}
