import { useEffect, useState } from "react";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";
import type { WorkspaceRead } from "@/api/types";
import { ErrorState } from "@/components/ErrorState";
import { Button, Field, Input, Modal, Textarea } from "@/components/ui";
import { useCreateWorkspace, useUpdateWorkspace } from "./hooks";

// Mirrors schemas/workspace.py: name 1-200, description up to 5000.
const schema = z.object({
  name: z.string().trim().min(1, "A name is required.").max(200, "At most 200 characters."),
  description: z.string().trim().max(5000, "At most 5000 characters."),
});
type Values = z.infer<typeof schema>;

export function WorkspaceDialog({
  open,
  onClose,
  workspace,
  onSaved,
}: {
  open: boolean;
  onClose: () => void;
  /** Present = edit mode. */
  workspace?: WorkspaceRead;
  onSaved?: (ws: WorkspaceRead) => void;
}) {
  const create = useCreateWorkspace();
  const update = useUpdateWorkspace();
  const [error, setError] = useState<unknown>(null);
  const form = useForm<Values>({ resolver: zodResolver(schema), defaultValues: { name: "", description: "" } });

  useEffect(() => {
    if (open) {
      setError(null);
      form.reset({ name: workspace?.name ?? "", description: workspace?.description ?? "" });
    }
  }, [open, workspace, form]);

  const onSubmit = form.handleSubmit(async (values) => {
    setError(null);
    const payload = { name: values.name, description: values.description ? values.description : null };
    try {
      const saved = workspace ? await update.mutateAsync({ id: workspace.id, data: payload }) : await create.mutateAsync(payload);
      onSaved?.(saved);
      onClose();
    } catch (err) {
      setError(err);
    }
  });

  return (
    <Modal
      open={open}
      onClose={onClose}
      title={workspace ? "Edit workspace" : "New workspace"}
      description={workspace ? undefined : "A workspace groups the papers of one project or literature review."}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button onClick={onSubmit} loading={form.formState.isSubmitting}>
            {workspace ? "Save changes" : "Create workspace"}
          </Button>
        </>
      }
    >
      <form onSubmit={onSubmit} className="space-y-4" noValidate>
        <Field label="Name" htmlFor="ws-name" error={form.formState.errors.name?.message}>
          <Input id="ws-name" autoFocus placeholder="e.g. Retrieval-augmented generation survey" {...form.register("name")} />
        </Field>
        <Field label="Description (optional)" htmlFor="ws-desc" error={form.formState.errors.description?.message}>
          <Textarea id="ws-desc" rows={3} {...form.register("description")} />
        </Field>
        {error !== null && <ErrorState error={error} />}
        <button type="submit" hidden />
      </form>
    </Modal>
  );
}
