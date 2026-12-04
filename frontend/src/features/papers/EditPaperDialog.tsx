/**
 * Metadata editor. Sends ONLY changed fields (PaperUpdate is a partial update; an empty field is
 * sent as null, which clears it). Validation mirrors backend/app/schemas/paper.py.
 */

import { useEffect, useState } from "react";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";
import type { PaperRead, PaperUpdate } from "@/api/types";
import { ErrorState } from "@/components/ErrorState";
import { useToast } from "@/components/Toaster";
import { Button, Field, Input, Modal, Textarea } from "@/components/ui";
import { useUpdatePaper } from "./hooks";

const schema = z.object({
  title: z.string().trim().max(1000),
  abstract: z.string().trim().max(20_000),
  authors: z.string(),
  publication_year: z
    .string()
    .trim()
    .refine((v) => v === "" || (/^\d{4}$/.test(v) && +v >= 1800 && +v <= 2100), "A year between 1800 and 2100."),
  doi: z
    .string()
    .trim()
    .refine((v) => v === "" || /^(https?:\/\/(dx\.)?doi\.org\/|doi:)?10\.\d{4,9}\/\S+$/i.test(v), "Looks like 10.1234/abc"),
  venue: z.string().trim().max(1000),
});
type Values = z.infer<typeof schema>;

/** One author per line: "Name" or "Name; Affiliation". */
function parseAuthors(text: string): NonNullable<PaperUpdate["authors"]> {
  return text
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => {
      const [name = "", ...rest] = line.split(";");
      const affiliation = rest.join(";").trim();
      return { name: name.trim(), affiliation: affiliation || null };
    })
    .filter((a) => a.name.length > 0);
}

function authorsToText(paper: PaperRead): string {
  return (paper.authors ?? []).map((a) => (a.affiliation ? `${a.name}; ${a.affiliation}` : a.name)).join("\n");
}

function toValues(paper: PaperRead): Values {
  return {
    title: paper.title ?? "",
    abstract: paper.abstract ?? "",
    authors: authorsToText(paper),
    publication_year: paper.publication_year?.toString() ?? "",
    doi: paper.doi ?? "",
    venue: paper.venue ?? "",
  };
}

export function EditPaperDialog({ paper, open, onClose }: { paper: PaperRead; open: boolean; onClose: () => void }) {
  const update = useUpdatePaper(paper.id);
  const { toast } = useToast();
  const [error, setError] = useState<unknown>(null);
  const form = useForm<Values>({ resolver: zodResolver(schema), defaultValues: toValues(paper) });

  useEffect(() => {
    if (open) {
      setError(null);
      form.reset(toValues(paper));
    }
  }, [open, paper, form]);

  const onSubmit = form.handleSubmit(async (values) => {
    const original = toValues(paper);
    const dirty = (key: keyof Values) => values[key] !== original[key];
    const orNull = (v: string) => (v === "" ? null : v);
    const data: PaperUpdate = {};
    if (dirty("title")) data.title = orNull(values.title);
    if (dirty("abstract")) data.abstract = orNull(values.abstract);
    if (dirty("venue")) data.venue = orNull(values.venue);
    if (dirty("doi")) data.doi = orNull(values.doi);
    if (dirty("publication_year")) data.publication_year = values.publication_year ? Number(values.publication_year) : null;
    if (dirty("authors")) {
      const authors = parseAuthors(values.authors);
      data.authors = authors.length ? authors : null;
    }
    if (Object.keys(data).length === 0) {
      onClose();
      return;
    }
    setError(null);
    try {
      await update.mutateAsync(data);
      toast("success", "Metadata saved");
      onClose();
    } catch (err) {
      setError(err);
    }
  });

  const e = form.formState.errors;
  return (
    <Modal
      open={open}
      onClose={onClose}
      wide
      title="Edit metadata"
      description="Values you edit are never overwritten by later extractions. Clear a field to let extraction fill it again."
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button onClick={onSubmit} loading={form.formState.isSubmitting}>
            Save
          </Button>
        </>
      }
    >
      <form onSubmit={onSubmit} className="grid gap-4 sm:grid-cols-2" noValidate>
        <div className="sm:col-span-2">
          <Field label="Title" error={e.title?.message}>
            <Input {...form.register("title")} />
          </Field>
        </div>
        <div className="sm:col-span-2">
          <Field label="Authors" hint="One per line. Optional affiliation after a semicolon: Ada Lovelace; University of London" error={e.authors?.message}>
            <Textarea rows={4} className="font-mono text-xs" {...form.register("authors")} />
          </Field>
        </div>
        <Field label="Publication year" error={e.publication_year?.message}>
          <Input inputMode="numeric" {...form.register("publication_year")} />
        </Field>
        <Field label="DOI" error={e.doi?.message}>
          <Input placeholder="10.1234/abc" {...form.register("doi")} />
        </Field>
        <div className="sm:col-span-2">
          <Field label="Venue" error={e.venue?.message}>
            <Input {...form.register("venue")} />
          </Field>
        </div>
        <div className="sm:col-span-2">
          <Field label="Abstract" error={e.abstract?.message}>
            <Textarea rows={6} {...form.register("abstract")} />
          </Field>
        </div>
        {error !== null && (
          <div className="sm:col-span-2">
            <ErrorState error={error} />
          </div>
        )}
        <button type="submit" hidden />
      </form>
    </Modal>
  );
}
