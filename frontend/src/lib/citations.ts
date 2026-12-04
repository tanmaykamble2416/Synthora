/**
 * Splits a RAG answer into plain-text and citation segments.
 *
 * The backend (services/rag_citations.py) already rewrites every valid marker to the canonical
 * form "[S<n>]" and removes unknown/malformed ones, so we only need to recognise "[S<n>]" and
 * check it against the labels actually returned in `sources`. Anything else stays plain text.
 * The answer is model-generated and untrusted: it is only ever rendered as text nodes.
 *
 * TS concept: a *discriminated union*. Every segment has a `kind` field whose literal value tells
 * TS which other fields exist; inside `if (seg.kind === "cite")` the compiler knows `seg.label`.
 */

export type AnswerSegment = { kind: "text"; text: string } | { kind: "cite"; label: string };

const MARKER = /\[(S\d+)\]/g;

export function segmentAnswer(answer: string, knownLabels: ReadonlySet<string>): AnswerSegment[] {
  const segments: AnswerSegment[] = [];
  let cursor = 0;
  for (const match of answer.matchAll(MARKER)) {
    const label = match[1];
    const start = match.index;
    if (label === undefined || !knownLabels.has(label)) continue; // unknown: leave as text
    if (start > cursor) segments.push({ kind: "text", text: answer.slice(cursor, start) });
    segments.push({ kind: "cite", label });
    cursor = start + match[0].length;
  }
  if (cursor < answer.length) segments.push({ kind: "text", text: answer.slice(cursor) });
  return segments;
}
