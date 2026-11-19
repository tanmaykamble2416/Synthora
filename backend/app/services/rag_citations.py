"""Citation mapping (Day 9, Phase E): the model's [S#] markers -> citations of real retrieved chunks.

Every citation is resolved against the INCLUDED sources of the RagContext and nothing else: its
metadata (paper, chunk, section, pages, content type, scores, ranks) is the ContextSource's own
SearchHit, never anything the model wrote. Excluded hits have no label, so they can never be cited.

Markers, inside square brackets on one line:
  valid      [S1]  [s1]  [S 1]  [S01]  [S1, S3]  [S1; S3]  -> canonical [S1] / [S1][S3]
  unknown    a well-formed label that is not an included source, e.g. [S99]: removed,
             warning "unknown_source"
  malformed  citation-like but not a valid list: ranges ([S1-S3], [S1–S3]), [S0], [S], [S1 and S2]:
             removed, warning "malformed_marker". Ranges are never expanded.
  other      any other bracketed text ([1], [Table 2], [sic]) is ordinary prose: left untouched.
A group keeps its valid labels even if some of its items are unknown or malformed. Removing a
marker only tidies the whitespace it leaves behind.

Citations are listed once per label, in order of first appearance in the cleaned answer, with how
often each was cited. This says WHICH sources the answer cites; it does not verify that every
sentence is supported by them.

Insufficient evidence: the answer STARTS with the approved sentence, ignoring leading whitespace,
case, spacing and simple Markdown or quote characters. Anywhere else it does not count.
"""

import re
from dataclasses import dataclass
from typing import Literal

from app.services.rag_context import ContextSource, RagContext
from app.services.rag_prompt import INSUFFICIENT_EVIDENCE

CitationWarningCode = Literal[
    "unknown_source", "malformed_marker", "uncited_answer", "answer_truncated", "prompt_possibly_truncated"
]

WARNING_MESSAGES: dict[str, str] = {
    "unknown_source": "A citation marker referred to a source that was not provided; it was removed.",
    "malformed_marker": "A malformed citation marker was removed.",
    "uncited_answer": "The answer cites none of the provided sources.",
    "answer_truncated": "The answer was cut off at the output token limit.",
    "prompt_possibly_truncated": "The provider reported far fewer prompt tokens than were sent; it may have "
    "truncated the prompt (check the model's context length).",
}

_MARKER_MAX = 80
_BRACKETED = re.compile(r"\[([^\[\]\n]{1,%d})\]" % _MARKER_MAX)
_ITEM = r"[Ss]\s*\d+"
_CITATION_LIST = re.compile(rf"^\s*{_ITEM}(?:\s*[,;]\s*{_ITEM})*\s*$")
_CITATION_LIKE = re.compile(r"^\s*[Ss]\s*(?:\d|$)")  # "S" then a digit, or "S" alone
_NUMBER = re.compile(r"\d+")
_LEADING_DECORATION = re.compile(r"^[\s*_>`\"'“”‘’]+")
_TRAILING_SPACE = re.compile(r"[ \t]+$")
_FOLLOWS_REMOVAL = " \t.,;:!?)"


@dataclass(frozen=True, slots=True)
class Citation:
    citation_id: str  # the label, e.g. "S1": the same marker remains in the answer text
    source: ContextSource  # from the RagContext only: hit.chunk metadata, scores, ranks
    occurrences: int  # how many markers cite it
    first_position: int  # character offset of its first marker in the cleaned answer


@dataclass(frozen=True, slots=True)
class CitationWarning:
    code: CitationWarningCode
    marker: str | None  # the removed marker as written (at most 82 characters), if any
    label: str | None  # the label it named, if any
    message: str  # fixed text


@dataclass(frozen=True, slots=True)
class CitationResult:
    answer: str  # unknown and malformed markers removed, valid ones canonical
    citations: tuple[Citation, ...]
    warnings: tuple[CitationWarning, ...]
    insufficient_evidence: bool
    uncited_labels: tuple[str, ...]  # included sources the answer never cites


def warning(code: CitationWarningCode, *, marker: str | None = None, label: str | None = None) -> CitationWarning:
    return CitationWarning(code, marker, label, WARNING_MESSAGES[code])


def is_insufficient_evidence(answer: str) -> bool:
    head = " ".join(_LEADING_DECORATION.sub("", answer).split()).casefold()
    target = " ".join(INSUFFICIENT_EVIDENCE.split()).casefold().rstrip(".")
    return head.startswith(target)


def map_citations(answer: str, context: RagContext) -> CitationResult:
    """Resolve, canonicalise and validate the answer's markers against the context's sources.
    The returned answer may be empty if it consisted only of removed markers (the caller decides)."""
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("answer must be a non-empty string")
    known = {source.label: source for source in context.sources}
    warnings: list[CitationWarning] = []
    occurrences: dict[str, int] = {}
    first_position: dict[str, int] = {}
    out = ""
    cursor = 0
    skip_leading_space = False

    for match in _BRACKETED.finditer(answer):
        content, marker = match.group(1), match.group(0)
        if not _CITATION_LIKE.match(content):
            continue  # ordinary bracketed prose: untouched (copied with the surrounding text)
        piece = answer[cursor:match.start()]
        out += piece.lstrip(" \t") if skip_leading_space else piece
        skip_leading_space = skip_leading_space and not piece.strip(" \t")
        cursor = match.end()

        kept: list[str] = []
        for label in _labels(content, marker, warnings):
            if label not in known:
                warnings.append(warning("unknown_source", marker=marker, label=label))
            elif label not in kept:
                kept.append(label)
        if kept:
            for label in kept:
                first_position.setdefault(label, len(out))
                occurrences[label] = occurrences.get(label, 0) + 1
                out += f"[{label}]"
            skip_leading_space = False
            continue
        # Nothing valid in this marker: remove it and the whitespace it would leave behind.
        following = answer[cursor:cursor + 1]
        if following == "" or following == "\n" or following in _FOLLOWS_REMOVAL:
            out = _TRAILING_SPACE.sub("", out)
        if out == "" or out.endswith("\n"):
            skip_leading_space = True

    rest = answer[cursor:]
    out += rest.lstrip(" \t") if skip_leading_space else rest
    shift = len(out) - len(out.lstrip())  # positions are offsets in the stripped answer
    cleaned = out.strip()
    citations = tuple(
        Citation(label, known[label], occurrences[label], first_position[label] - shift)
        for label in sorted(first_position, key=lambda lbl: first_position[lbl])
    )
    insufficient = is_insufficient_evidence(cleaned) if cleaned else False
    if cleaned and not citations and not insufficient:
        warnings.append(warning("uncited_answer"))
    cited = {c.citation_id for c in citations}
    return CitationResult(
        answer=cleaned,
        citations=citations,
        warnings=tuple(warnings),
        insufficient_evidence=insufficient,
        uncited_labels=tuple(s.label for s in context.sources if s.label not in cited),
    )


def _labels(content: str, marker: str, warnings: list[CitationWarning]) -> list[str]:
    """The labels a citation-like marker names; problems become 'malformed_marker' warnings."""
    if not _CITATION_LIST.match(content):
        warnings.append(warning("malformed_marker", marker=marker))
        return []
    labels = []
    for number in _NUMBER.findall(content):
        value = int(number)
        if value == 0:
            warnings.append(warning("malformed_marker", marker=marker))
            continue
        labels.append(f"S{value}")
    return labels
