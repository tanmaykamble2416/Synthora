"""Citation mapping (Day 9, Phase E): pure unit tests.

Citations must resolve only to the context's INCLUDED sources and carry only their metadata; the
model's text can add or change nothing but which labels are cited.
"""

import uuid

import pytest

from app.repositories.retrieval_repository import ChunkMatch
from app.services.rag_citations import WARNING_MESSAGES, is_insufficient_evidence, map_citations
from app.services.rag_context import ESTIMATE_COUNTER, RagContext, build_context
from app.services.rag_prompt import INSUFFICIENT_EVIDENCE, render_source
from app.services.retrieval_service import SearchHit


def _hit(text: str, rank: int) -> SearchHit:
    chunk = ChunkMatch(
        chunk_id=uuid.uuid4(), paper_id=uuid.uuid4(), workspace_id=uuid.uuid4(), chunk_index=rank, text=text,
        page_start=rank, page_end=rank + 1, content_type="table" if rank == 2 else "text",
        paper_title=f"Paper {rank}", paper_filename=f"p{rank}.pdf", section_heading="Results", section_number="4",
        score=1 / rank,
    )
    return SearchHit(chunk, 1 / rank, rank, None, 1 / rank, None)


@pytest.fixture
def context() -> RagContext:
    """S1-S3 included; a 4th hit is excluded (too big), so it has no label."""
    hits = [_hit(f"passage number {i}", i) for i in (1, 2, 3)] + [_hit("x" * 30000, 4)]
    built = build_context(hits, token_budget=2000, counter=ESTIMATE_COUNTER, render=render_source)
    assert [s.label for s in built.sources] == ["S1", "S2", "S3"] and len(built.excluded) == 1
    return built


def _codes(result) -> list[str]:
    return [w.code for w in result.warnings]


# --- resolution ---------------------------------------------------------------------------------------


def test_valid_markers_resolve_to_the_contexts_sources_only(context) -> None:
    result = map_citations("Dense retrieval helps [S1]. Tables agree [S2].", context)
    assert result.answer == "Dense retrieval helps [S1]. Tables agree [S2]."
    assert [c.citation_id for c in result.citations] == ["S1", "S2"]
    for citation in result.citations:
        assert citation.source is context.source(citation.citation_id)  # the very same object: no copies
    s2 = result.citations[1].source.hit.chunk
    assert (s2.content_type, s2.page_start, s2.page_end, s2.paper_title) == ("table", 2, 3, "Paper 2")
    assert result.uncited_labels == ("S3",) and result.warnings == () and result.insufficient_evidence is False


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Claim [s1].", "Claim [S1]."),
        ("Claim [S 1].", "Claim [S1]."),
        ("Claim [ S1 ].", "Claim [S1]."),
        ("Claim [S01].", "Claim [S1]."),
        ("Claim [S1, S3].", "Claim [S1][S3]."),
        ("Claim [S1; S3].", "Claim [S1][S3]."),
        ("Claim [S1,S3,S2].", "Claim [S1][S3][S2]."),
        ("Claim [S1, s3; S 2].", "Claim [S1][S3][S2]."),
        ("Claim [S1][S2].", "Claim [S1][S2]."),
    ],
)
def test_accepted_forms_are_canonicalised(context, answer: str, expected: str) -> None:
    result = map_citations(answer, context)
    assert result.answer == expected and result.warnings == ()


def test_repeated_and_grouped_citations_are_deduplicated_in_first_appearance_order(context) -> None:
    result = map_citations("First [S3]. Second [S1][S3]. Third [S1, S1, S2]. Again [S3].", context)
    assert result.answer == "First [S3]. Second [S1][S3]. Third [S1][S2]. Again [S3]."
    assert [(c.citation_id, c.occurrences) for c in result.citations] == [("S3", 3), ("S1", 2), ("S2", 1)]
    for citation in result.citations:
        assert result.answer[citation.first_position:].startswith(f"[{citation.citation_id}]")
    assert result.uncited_labels == ()


# --- unknown and malformed markers ------------------------------------------------------------------------


def test_unknown_labels_are_removed_never_remapped(context) -> None:
    result = map_citations("Supported [S1]. Invented [S99]. Excluded source [S4].", context)
    assert result.answer == "Supported [S1]. Invented. Excluded source."
    assert [c.citation_id for c in result.citations] == ["S1"]
    unknown = [w for w in result.warnings if w.code == "unknown_source"]
    assert [(w.marker, w.label) for w in unknown] == [("[S99]", "S99"), ("[S4]", "S4")]
    assert all(w.message == WARNING_MESSAGES["unknown_source"] for w in unknown)


def test_a_group_keeps_its_valid_labels(context) -> None:
    result = map_citations("Mixed [S1, S99, S0, S2].", context)
    assert result.answer == "Mixed [S1][S2]."
    assert [c.citation_id for c in result.citations] == ["S1", "S2"]
    assert sorted(_codes(result)) == ["malformed_marker", "unknown_source"]


@pytest.mark.parametrize("marker", ["[S1-S3]", "[S1–S3]", "[S1 - S3]", "[S0]", "[S00]", "[S]", "[S1 and S2]",
                                    "[S1.]", "[S1, ]", "[S 1 2]"])
def test_malformed_markers_are_removed_with_a_warning(context, marker: str) -> None:
    result = map_citations(f"Claim {marker} here [S1].", context)
    assert result.answer == "Claim here [S1]."
    assert "malformed_marker" in _codes(result)
    assert [c.citation_id for c in result.citations] == ["S1"]  # never expanded or remapped


@pytest.mark.parametrize("prose", ["[1]", "[12, 13]", "[Table 2]", "[sic]", "[see Section 3]", "[note]",
                                   "[Smith 2020]", "[ ]"])
def test_ordinary_bracketed_prose_is_left_alone(context, prose: str) -> None:
    result = map_citations(f"As noted {prose}, results hold [S1].", context)
    assert result.answer == f"As noted {prose}, results hold [S1]."
    assert result.warnings == ()


def test_removal_tidies_only_the_whitespace_it_leaves(context) -> None:
    cases = {
        "A [S98][S99] B.": "A B.",
        "[S99] Starts here [S1].": "Starts here [S1].",
        "Line one [S99]\n[S0] Line two [S2].": "Line one\nLine two [S2].",
        "End of claim [S99].": "End of claim.",
        "Spaces  kept [S1]  elsewhere.": "Spaces  kept [S1]  elsewhere.",
        "x[S99]y [S1]": "xy [S1]",
    }
    for answer, expected in cases.items():
        assert map_citations(answer, context).answer == expected, answer


# --- the answer as a whole ------------------------------------------------------------------------------------


def test_an_answer_without_valid_citations_is_flagged(context) -> None:
    result = map_citations("A confident claim with no sources.", context)
    assert result.citations == () and _codes(result) == ["uncited_answer"]
    assert result.uncited_labels == ("S1", "S2", "S3")


def test_an_answer_of_only_invalid_markers_becomes_empty(context) -> None:
    result = map_citations("  [S99] [S1-S2]  ", context)
    assert result.answer == "" and result.citations == ()
    assert "uncited_answer" not in _codes(result)  # an empty answer is the caller's error, not a warning


def test_empty_answers_and_no_sources(context) -> None:
    for empty in ("", "   \n "):
        with pytest.raises(ValueError, match="answer"):
            map_citations(empty, context)
    empty_context = build_context([], token_budget=100, counter=ESTIMATE_COUNTER, render=render_source)
    result = map_citations("Claim [S1].", empty_context)
    assert result.answer == "Claim." and result.citations == ()
    assert _codes(result) == ["unknown_source", "uncited_answer"]


def test_unicode_and_multiline_answers(context) -> None:
    answer = "Résumé — 日本語の主張 [S2].\n\n* Point one [S1]\n* Point two [s3]\n"
    result = map_citations(answer, context)
    assert result.answer == "Résumé — 日本語の主張 [S2].\n\n* Point one [S1]\n* Point two [S3]"
    assert [c.citation_id for c in result.citations] == ["S2", "S1", "S3"]
    for citation in result.citations:
        assert result.answer[citation.first_position:].startswith(f"[{citation.citation_id}]")


# --- insufficient evidence ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        INSUFFICIENT_EVIDENCE,
        f"  {INSUFFICIENT_EVIDENCE} The sources only cover X [S1].",
        INSUFFICIENT_EVIDENCE.upper(),
        INSUFFICIENT_EVIDENCE.replace(" ", "\n  "),
        f"**{INSUFFICIENT_EVIDENCE}**",
        f"> {INSUFFICIENT_EVIDENCE}",
        f'"{INSUFFICIENT_EVIDENCE}"',
        INSUFFICIENT_EVIDENCE.rstrip("."),
    ],
)
def test_insufficient_evidence_is_detected_at_the_start(context, answer: str) -> None:
    assert is_insufficient_evidence(answer) is True
    result = map_citations(answer, context)
    assert result.insufficient_evidence is True
    assert "uncited_answer" not in _codes(result)


@pytest.mark.parametrize(
    "answer",
    [
        f"The method works [S1]. {INSUFFICIENT_EVIDENCE}",
        "The provided sources do not contain information about cats.",
        "Sources are insufficient.",
        "Not enough information.",
    ],
)
def test_insufficient_evidence_elsewhere_or_paraphrased_does_not_count(context, answer: str) -> None:
    assert is_insufficient_evidence(answer) is False
    assert map_citations(answer, context).insufficient_evidence is False


def test_citation_metadata_cannot_come_from_the_model(context) -> None:
    # A model that writes its own "metadata" changes nothing: the citation is the context's source.
    result = map_citations("Claim [S1] (Paper 99, page 400, chunk 7).", context)
    (citation,) = result.citations
    chunk = citation.source.hit.chunk
    assert (chunk.paper_title, chunk.page_start, chunk.chunk_index) == ("Paper 1", 1, 1)
    assert citation.source is context.sources[0]
