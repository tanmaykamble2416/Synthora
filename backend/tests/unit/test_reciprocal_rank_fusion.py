"""Reciprocal Rank Fusion and hybrid ranking (Day 8): pure functions, no database."""

import math
import uuid

import pytest

from app.repositories.retrieval_repository import ChunkMatch
from app.services.retrieval_service import RRF_K, _rank, reciprocal_rank_fusion

A, B, C, D = (uuid.UUID(int=i) for i in (1, 2, 3, 4))


def _match(chunk_id: uuid.UUID, score: float) -> ChunkMatch:
    return ChunkMatch(
        chunk_id=chunk_id, paper_id=uuid.UUID(int=99), workspace_id=uuid.UUID(int=98), chunk_index=0, text="t",
        page_start=1, page_end=1, content_type="text", paper_title=None, paper_filename="p.pdf",
        section_heading=None, section_number=None, score=score,
    )


def test_scores_follow_the_formula_with_k_60() -> None:
    fused = reciprocal_rank_fusion({"vector": [A, B, C], "keyword": [B, D]})
    by_id = {f.chunk_id: f for f in fused}
    assert RRF_K == 60
    assert by_id[A].score == pytest.approx(1 / 61)
    assert by_id[B].score == pytest.approx(1 / 62 + 1 / 61)  # found by both
    assert by_id[C].score == pytest.approx(1 / 63)
    assert by_id[D].score == pytest.approx(1 / 62)
    assert dict(by_id[B].ranks) == {"vector": 2, "keyword": 1}
    assert dict(by_id[A].ranks) == {"vector": 1}
    assert [f.chunk_id for f in fused] == [B, A, D, C]


def test_found_by_both_beats_first_place_in_one_list() -> None:
    fused = reciprocal_rank_fusion({"vector": [A, B], "keyword": [C, B]})
    assert fused[0].chunk_id == B  # 2/62 > 1/61


def test_each_chunk_appears_once_at_its_best_rank_per_list() -> None:
    fused = reciprocal_rank_fusion({"vector": [A, B, A], "keyword": [A]})
    assert [f.chunk_id for f in fused] == [A, B]
    assert dict(fused[0].ranks) == {"vector": 1, "keyword": 1}
    assert fused[0].score == pytest.approx(2 / 61)


def test_ties_are_broken_by_best_rank_then_chunk_id() -> None:
    # A and B tie exactly (rank 1 in one list each); C and D tie too (rank 2 each).
    fused = reciprocal_rank_fusion({"vector": [B, D], "keyword": [A, C]})
    assert [f.chunk_id for f in fused] == [A, B, C, D]
    assert fused[0].score == fused[1].score and fused[2].score == fused[3].score


def test_equal_scores_prefer_the_better_individual_rank_over_the_chunk_id() -> None:
    # With k = 1: ranks (3, 3) give 1/4 + 1/4 = 0.5, exactly the score of a single rank 1 (1/2).
    early_id, late_id = uuid.UUID(int=1), uuid.UUID(int=9)
    fused = reciprocal_rank_fusion({"vector": [late_id, B, early_id], "keyword": [C, D, early_id]}, k=1)
    by_id = {f.chunk_id: f for f in fused}
    assert by_id[early_id].score == by_id[late_id].score == 0.5
    assert [f.chunk_id for f in fused].index(late_id) < [f.chunk_id for f in fused].index(early_id)


def test_the_result_does_not_depend_on_input_order() -> None:
    first = reciprocal_rank_fusion({"vector": [A, B, C], "keyword": [C, D]})
    second = reciprocal_rank_fusion({"keyword": [C, D], "vector": [A, B, C]})
    assert first == second  # same order, bit-identical scores


def test_empty_inputs_and_custom_k() -> None:
    assert reciprocal_rank_fusion({}) == []
    assert reciprocal_rank_fusion({"vector": [], "keyword": []}) == []
    assert reciprocal_rank_fusion({"vector": [A]}, k=1)[0].score == pytest.approx(1 / 2)
    with pytest.raises(ValueError, match="k must be at least 1"):
        reciprocal_rank_fusion({"vector": [A]}, k=0)


def test_hybrid_ranking_merges_deduplicates_and_keeps_raw_scores() -> None:
    vector = [_match(A, 0.9), _match(B, 0.8)]
    keyword = [_match(B, 0.4), _match(C, 0.3)]
    hits = _rank("hybrid", vector, keyword)
    assert [h.chunk.chunk_id for h in hits] == [B, A, C]  # B found by both
    b, a, c = hits
    assert (b.vector_rank, b.keyword_rank, b.vector_similarity, b.keyword_score) == (2, 1, 0.8, 0.4)
    assert (a.vector_rank, a.keyword_rank, a.keyword_score) == (1, None, None)
    assert (c.vector_rank, c.keyword_rank, c.vector_similarity) == (None, 2, None)
    assert b.score == pytest.approx(1 / 62 + 1 / 61)
    assert len({h.chunk.chunk_id for h in hits}) == len(hits)


def test_single_mode_ranking_keeps_the_database_order_and_scores() -> None:
    vector = [_match(A, 0.9), _match(B, 0.5)]
    hits = _rank("vector", vector, [])
    assert [(h.chunk.chunk_id, h.score, h.vector_rank, h.keyword_rank) for h in hits] == [
        (A, 0.9, 1, None), (B, 0.5, 2, None)
    ]
    keyword = _rank("keyword", [], [_match(C, 0.2)])
    assert [(h.chunk.chunk_id, h.score, h.vector_rank, h.keyword_rank) for h in keyword] == [(C, 0.2, None, 1)]
    assert all(math.isfinite(h.score) for h in hits + keyword)
