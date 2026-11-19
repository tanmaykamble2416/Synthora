"""RAG context builder (Day 9, Phase C): pure unit tests, no database and no model.

The renderer and the token counter are injected, so most tests use simple stand-ins (one token
per whitespace word); the tokenizer path is tested with a tiny real `tokenizers` model written to
tmp_path, and an opt-in test uses the real BGE tokenizer (RUN_EMBEDDING_MODEL_TESTS=1).
"""

import ast
import asyncio
import hashlib
import logging
import os
import threading
import uuid
from pathlib import Path

import pytest

from app.core.config import PROJECT_ROOT
from app.repositories.retrieval_repository import ChunkMatch
from app.services import rag_context
from app.services.embedding_provider import BGE_SMALL_EN_V1_5
from app.services.rag_context import (
    ESTIMATE_COUNTER,
    ESTIMATE_METHOD,
    RagContext,
    TokenizerContextCounter,
    build_context,
    build_context_async,
    load_context_token_counter,
    load_context_token_counter_async,
)
from app.services.retrieval_service import SearchHit


class WordCounter:
    """One token per whitespace-separated word (a deterministic stand-in)."""

    method = "test:words"
    estimated = False

    def __init__(self) -> None:
        self.threads: set[int] = set()

    def count(self, text: str) -> int:
        self.threads.add(threading.get_ident())
        return len(text.split())


def render(label: str, chunk: ChunkMatch) -> str:
    return f"{label} {chunk.text}"  # the label costs one "token"


def _hit(text: str, *, chunk_id: uuid.UUID | None = None, content_type: str = "text", score: float = 0.5,
         vector_rank: int | None = 1, keyword_rank: int | None = None, title: str | None = "A paper",
         section: str | None = "Methods") -> SearchHit:
    chunk = ChunkMatch(
        chunk_id=chunk_id or uuid.uuid4(), paper_id=uuid.uuid4(), workspace_id=uuid.uuid4(), chunk_index=3,
        text=text, page_start=4, page_end=5, content_type=content_type, paper_title=title,
        paper_filename="paper.pdf", section_heading=section, section_number="2.1", score=score,
    )
    return SearchHit(chunk, score, vector_rank, keyword_rank, score if vector_rank else None, None)


def _words(n: int, word: str = "w") -> str:
    return " ".join(f"{word}{i}" for i in range(n))


def _build(hits, budget: int = 100, counter=None) -> RagContext:
    return build_context(hits, token_budget=budget, counter=counter or WordCounter(), render=render)


@pytest.fixture(autouse=True)
def _fresh_counter_cache():
    load_context_token_counter.cache_clear()
    yield
    load_context_token_counter.cache_clear()


# --- labels, order, metadata ----------------------------------------------------------------------------


def test_sources_are_labelled_in_retrieval_order_and_keep_every_field() -> None:
    hits = [_hit(_words(3, "a"), score=0.9), _hit(_words(3, "b"), content_type="table", keyword_rank=2),
            _hit(_words(3, "c"), vector_rank=None, keyword_rank=1)]
    context = _build(hits)
    assert [s.label for s in context.sources] == ["S1", "S2", "S3"]
    assert [s.retrieval_rank for s in context.sources] == [1, 2, 3]
    assert [s.hit for s in context.sources] == hits  # untouched: metadata, score and ranks preserved
    assert [s.rendered for s in context.sources] == [render(f"S{i}", h.chunk) for i, h in enumerate(hits, 1)]
    assert [s.token_count for s in context.sources] == [4, 4, 4]
    assert (context.tokens_used, context.token_budget, context.excluded) == (12, 100, ())
    assert (context.token_method, context.tokens_estimated) == ("test:words", False)
    assert context.source("S2").hit.chunk.content_type == "table"
    assert context.source("S4") is None and context.source("s1") is None


def test_labels_have_no_gaps_after_exclusions() -> None:
    hits = [_hit(_words(3, "a")), _hit("   "), _hit(_words(200, "big")), _hit(_words(3, "b"))]
    context = _build(hits, budget=50)
    assert [(s.label, s.retrieval_rank) for s in context.sources] == [("S1", 1), ("S2", 4)]
    assert [(e.retrieval_rank, e.reason) for e in context.excluded] == [(2, "empty_text"), (3, "exceeds_budget")]


def test_empty_hits_give_an_empty_context() -> None:
    context = _build([])
    assert (context.sources, context.excluded, context.tokens_used) == ((), (), 0)


# --- deduplication ------------------------------------------------------------------------------------------


def test_a_repeated_chunk_is_kept_once() -> None:
    same = uuid.uuid4()
    context = _build([_hit(_words(3), chunk_id=same), _hit(_words(4), chunk_id=same)])
    assert [s.hit.chunk.chunk_id for s in context.sources] == [same]
    (dup,) = context.excluded
    assert (dup.chunk_id, dup.retrieval_rank, dup.reason, dup.duplicate_of) == (same, 2, "duplicate_chunk", "S1")


def test_identical_text_is_kept_once_at_its_best_rank() -> None:
    first = _hit("Dense Retrieval   improves\nrecall.")
    copy = _hit("  dense retrieval improves RECALL.  ")  # same after whitespace collapse and case folding
    different = _hit("Dense retrieval improves recall!")  # punctuation differs: not identical
    context = _build([first, copy, different])
    assert [s.hit for s in context.sources] == [first, different]
    (dup,) = context.excluded
    assert (dup.chunk_id, dup.reason, dup.duplicate_of) == (copy.chunk.chunk_id, "duplicate_text", "S1")


def test_a_copy_of_an_excluded_passage_is_still_a_duplicate() -> None:
    big = _words(80)
    context = _build([_hit(big), _hit(big.upper())], budget=50)
    assert context.sources == ()
    assert [(e.reason, e.duplicate_of) for e in context.excluded] == [
        ("exceeds_budget", None), ("duplicate_text", None)
    ]


# --- the budget --------------------------------------------------------------------------------------------


def test_the_budget_is_never_exceeded_and_an_exact_fit_is_kept() -> None:
    context = _build([_hit(_words(9, "a")), _hit(_words(9, "b"))], budget=20)  # 10 + 10 = 20
    assert len(context.sources) == 2 and context.tokens_used == 20
    over = _build([_hit(_words(9, "a")), _hit(_words(10, "b"))], budget=20)  # 10 + 11 = 21
    assert len(over.sources) == 1 and over.tokens_used == 10
    assert [(e.reason, e.token_count) for e in over.excluded] == [("budget_exhausted", 11)]


def test_a_passage_that_does_not_fit_is_skipped_and_smaller_later_ones_still_count() -> None:
    hits = [_hit(_words(29, "a")), _hit(_words(29, "b")), _hit(_words(9, "c")), _hit(_words(4, "d"))]
    context = _build(hits, budget=50)  # 30 + (30 skipped) + 10 + 5 = 45
    assert [(s.label, s.retrieval_rank) for s in context.sources] == [("S1", 1), ("S2", 3), ("S3", 4)]
    assert [(e.retrieval_rank, e.reason, e.token_count) for e in context.excluded] == [(2, "budget_exhausted", 30)]
    assert context.tokens_used == 45


def test_passages_larger_than_the_whole_budget_are_reported_not_cut() -> None:
    context = _build([_hit(_words(500)), _hit(_words(600))], budget=100)
    assert context.sources == ()
    assert [(e.reason, e.token_count) for e in context.excluded] == [("exceeds_budget", 501), ("exceeds_budget", 601)]


def test_text_is_never_truncated() -> None:
    texts = [_words(30, "x"), _words(45, "y"), _words(10, "z")]
    context = _build([_hit(t) for t in texts], budget=60)
    for source in context.sources:
        assert source.hit.chunk.text in texts and source.rendered.endswith(source.hit.chunk.text)


def test_the_rendered_block_including_its_metadata_is_what_is_counted() -> None:
    def verbose(label: str, chunk: ChunkMatch) -> str:
        return f"<source {label}> {chunk.paper_title} {chunk.section_heading} {chunk.text} </source>"

    context = build_context([_hit("one two")], token_budget=100, counter=WordCounter(), render=verbose)
    assert context.sources[0].token_count == len(verbose("S1", context.sources[0].hit.chunk).split()) == 8


def test_bad_budget_is_rejected_and_results_are_deterministic() -> None:
    with pytest.raises(ValueError, match="token_budget"):
        _build([_hit("x")], budget=0)
    hits = [_hit(_words(n, f"t{i}")) for i, n in enumerate((5, 40, 3, 3))]
    assert _build(hits, budget=30) == _build(hits, budget=30)


# --- token counters ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(("text", "tokens"), [("", 0), ("abc", 1), ("abcd", 2), ("abcdef", 2), ("日本語", 3),
                                              ("😀", 2), ("é", 1)])
def test_the_fallback_estimate_is_utf8_bytes_over_three_rounded_up(text: str, tokens: int) -> None:
    assert ESTIMATE_COUNTER.count(text) == tokens
    assert (ESTIMATE_COUNTER.method, ESTIMATE_COUNTER.estimated) == (ESTIMATE_METHOD, True)


def _tiny_tokenizer(path: Path, *, truncate_at: int | None = None) -> str:
    tokenizers = pytest.importorskip("tokenizers")
    vocab = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "alpha": 3, "beta": 4, "gamma": 5}
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    # Like BGE: encoding adds [CLS] ... [SEP] unless special tokens are switched off.
    tokenizer.post_processor = tokenizers.processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    if truncate_at:
        tokenizer.enable_truncation(max_length=truncate_at)  # must not cap the counts
    tokenizer.save(str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_local_tokenizer_counts_full_lengths(tmp_path: Path) -> None:
    path = tmp_path / "tokenizer.json"
    digest = _tiny_tokenizer(path, truncate_at=2)
    counter = load_context_token_counter(path, expected_sha256=digest, name="tiny/test")
    assert isinstance(counter, TokenizerContextCounter)
    assert (counter.method, counter.estimated) == ("tokenizer:tiny/test", False)
    assert counter.count("alpha beta gamma alpha beta") == 5  # full length; no [CLS]/[SEP]
    assert load_context_token_counter(path, expected_sha256=digest, name="tiny/test") is counter  # cached


@pytest.mark.parametrize("problem", ["missing", "sha_mismatch", "unreadable"])
def test_an_unusable_tokenizer_falls_back_to_the_labelled_estimate(tmp_path: Path, caplog, problem: str) -> None:
    caplog.set_level(logging.WARNING)
    path = tmp_path / "secret-folder" / "tokenizer.json"
    path.parent.mkdir()
    digest = None
    if problem == "sha_mismatch":
        _tiny_tokenizer(path)
        digest = "0" * 64
    elif problem == "unreadable":
        path.write_text("{ this is not a tokenizer")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    counter = load_context_token_counter(path, expected_sha256=digest, name="x")
    assert counter is ESTIMATE_COUNTER and counter.estimated is True
    warnings = [r.getMessage() for r in caplog.records if r.name == "app.services.rag_context"]
    assert len(warnings) == 1 and ESTIMATE_METHOD in warnings[0]
    assert "secret-folder" not in caplog.text  # reasons only, never paths


async def test_async_helpers_run_off_the_event_loop(tmp_path: Path) -> None:
    loop_thread = threading.get_ident()
    counter = WordCounter()
    context = await build_context_async([_hit("a b c")], token_budget=10, counter=counter, render=render)
    assert context.sources and counter.threads and loop_thread not in counter.threads
    path = tmp_path / "tokenizer.json"
    digest = _tiny_tokenizer(path)
    loaded = await load_context_token_counter_async(path, expected_sha256=digest, name="tiny")
    assert isinstance(loaded, TokenizerContextCounter)
    assert await asyncio.to_thread(loaded.count, "alpha beta") == 2


def test_imports_run_one_way_only() -> None:
    tree = ast.parse(Path(rag_context.__file__).read_text(encoding="utf-8"))
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    imported |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    assert not any("rag_prompt" in name for name in imported)


@pytest.mark.skipif(os.getenv("RUN_EMBEDDING_MODEL_TESTS") != "1", reason="set RUN_EMBEDDING_MODEL_TESTS=1 to use "
                    "the real model")
def test_the_real_bge_tokenizer_is_used_when_installed() -> None:
    folder = Path(os.getenv("EMBEDDING_MODEL_DIR", "backend/models/bge-small-en-v1.5")).expanduser()
    folder = (folder if folder.is_absolute() else PROJECT_ROOT / folder).resolve()
    counter = load_context_token_counter(folder / BGE_SMALL_EN_V1_5.tokenizer_file,
                                         expected_sha256=BGE_SMALL_EN_V1_5.tokenizer_sha256,
                                         name=BGE_SMALL_EN_V1_5.name)
    assert counter.method == "tokenizer:BAAI/bge-small-en-v1.5" and counter.estimated is False
    assert 0 < counter.count("Retrieval augmented generation grounds answers in evidence.") < 20
