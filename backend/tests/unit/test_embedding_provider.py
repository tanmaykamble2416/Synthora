"""OnnxBgeProvider with a real `tokenizers` tokenizer and a fake ONNX session (Day 7, Phase D).

The fake session lets every model output be controlled, including invalid ones. The real
pinned model is exercised by tests/test_embedding_model_live.py (opt-in, needs the model files).
"""

import dataclasses
import hashlib
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from app.models.paper_chunk_embedding import EMBEDDING_DIMENSION
from app.services.embedding_provider import (
    BGE_SMALL_EN_V1_5,
    EmbeddingInferenceError,
    EmbeddingInputError,
    EmbeddingModelUnavailable,
    EmbeddingOutputError,
    EmbeddingProviderHolder,
    OnnxBgeProvider,
    create_cpu_session,
)

tokenizers = pytest.importorskip("tokenizers")

DIM = 384
VOCAB = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "represent": 4, "query": 5, "alpha": 6, "beta": 7, "x": 8}


def _write_tokenizer(path: Path, *, truncate_to: int | None = None) -> None:
    from tokenizers import models, pre_tokenizers, processors

    tok = tokenizers.Tokenizer(models.WordPiece(vocab=VOCAB, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    if truncate_to is not None:
        tok.enable_truncation(max_length=truncate_to)
    tok.save(str(path))


class _Port:
    def __init__(self, name: str, shape: list) -> None:
        self.name = name
        self.shape = shape


class FakeSession:
    """Mimics onnxruntime.InferenceSession. By default position 0 ([CLS]) of every row is the
    unit vector e0 scaled by 3, and every other position is e1 scaled by 5: CLS pooling gives
    e0, mean pooling would not."""

    def __init__(self, *, inputs=("input_ids", "attention_mask", "token_type_ids"), out_dim=DIM, output=None,
                 error: Exception | None = None, delay: float = 0.0) -> None:
        self._inputs = [_Port(n, ["batch_size", "sequence_length"]) for n in inputs]
        self._outputs = [_Port("last_hidden_state", ["batch_size", "sequence_length", out_dim])]
        self._output = output
        self._error = error
        self._delay = delay
        self.feeds: list[dict] = []
        self.active = 0
        self.max_active = 0
        self._guard = threading.Lock()

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, names, feeds):
        with self._guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(self._delay)
            self.feeds.append(feeds)
            if self._error is not None:
                raise self._error
            batch, length = feeds["input_ids"].shape
            if self._output is not None:
                return [self._output(batch, length)]
            hidden = np.zeros((batch, length, DIM), dtype=np.float32)
            hidden[:, :, 1] = 5.0
            hidden[:, 0, :] = 0.0
            hidden[:, 0, 0] = 3.0
            return [hidden]
        finally:
            with self._guard:
                self.active -= 1


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    (tmp_path / "onnx").mkdir()
    (tmp_path / "onnx" / "model.onnx").write_bytes(b"fake onnx bytes")
    _write_tokenizer(tmp_path / "tokenizer.json")
    return tmp_path


def _spec_for(model_dir: Path, **overrides):
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    values = dict(
        onnx_sha256=sha(model_dir / "onnx" / "model.onnx"),
        tokenizer_sha256=sha(model_dir / "tokenizer.json"),
        max_input_tokens=8,
    )
    values.update(overrides)
    return dataclasses.replace(BGE_SMALL_EN_V1_5, **values)


def _load(model_dir: Path, session: FakeSession | None = None, **kwargs) -> tuple[OnnxBgeProvider, FakeSession]:
    session = session or FakeSession()
    spec = kwargs.pop("spec", None) or _spec_for(model_dir)
    provider = OnnxBgeProvider.load(model_dir, spec=spec, session_factory=lambda path, threads: session, **kwargs)
    return provider, session


# --- the pinned model description ----------------------------------------------------------------


def test_pinned_spec_matches_the_database_column_and_the_approved_model() -> None:
    spec = BGE_SMALL_EN_V1_5
    assert spec.dimension == EMBEDDING_DIMENSION == 384
    assert (spec.name, spec.revision) == ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a")
    assert (spec.max_input_tokens, spec.pooling) == (512, "cls")
    assert spec.config_key == "bge-small-en-v1.5@5c38ec7:text-v1"
    assert len(spec.config_key) <= 100  # paper_chunk_embeddings.embedding_config is VARCHAR(100)
    assert spec.onnx_sha256 == "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35"


# --- loading: every failure is an explicit "model unavailable" -----------------------------------


@pytest.mark.parametrize("missing", ["onnx/model.onnx", "tokenizer.json"])
def test_missing_model_files_make_the_model_unavailable(model_dir: Path, missing: str) -> None:
    spec = _spec_for(model_dir)
    (model_dir / missing).unlink()
    with pytest.raises(EmbeddingModelUnavailable) as exc_info:
        OnnxBgeProvider.load(model_dir, spec=spec, session_factory=lambda p, t: FakeSession())
    assert exc_info.value.code == "model_files_missing"
    assert missing in exc_info.value.message
    assert str(model_dir) not in exc_info.value.message  # no local paths in messages


@pytest.mark.parametrize("tampered", ["onnx/model.onnx", "tokenizer.json"])
def test_checksum_mismatch_refuses_to_load(model_dir: Path, tampered: str) -> None:
    spec = _spec_for(model_dir)
    with (model_dir / tampered).open("ab") as stream:
        stream.write(b" ")
    factory_calls = []
    with pytest.raises(EmbeddingModelUnavailable) as exc_info:
        OnnxBgeProvider.load(model_dir, spec=spec, session_factory=lambda p, t: factory_calls.append(p))
    assert exc_info.value.code == "checksum_mismatch"
    assert factory_calls == []  # never handed to ONNX Runtime


def test_unreadable_tokenizer_makes_the_model_unavailable(model_dir: Path) -> None:
    (model_dir / "tokenizer.json").write_text("not a tokenizer")
    with pytest.raises(EmbeddingModelUnavailable) as exc_info:
        _load(model_dir)
    assert exc_info.value.code == "tokenizer_unavailable"


def test_missing_tokenizers_package_makes_the_model_unavailable(model_dir: Path, monkeypatch) -> None:
    spec = _spec_for(model_dir)
    monkeypatch.setitem(sys.modules, "tokenizers", None)
    with pytest.raises(EmbeddingModelUnavailable) as exc_info:
        _load(model_dir, spec=spec)
    assert exc_info.value.code == "tokenizer_unavailable"


def test_missing_onnxruntime_makes_the_model_unavailable(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(EmbeddingModelUnavailable) as exc_info:
        create_cpu_session(tmp_path / "model.onnx", None)
    assert exc_info.value.code == "runtime_missing"


def test_corrupt_onnx_file_is_reported_by_the_real_runtime(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    path = tmp_path / "model.onnx"
    path.write_bytes(b"this is not an onnx model")
    with pytest.raises(EmbeddingModelUnavailable) as exc_info:
        create_cpu_session(path, 2)
    assert exc_info.value.code == "model_load_failed"


@pytest.mark.parametrize(
    "session",
    [
        FakeSession(inputs=("input_ids",)),
        FakeSession(inputs=("input_ids", "attention_mask", "pixel_values")),
        FakeSession(out_dim=768),
    ],
    ids=["no-attention-mask", "unexpected-input", "768-dimensions"],
)
def test_unexpected_model_signature_is_rejected(model_dir: Path, session: FakeSession) -> None:
    with pytest.raises(EmbeddingModelUnavailable) as exc_info:
        _load(model_dir, session)
    assert exc_info.value.code == "model_signature_invalid"


def test_tokenizer_truncation_saved_in_the_file_is_switched_off(model_dir: Path) -> None:
    _write_tokenizer(model_dir / "tokenizer.json", truncate_to=3)
    provider, _ = _load(model_dir)
    assert provider.count_tokens("alpha beta alpha beta") == 6  # not capped at 3


# --- pooling, normalisation, batching ------------------------------------------------------------


def test_cls_pooling_and_l2_normalisation(model_dir: Path) -> None:
    provider, _ = _load(model_dir)
    (vector,) = provider.embed_passages(["alpha beta"])
    assert len(vector) == DIM
    assert vector[0] == pytest.approx(1.0) and vector[1] == pytest.approx(0.0)  # [CLS] (e0), not the mean
    assert sum(v * v for v in vector) == pytest.approx(1.0)
    assert all(type(v) is float for v in vector)  # plain Python floats, ready for pgvector


def test_batch_is_padded_with_a_correct_attention_mask_and_zero_token_types(model_dir: Path) -> None:
    provider, session = _load(model_dir)
    vectors = provider.embed_passages(["alpha", "alpha beta alpha beta"])
    feeds = session.feeds[0]
    assert feeds["input_ids"].tolist() == [[2, 6, 3, 0, 0, 0], [2, 6, 7, 6, 7, 3]]
    assert feeds["attention_mask"].tolist() == [[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1]]
    assert feeds["token_type_ids"].tolist() == [[0] * 6, [0] * 6]
    assert all(f.dtype == np.int64 for f in feeds.values())
    assert len(vectors) == 2


def test_token_type_ids_are_omitted_when_the_model_does_not_take_them(model_dir: Path) -> None:
    provider, session = _load(model_dir, FakeSession(inputs=("input_ids", "attention_mask")))
    provider.embed_passages(["alpha"])
    assert set(session.feeds[0]) == {"input_ids", "attention_mask"}


def test_padding_positions_do_not_change_the_cls_vector(model_dir: Path) -> None:
    def output(batch, length):
        hidden = np.random.default_rng(0).normal(size=(batch, length, DIM)).astype(np.float32)
        hidden[:, 0, :] = 0.0
        hidden[:, 0, 2] = 1.0
        return hidden

    provider, _ = _load(model_dir, FakeSession(output=output))
    short, _long = provider.embed_passages(["alpha", "alpha beta alpha beta"])
    (alone,) = provider.embed_passages(["alpha"])
    assert short == alone


def test_empty_list_does_not_call_the_model(model_dir: Path) -> None:
    provider, session = _load(model_dir)
    assert provider.embed_passages([]) == []
    assert session.feeds == []


# --- input limits: never truncated -----------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "   ", "\n\t "])
def test_empty_text_is_rejected_not_embedded(model_dir: Path, text: str) -> None:
    provider, session = _load(model_dir)
    assert provider.check_text(text).status == "empty"
    assert provider.check_text(text).token_count == 0
    with pytest.raises(EmbeddingInputError) as exc_info:
        provider.embed_passages(["alpha", text])
    assert (exc_info.value.code, exc_info.value.token_count) == ("empty", 0)
    assert session.feeds == []  # the whole call is rejected before inference


def test_exactly_the_maximum_is_accepted_and_one_more_is_rejected(model_dir: Path) -> None:
    provider, session = _load(model_dir)  # test spec: max_input_tokens = 8 (incl. [CLS], [SEP])
    six_words = "x " * 6
    assert provider.check_text(six_words).token_count == 8
    assert provider.check_text(six_words).status == "ok"
    provider.embed_passages([six_words])

    seven_words = "x " * 7
    assert (provider.check_text(seven_words).status, provider.check_text(seven_words).token_count) == ("too_long", 9)
    with pytest.raises(EmbeddingInputError) as exc_info:
        provider.embed_passages([seven_words])
    assert (exc_info.value.code, exc_info.value.token_count) == ("too_long", 9)
    assert len(session.feeds) == 1  # the over-long text never reached the model


def test_pinned_limit_is_512_tokens_including_special_tokens(model_dir: Path) -> None:
    provider, _ = _load(model_dir, spec=_spec_for(model_dir, max_input_tokens=512))
    assert (provider.check_text("x " * 510).status, provider.check_text("x " * 510).token_count) == ("ok", 512)
    assert provider.check_text("x " * 511).status == "too_long"


def test_query_instruction_is_prepended_and_counted(model_dir: Path) -> None:
    provider, session = _load(model_dir, query_instruction="represent query ")
    provider.embed_query("alpha")
    assert session.feeds[0]["input_ids"].tolist() == [[2, 4, 5, 6, 3]]
    with pytest.raises(EmbeddingInputError) as exc_info:
        provider.embed_query("x x x x x")  # 2 + 5 + 2 = 9 tokens > 8 because of the instruction
    assert exc_info.value.code == "too_long"


# --- invalid model output and inference failures -------------------------------------------------


def _const(value: float, shape_fn=None):
    def output(batch, length):
        shape = shape_fn(batch, length) if shape_fn else (batch, length, DIM)
        return np.full(shape, value, dtype=np.float32)

    return output


@pytest.mark.parametrize(
    "output",
    [
        _const(0.1, lambda b, n: (b, n, 383)),
        _const(0.1, lambda b, n: (b, DIM)),
        _const(0.1, lambda b, n: (b + 1, n, DIM)),
        _const(float("nan")),
        _const(float("inf")),
        _const(0.0),
        lambda b, n: "not an array",
    ],
    ids=["383-dims", "rank-2", "wrong-batch", "nan", "inf", "zero-vector", "non-numeric"],
)
def test_invalid_model_output_is_rejected(model_dir: Path, output) -> None:
    provider, _ = _load(model_dir, FakeSession(output=output))
    with pytest.raises(EmbeddingOutputError) as exc_info:
        provider.embed_passages(["alpha"])
    assert exc_info.value.code == "invalid_output"


def test_runtime_failure_is_an_inference_error(model_dir: Path) -> None:
    provider, _ = _load(model_dir, FakeSession(error=RuntimeError("onnxruntime exploded")))
    with pytest.raises(EmbeddingInferenceError) as exc_info:
        provider.embed_passages(["alpha"])
    assert exc_info.value.code == "model_error"


# --- concurrency and loading once ----------------------------------------------------------------


def test_model_calls_are_serialised(model_dir: Path) -> None:
    provider, session = _load(model_dir, FakeSession(delay=0.02))
    threads = [threading.Thread(target=provider.embed_passages, args=(["alpha"],)) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(session.feeds) == 6
    assert session.max_active == 1


def test_holder_loads_once_even_with_concurrent_callers(model_dir: Path) -> None:
    calls = []

    def loader():
        calls.append(1)
        time.sleep(0.02)
        return _load(model_dir)[0]

    holder = EmbeddingProviderHolder(loader, spec=BGE_SMALL_EN_V1_5, model_dir=model_dir)
    results = []
    threads = [threading.Thread(target=lambda: results.append(holder.get())) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(calls) == 1
    assert len({id(r) for r in results}) == 1
    assert holder.loaded and holder.last_error is None


def test_holder_does_not_cache_a_failed_load(tmp_path: Path) -> None:
    attempts = []

    def loader():
        attempts.append(1)
        if len(attempts) == 1:
            raise EmbeddingModelUnavailable("model_files_missing", "missing")
        return object()

    holder = EmbeddingProviderHolder(loader, spec=BGE_SMALL_EN_V1_5, model_dir=tmp_path)
    with pytest.raises(EmbeddingModelUnavailable):
        holder.get()
    assert not holder.loaded and holder.last_error.code == "model_files_missing"
    assert holder.get() is not None  # fixed without a restart
    assert holder.loaded and holder.last_error is None and len(attempts) == 2


def test_holder_from_settings_does_not_touch_the_files(tmp_path: Path) -> None:
    holder = EmbeddingProviderHolder.from_settings(tmp_path / "absent", num_threads=None, query_instruction="")
    assert not holder.loaded and not holder.files_present()


def test_session_is_created_for_the_cpu_provider_only_with_the_configured_threads(
    tmp_path: Path, monkeypatch
) -> None:
    import types

    created = {}

    class FakeOptions:
        intra_op_num_threads = 0
        inter_op_num_threads = 0

    class FakeInferenceSession:
        def __init__(self, path, sess_options, providers):
            created.update(path=path, threads=sess_options.intra_op_num_threads,
                           inter=sess_options.inter_op_num_threads, providers=providers)

        def get_providers(self):
            return list(created["providers"])

    fake_ort = types.SimpleNamespace(SessionOptions=FakeOptions, InferenceSession=FakeInferenceSession,
                                     get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    create_cpu_session(tmp_path / "model.onnx", 3)
    assert created["providers"] == ["CPUExecutionProvider"]
    assert (created["threads"], created["inter"]) == (3, 1)


def test_session_on_another_provider_is_refused(tmp_path: Path, monkeypatch) -> None:
    import types

    class FakeInferenceSession:
        def __init__(self, path, sess_options, providers):
            pass

        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    fake_ort = types.SimpleNamespace(
        SessionOptions=lambda: types.SimpleNamespace(), InferenceSession=FakeInferenceSession
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    with pytest.raises(EmbeddingModelUnavailable) as exc_info:
        create_cpu_session(tmp_path / "model.onnx", None)
    assert exc_info.value.code == "model_load_failed"
