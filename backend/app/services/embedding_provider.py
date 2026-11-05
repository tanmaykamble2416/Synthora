"""Embedding model for chunks and queries (Day 7). The ONLY module that knows ONNX/BGE details.

Model: BAAI/bge-small-en-v1.5, pinned to Hugging Face revision 5c38ec7, run with ONNX Runtime
on the CPU. The files are read from a local folder (EMBEDDING_MODEL_DIR) and verified against
pinned sha256 checksums; nothing is ever downloaded at runtime.

How a text becomes a vector (matching the model's own configuration):
  1. Tokenize with the model's tokenizer.json, including [CLS] and [SEP]. Truncation is OFF:
     a text with more than 512 tokens is REJECTED (EmbeddingInputError), never cut.
  2. Run the model on a batch padded to its longest text (attention_mask marks real tokens,
     token_type_ids are all 0).
  3. Pool with the [CLS] token: the hidden state at position 0 (the model's 1_Pooling config is
     pooling_mode_cls_token = true; mean pooling is NOT what this model was trained with).
  4. L2-normalize, so cosine similarity = dot product.
  5. Validate: shape (n, 384), every value finite, no zero vector, unit length.

Errors are explicit and never swallowed here; callers decide what to record:
  EmbeddingModelUnavailable  files missing, checksum mismatch, runtime/tokenizer missing, load
                             failure, unexpected model signature (the API answers 503)
  EmbeddingInputError        empty text, or more tokens than the model accepts
  EmbeddingInferenceError    the ONNX Runtime call itself failed
  EmbeddingOutputError       the model returned something that is not a valid embedding

Nothing here touches the database, and PDF extraction never imports this module.
"""

import hashlib
import logging
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from app.services.token_counting import TokenizerUnavailableError, load_local_tokenizer

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class EmbeddingModelSpec:
    name: str
    revision: str
    dimension: int
    max_input_tokens: int  # including the special tokens [CLS] and [SEP]
    pooling: Literal["cls"]
    input_template: str  # how a chunk becomes model input; "text-v1" = the chunk text, unchanged
    onnx_file: str
    onnx_sha256: str
    tokenizer_file: str
    tokenizer_sha256: str

    @property
    def config_key(self) -> str:
        """Stored in paper_chunk_embeddings.embedding_config, e.g. 'bge-small-en-v1.5@5c38ec7:text-v1'."""
        return f"{self.name.rsplit('/', 1)[-1]}@{self.revision[:7]}:{self.input_template}"


BGE_SMALL_EN_V1_5 = EmbeddingModelSpec(
    name="BAAI/bge-small-en-v1.5",
    revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    dimension=384,
    max_input_tokens=512,
    pooling="cls",
    input_template="text-v1",
    onnx_file="onnx/model.onnx",
    onnx_sha256="828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
    tokenizer_file="tokenizer.json",
    tokenizer_sha256="d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
)

# Unit-length tolerance after normalisation (float32 model output, float64 arithmetic).
_NORM_TOLERANCE = 1e-3
_MIN_NORM = 1e-12


# --- errors ------------------------------------------------------------------------------------


class EmbeddingError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class EmbeddingModelUnavailable(EmbeddingError):
    """codes: model_files_missing, checksum_mismatch, runtime_missing, tokenizer_unavailable,
    model_load_failed, model_signature_invalid."""


class EmbeddingInputError(EmbeddingError):
    """codes: empty, too_long (token_count says how long)."""

    def __init__(self, code: str, message: str, token_count: int) -> None:
        super().__init__(code, message)
        self.token_count = token_count


class EmbeddingInferenceError(EmbeddingError):
    """code: model_error."""


class EmbeddingOutputError(EmbeddingError):
    """code: invalid_output."""


# --- input checks ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TokenCheck:
    status: Literal["ok", "empty", "too_long"]
    token_count: int  # tokens incl. [CLS]/[SEP]; 0 for 'empty' (nothing to embed)


class EmbeddingProvider(Protocol):
    @property
    def spec(self) -> EmbeddingModelSpec: ...

    @property
    def query_instruction(self) -> str: ...

    def check_text(self, text: str) -> TokenCheck: ...

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


# --- ONNX Runtime implementation ---------------------------------------------------------------

SessionFactory = Callable[[Path, int | None], Any]


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def create_cpu_session(onnx_path: Path, num_threads: int | None) -> Any:
    """An ONNX Runtime session restricted to the CPU execution provider."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise EmbeddingModelUnavailable("runtime_missing", "the 'onnxruntime' package is not installed") from exc
    options = ort.SessionOptions()
    if num_threads is not None:
        options.intra_op_num_threads = num_threads
    options.inter_op_num_threads = 1
    try:
        session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise EmbeddingModelUnavailable(
            "model_load_failed", f"ONNX Runtime could not load the model ({type(exc).__name__})"
        ) from exc
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise EmbeddingModelUnavailable("model_load_failed", "the model is not running on the CPU provider only")
    return session


class OnnxBgeProvider:
    """Thread-safe: tokenization is stateless (no padding/truncation state is ever set on the
    shared tokenizer) and model calls are serialised by a lock, one inference at a time."""

    def __init__(self, spec: EmbeddingModelSpec, tokenizer: Any, session: Any, *, query_instruction: str = "") -> None:
        self._spec = spec
        self._tokenizer = tokenizer
        self._session = session
        self._query_instruction = query_instruction
        self._lock = threading.Lock()
        inputs = {i.name for i in session.get_inputs()}
        self._uses_token_type_ids = "token_type_ids" in inputs
        self._output_name = session.get_outputs()[0].name

    @classmethod
    def load(
        cls,
        model_dir: Path,
        *,
        spec: EmbeddingModelSpec = BGE_SMALL_EN_V1_5,
        num_threads: int | None = None,
        query_instruction: str = "",
        session_factory: SessionFactory = create_cpu_session,
    ) -> "OnnxBgeProvider":
        onnx_path = model_dir / spec.onnx_file
        tokenizer_path = model_dir / spec.tokenizer_file
        missing = [name for name, path in ((spec.onnx_file, onnx_path), (spec.tokenizer_file, tokenizer_path))
                   if not path.is_file()]
        if missing:
            raise EmbeddingModelUnavailable(
                "model_files_missing", f"model files not found in EMBEDDING_MODEL_DIR: {', '.join(missing)}"
            )
        for name, path, expected in (
            (spec.onnx_file, onnx_path, spec.onnx_sha256),
            (spec.tokenizer_file, tokenizer_path, spec.tokenizer_sha256),
        ):
            if _sha256_of(path) != expected:
                raise EmbeddingModelUnavailable(
                    "checksum_mismatch", f"{name} does not match the pinned {spec.name} revision {spec.revision[:7]}"
                )
        try:
            tokenizer = load_local_tokenizer(tokenizer_path)
        except TokenizerUnavailableError as exc:
            raise EmbeddingModelUnavailable("tokenizer_unavailable", f"tokenizer unavailable: {exc}") from exc
        session = session_factory(onnx_path, num_threads)
        _check_signature(session, spec)
        logger.info("Embedding model loaded: %s@%s (CPU, %s dimensions)", spec.name, spec.revision[:7], spec.dimension)
        return cls(spec, tokenizer, session, query_instruction=query_instruction)

    @property
    def spec(self) -> EmbeddingModelSpec:
        return self._spec

    @property
    def query_instruction(self) -> str:
        return self._query_instruction

    def count_tokens(self, text: str) -> int:
        """Tokens the model would receive for this text, including [CLS] and [SEP]."""
        return len(self._tokenizer.encode(text, add_special_tokens=True).ids)

    def check_text(self, text: str) -> TokenCheck:
        if not text or not text.strip():
            return TokenCheck("empty", 0)
        count = self.count_tokens(text)
        if count <= 2:  # only [CLS] and [SEP]: the tokenizer found no content
            return TokenCheck("empty", 0)
        if count > self._spec.max_input_tokens:
            return TokenCheck("too_long", count)
        return TokenCheck("ok", count)

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text, in order. Rejects (never truncates) empty or over-long texts."""
        if not texts:
            return []
        encodings = [self._checked_encoding(text) for text in texts]
        return self._infer(encodings)

    def embed_query(self, text: str) -> list[float]:
        return self._infer([self._checked_encoding(self._query_instruction + text)])[0]

    # --- internals ------------------------------------------------------------------------------

    def _checked_encoding(self, text: str) -> Any:
        check = self.check_text(text)
        if check.status == "empty":
            raise EmbeddingInputError("empty", "there is no text to embed", 0)
        if check.status == "too_long":
            raise EmbeddingInputError(
                "too_long",
                f"the text has {check.token_count} tokens; the model accepts at most {self._spec.max_input_tokens}",
                check.token_count,
            )
        return self._tokenizer.encode(text, add_special_tokens=True)

    def _infer(self, encodings: Sequence[Any]) -> list[list[float]]:
        import numpy as np

        batch = len(encodings)
        length = max(len(e.ids) for e in encodings)
        input_ids = np.zeros((batch, length), dtype=np.int64)
        attention_mask = np.zeros((batch, length), dtype=np.int64)
        for row, encoding in enumerate(encodings):
            input_ids[row, : len(encoding.ids)] = encoding.ids
            attention_mask[row, : len(encoding.ids)] = 1
        feeds = {"input_ids": input_ids, "attention_mask": attention_mask}
        if self._uses_token_type_ids:
            feeds["token_type_ids"] = np.zeros((batch, length), dtype=np.int64)
        try:
            with self._lock:
                outputs = self._session.run([self._output_name], feeds)
        except Exception as exc:
            raise EmbeddingInferenceError("model_error", f"model inference failed ({type(exc).__name__})") from exc
        return _pooled_unit_vectors(outputs, batch, length, self._spec.dimension)


def _pooled_unit_vectors(outputs: Any, batch: int, length: int, dimension: int) -> list[list[float]]:
    import numpy as np

    def invalid(reason: str) -> EmbeddingOutputError:
        return EmbeddingOutputError("invalid_output", f"invalid model output: {reason}")

    try:
        hidden = np.asarray(outputs[0], dtype=np.float64)
    except Exception as exc:
        raise invalid("not a numeric array") from exc
    if hidden.shape != (batch, length, dimension):
        raise invalid(f"shape {hidden.shape}, expected {(batch, length, dimension)}")
    cls = hidden[:, 0, :]  # [CLS] pooling
    if not np.isfinite(cls).all():
        raise invalid("non-finite values")
    norms = np.linalg.norm(cls, axis=1)
    if (norms < _MIN_NORM).any():
        raise invalid("zero vector")
    vectors = cls / norms[:, None]
    if not np.isfinite(vectors).all() or (np.abs(np.linalg.norm(vectors, axis=1) - 1.0) > _NORM_TOLERANCE).any():
        raise invalid("not unit length after normalisation")
    return [[float(x) for x in row] for row in vectors]


def _check_signature(session: Any, spec: EmbeddingModelSpec) -> None:
    inputs = {i.name for i in session.get_inputs()}
    outputs = session.get_outputs()
    if not {"input_ids", "attention_mask"} <= inputs or not inputs <= {"input_ids", "attention_mask", "token_type_ids"}:
        raise EmbeddingModelUnavailable("model_signature_invalid", f"unexpected model inputs: {sorted(inputs)}")
    if not outputs:
        raise EmbeddingModelUnavailable("model_signature_invalid", "the model has no outputs")
    shape = list(outputs[0].shape or [])
    if len(shape) != 3 or shape[-1] != spec.dimension:
        raise EmbeddingModelUnavailable(
            "model_signature_invalid", f"unexpected output shape {shape}; expected [batch, sequence, {spec.dimension}]"
        )


# --- one provider per process ------------------------------------------------------------------


class EmbeddingProviderHolder:
    """Loads the provider once, on first use (loading hashes ~133 MB and builds an ONNX session,
    so call get() from a worker thread, not the event loop). A failed load is not cached: the
    next call retries, so fixing the model folder needs no restart."""

    def __init__(self, loader: Callable[[], EmbeddingProvider], *, spec: EmbeddingModelSpec, model_dir: Path) -> None:
        self._loader = loader
        self._provider: EmbeddingProvider | None = None
        self._lock = threading.Lock()
        self.spec = spec
        self.model_dir = model_dir
        self.last_error: EmbeddingModelUnavailable | None = None

    @classmethod
    def from_settings(
        cls, model_dir: Path, *, num_threads: int | None, query_instruction: str
    ) -> "EmbeddingProviderHolder":
        def loader() -> EmbeddingProvider:
            return OnnxBgeProvider.load(model_dir, num_threads=num_threads, query_instruction=query_instruction)

        return cls(loader, spec=BGE_SMALL_EN_V1_5, model_dir=model_dir)

    @property
    def loaded(self) -> bool:
        return self._provider is not None

    def files_present(self) -> bool:
        return all((self.model_dir / f).is_file() for f in (self.spec.onnx_file, self.spec.tokenizer_file))

    def get(self) -> EmbeddingProvider:
        provider = self._provider
        if provider is not None:
            return provider
        with self._lock:
            if self._provider is None:
                try:
                    self._provider = self._loader()
                except EmbeddingModelUnavailable as exc:
                    self.last_error = exc
                    logger.warning("Embedding model unavailable (%s): %s", exc.code, exc.message)
                    raise
                self.last_error = None
            return self._provider
