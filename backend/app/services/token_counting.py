"""How chunk sizes are measured (Day 6 quality pass). Pluggable; word_proxy by default.

A TokenCounter has a `method` label, stored in paper_chunks.token_count_method, and a
`count(text)` function, stored in paper_chunks.token_count. The label always says what was
actually counted, so an approximation is never presented as a tokenizer count:

  word_proxy         whitespace-separated words (Day 6 default; NOT model tokens)
  tokenizer:<name>   tokens of a real tokenizer, without special tokens such as [CLS]/[SEP]

Extraction must never depend on downloading a model. CHUNK_TOKEN_COUNTER=tokenizer therefore
only uses a tokenizer.json that already exists on disk (CHUNK_TOKENIZER_FILE), via the optional
`tokenizers` package. If either is missing, or the file cannot be loaded, extraction logs a
warning and falls back to word_proxy, and the chunks are labelled word_proxy.

Day 7: load_local_tokenizer() is the single place that opens a tokenizer.json. The chunk
counter below and the embedding model (embedding_provider.py) both use it, so chunk sizes and
the model's 512-token input check always see the same tokens. Unlike the counter, the embedding
model never falls back to word_proxy: it fails closed (TokenizerUnavailableError).
"""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from app.services.pdf_text_cleaner import count_words

if TYPE_CHECKING:
    from tokenizers import Tokenizer

logger = logging.getLogger(__name__)

WORD_PROXY_METHOD = "word_proxy"
TOKENIZER_METHOD_PREFIX = "tokenizer:"


class TokenCounter(Protocol):
    @property
    def method(self) -> str: ...

    def count(self, text: str) -> int: ...


@dataclass(frozen=True, slots=True)
class WordProxyCounter:
    method: str = WORD_PROXY_METHOD

    def count(self, text: str) -> int:
        return count_words(text)


WORD_PROXY = WordProxyCounter()


@dataclass(frozen=True, slots=True)
class TokenizerCounter:
    """Counts with a real tokenizer. `encode(text)` returns the token ids WITHOUT special tokens."""

    name: str
    encode: Callable[[str], Sequence[int]]

    @property
    def method(self) -> str:
        return f"{TOKENIZER_METHOD_PREFIX}{self.name}"

    def count(self, text: str) -> int:
        if not text or not text.strip():
            return 0
        return len(self.encode(text))


class TokenizerUnavailableError(Exception):
    """A local tokenizer.json could not be used. reason: missing_file | package_missing | unreadable."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def load_local_tokenizer(tokenizer_file: Path | str) -> "Tokenizer":
    """Open a local tokenizer.json (never downloads), with truncation and padding switched off.

    A model's tokenizer.json may enable truncation (e.g. at 512) or padding. Either would make
    counts wrong: truncation caps them, so an over-long text would look like it fits, and
    padding inflates them. Every count must see the exact, full length.
    """
    path = Path(tokenizer_file)
    if not path.is_file():
        raise TokenizerUnavailableError("missing_file", "the tokenizer file does not exist")
    try:
        from tokenizers import Tokenizer  # optional for extraction, required for embeddings (Day 7)
    except ImportError as exc:
        raise TokenizerUnavailableError("package_missing", "the 'tokenizers' package is not installed") from exc
    try:
        tokenizer = Tokenizer.from_file(str(path))
    except Exception as exc:  # corrupt or incompatible file
        message = f"the tokenizer file could not be loaded ({type(exc).__name__})"
        raise TokenizerUnavailableError("unreadable", message) from exc
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def load_token_counter(mode: str, tokenizer_file: Path | None, tokenizer_name: str) -> TokenCounter:
    """The configured counter, or WORD_PROXY when a tokenizer is not available locally."""
    if mode == WORD_PROXY_METHOD:
        return WORD_PROXY
    return _load_tokenizer_counter(str(tokenizer_file) if tokenizer_file else None, tokenizer_name)


@lru_cache(maxsize=4)
def _load_tokenizer_counter(tokenizer_file: str | None, tokenizer_name: str) -> TokenCounter:
    # Loaded once per process and reused (lru_cache), never per chunk or per request.
    # Extraction must never fail because of the tokenizer, so every problem falls back to word_proxy.
    if not tokenizer_file:
        logger.warning("CHUNK_TOKEN_COUNTER=tokenizer but CHUNK_TOKENIZER_FILE is not an existing file; using word_proxy")
        return WORD_PROXY
    try:
        tokenizer = load_local_tokenizer(tokenizer_file)
    except TokenizerUnavailableError as exc:
        messages = {
            "missing_file": "CHUNK_TOKEN_COUNTER=tokenizer but CHUNK_TOKENIZER_FILE is not an existing file; "
            "using word_proxy",
            "package_missing": "CHUNK_TOKEN_COUNTER=tokenizer but the 'tokenizers' package is not installed; "
            "using word_proxy",
        }
        logger.warning(messages.get(exc.reason, f"Could not load the tokenizer file ({exc}); using word_proxy"))
        return WORD_PROXY
    return TokenizerCounter(name=tokenizer_name, encode=lambda text: tokenizer.encode(text, add_special_tokens=False).ids)
