"""Application configuration loaded from environment variables / the root .env file."""

import ipaddress
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

# researchmind/backend/app/core/config.py -> parents[3] == researchmind/
PROJECT_ROOT = Path(__file__).resolve().parents[3]
ENV_FILE = PROJECT_ROOT / ".env"

JWT_SECRET_PLACEHOLDER_PREFIX = "change-me"
# RFC 7518 §3.2: an HMAC key must be at least as long as the hash output.
JWT_SECRET_MIN_BYTES = {"HS256": 32, "HS384": 48, "HS512": 64}

# Chunks per embedding model call (Day 7). The single source of truth for the allowed range,
# used by Settings.embedding_batch_size and by EmbeddingService.
EMBEDDING_BATCH_SIZE_MIN = 1
EMBEDDING_BATCH_SIZE_MAX = 128
# Total embedding attempts per chunk before a 'failed' row counts as exhausted and is no longer
# retried (Day 7, E3). Shared by Settings.embedding_max_attempts and EmbeddingService.
EMBEDDING_MAX_ATTEMPTS_MIN = 1
EMBEDDING_MAX_ATTEMPTS_MAX = 10
EMBEDDING_MAX_ATTEMPTS_DEFAULT = 3
# Committed embedding batches per background-job slice (Day 10). The upper bound equals the
# synchronous embedding endpoint's max_batches limit.
EMBEDDING_JOB_BATCHES_PER_SLICE_MAX = 1000
# Extra room the broker's visibility timeout must leave above the longest planned task countdown
# (the "paper busy" deferral of EXTRACTION_STALE_MINUTES + 1 minute), in seconds (Day 10).
CELERY_VISIBILITY_MARGIN_SECONDS = 600


def _is_loopback(host: str) -> bool:
    """localhost, 127.0.0.0/8 or ::1: traffic that never leaves the machine (Day 9, LLM_API_KEY)."""
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class Settings(BaseSettings):
    """Typed settings. Real environment variables override values in .env."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        # Never echo raw values (passwords, JWT secret) inside validation errors/tracebacks.
        hide_input_in_errors=True,
    )

    # --- Application ---
    app_name: str = "SYNTHORA"
    environment: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    api_v1_prefix: str = "/api/v1"

    # --- PostgreSQL ---
    # 127.0.0.1, not "localhost": docker-compose publishes PostgreSQL on IPv4 127.0.0.1 only.
    # On Windows "localhost" resolves to IPv6 ::1 first, and each refused ::1 attempt costs ~2 s
    # before falling back to 127.0.0.1.
    postgres_host: str = "127.0.0.1"
    postgres_port: int = Field(default=5433, ge=1, le=65535)
    postgres_user: str = Field(min_length=1)
    postgres_password: SecretStr
    postgres_db: str = Field(min_length=1)

    # --- Connection pool ---
    db_pool_size: int = Field(default=5, ge=1, le=50)
    db_max_overflow: int = Field(default=10, ge=0, le=100)
    db_pool_timeout: int = Field(default=30, ge=1, le=300)
    db_connect_timeout: int = Field(default=5, ge=1, le=60)
    db_echo: bool = False

    # --- JWT authentication ---
    # No default: the app must not start with an implicit/weak signing key.
    jwt_secret_key: SecretStr
    # Restricted to HMAC algorithms. "none" and asymmetric algorithms are impossible
    # to configure, and decoding always passes this single algorithm explicitly.
    jwt_algorithm: Literal["HS256", "HS384", "HS512"] = "HS256"
    jwt_issuer: str = Field(default="synthora-api", min_length=1)
    jwt_audience: str = Field(default="synthora-clients", min_length=1)
    access_token_expire_minutes: int = Field(default=30, ge=5, le=1440)

    # --- Paper file storage ---
    # Relative paths are resolved against the PROJECT ROOT (not the current working
    # directory), so uvicorn/pytest started from backend/ use the same location.
    paper_storage_dir: Path = Path("storage")
    # Mebibytes (1 MB = 1024 * 1024 bytes).
    max_upload_size_mb: int = Field(default=25, ge=1, le=512)

    # --- PDF text extraction (Day 5) ---
    # Documents with more pages are rejected (failure_code = too_many_pages).
    extraction_max_pages: int = Field(default=2000, ge=1, le=20_000)
    # A paper left in "processing" for longer than this (e.g. after a crash) may be
    # claimed again by a new extraction request.
    extraction_stale_minutes: int = Field(default=15, ge=1, le=1440)
    # Day 6 quality pass: find table regions with PyMuPDF so that GROBID paragraphs made of
    # table cells become separate table chunks. Runs only when GROBID's TEI is used (~0.1 s/page).
    extraction_detect_tables: bool = True

    # --- GROBID document structure (Day 6) ---
    # Optional. When disabled or unreachable, extraction still succeeds with the
    # PyMuPDF page-based fallback (structure_source = page_fallback).
    grobid_enabled: bool = False
    # Base URL only (scheme://host:port), no credentials, path, query or fragment.
    grobid_url: str = "http://127.0.0.1:8070"
    # Upper bound for one full-text request (large papers take tens of seconds on CPU).
    grobid_timeout_seconds: int = Field(default=120, ge=5, le=600)

    # --- Chunking (Day 6) ---
    # Sizes are in WORDS (whitespace-separated), a temporary proxy for tokens until
    # Day 7 introduces the embedding model's real tokenizer.
    chunk_target_words: int = Field(default=350, ge=50, le=2000)
    chunk_max_words: int = Field(default=500, ge=50, le=4000)
    chunk_min_words: int = Field(default=60, ge=1, le=1000)
    # What the three sizes above count (Day 6 quality pass). "word_proxy" (default) counts
    # words. "tokenizer" uses CHUNK_TOKENIZER_FILE (a local tokenizer.json, never downloaded)
    # and falls back to word_proxy if it or the optional `tokenizers` package is missing.
    chunk_token_counter: Literal["word_proxy", "tokenizer"] = "word_proxy"
    chunk_tokenizer_file: Path | None = None
    # Label stored as token_count_method = "tokenizer:<name>".
    chunk_tokenizer_name: str = Field(default="BAAI/bge-small-en-v1.5", pattern=r"^[A-Za-z0-9._@/\-]{1,50}$")

    # --- Embeddings (Day 7) ---
    # Folder holding the pinned BAAI/bge-small-en-v1.5 files (onnx/model.onnx, tokenizer.json).
    # Relative paths are resolved against the PROJECT ROOT. Files are never downloaded at
    # runtime; if they are missing, embedding features answer 503 and nothing else is affected.
    embedding_model_dir: Path = Path("backend/models/bge-small-en-v1.5")
    # Chunks per model call. Larger batches are faster per chunk but use more memory.
    embedding_batch_size: int = Field(default=16, ge=EMBEDDING_BATCH_SIZE_MIN, le=EMBEDDING_BATCH_SIZE_MAX)
    # A chunk is tried at most this many times in total (first try included). A 'failed' row
    # with attempts >= this value is exhausted: kept as 'failed', reported, never retried.
    embedding_max_attempts: int = Field(
        default=EMBEDDING_MAX_ATTEMPTS_DEFAULT, ge=EMBEDDING_MAX_ATTEMPTS_MIN, le=EMBEDDING_MAX_ATTEMPTS_MAX
    )
    # Prepended to search queries only (never to stored passages), as recommended for BGE
    # retrieval. Empty string disables it.
    embedding_query_instruction: str = Field(
        default="Represent this sentence for searching relevant passages: ", max_length=200
    )
    # ONNX Runtime intra-op threads; unset = ONNX Runtime's default (all physical cores).
    embedding_num_threads: int | None = Field(default=None, ge=1, le=64)

    # --- LLM generation (Day 9) ---
    # disabled (default): no LLM is ever called. openai_compatible: an OpenAI-compatible Chat
    # Completions API at LLM_BASE_URL, e.g. local Ollama at http://127.0.0.1:11434/v1 (no key),
    # or a hosted provider over https with LLM_API_KEY. Nothing calls out unless configured.
    llm_provider: Literal["disabled", "openai_compatible"] = "disabled"
    llm_base_url: str = "http://127.0.0.1:11434/v1"
    # Required when LLM_PROVIDER=openai_compatible, e.g. "llama3.1:8b" (Ollama) or a hosted model id.
    llm_model: str | None = Field(default=None, pattern=r"^[A-Za-z0-9._:/@+\-]{1,200}$")
    # Optional (local Ollama needs none). Sent only as a Bearer header; never logged.
    llm_api_key: SecretStr | None = None
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_max_output_tokens: int = Field(default=800, ge=1, le=8192)
    # Total time allowed for one generation request (connect + send + wait + read).
    llm_timeout_seconds: int = Field(default=60, ge=1, le=600)

    # --- RAG (Day 9) ---
    # Token budget for the retrieved passages placed in the prompt (independent of the 512-token
    # embedding limit and of LLM_MAX_OUTPUT_TOKENS).
    rag_context_token_budget: int = Field(default=6000, ge=256, le=128_000)

    # --- Background jobs: Celery + Redis (Day 10) ---
    # Off by default: the job endpoints answer 503 and nothing is ever published. The synchronous
    # extraction and embedding endpoints work exactly the same either way.
    jobs_enabled: bool = False
    # Redis is the Celery BROKER ONLY (no result backend): PostgreSQL holds every job's state.
    # redis:// or rediss://, host, optional port and database number; no query or fragment.
    # Credentials are allowed only with rediss:// or a loopback host, and are never logged.
    celery_broker_url: SecretStr = SecretStr("redis://127.0.0.1:6379/0")
    # Seconds before Redis hands an unacknowledged message to another worker. Must exceed the
    # longest planned countdown (EXTRACTION_STALE_MINUTES + 1 minute) plus a margin, or a waiting
    # task would be delivered twice.
    celery_visibility_timeout_seconds: int = Field(default=3600, ge=300, le=86_400)
    # A running job's lease (renewed by a heartbeat every third of it). An execution that stops
    # renewing for this long is considered dead and its job can be taken over.
    job_lease_seconds: int = Field(default=60, ge=15, le=600)
    # Consecutive interrupted or failed executions of one job before it is marked failed.
    job_max_retries: int = Field(default=5, ge=1, le=20)
    # A queued job whose message was never confirmed as published is re-dispatched after this.
    job_dispatch_grace_seconds: int = Field(default=30, ge=5, le=3600)
    # A queued job not picked up this long after its planned start is re-dispatched (lost message).
    job_requeue_grace_minutes: int = Field(default=20, ge=1, le=1440)
    # Committed embedding batches per job slice; each slice is one short Celery task.
    embedding_job_batches_per_slice: int = Field(default=1, ge=1, le=EMBEDDING_JOB_BATCHES_PER_SLICE_MAX)

    @field_validator("celery_broker_url")
    @classmethod
    def _validate_celery_broker_url(cls, value: SecretStr) -> SecretStr:
        # Messages never include the URL itself: it may carry a password.
        raw = value.get_secret_value().strip()
        parts = urlsplit(raw)
        if parts.scheme not in ("redis", "rediss") or not parts.hostname:
            raise ValueError("CELERY_BROKER_URL must be a redis:// or rediss:// URL such as redis://127.0.0.1:6379/0.")
        try:
            parts.port  # noqa: B018 - raises ValueError for an out-of-range port
        except ValueError as exc:
            raise ValueError("CELERY_BROKER_URL has an invalid port.") from exc
        if parts.query or parts.fragment:
            raise ValueError("CELERY_BROKER_URL must not contain a query or fragment.")
        database = parts.path.lstrip("/")
        if parts.path not in ("", "/") and not (database.isdigit() and 0 <= int(database) <= 15):
            raise ValueError("CELERY_BROKER_URL path must be a Redis database number (0-15).")
        if (parts.username or parts.password) and parts.scheme != "rediss" and not _is_loopback(parts.hostname):
            raise ValueError("CELERY_BROKER_URL credentials may only be sent with rediss:// (or to a loopback host).")
        return SecretStr(raw)

    @model_validator(mode="after")
    def _check_visibility_timeout(self) -> "Settings":
        longest_countdown = (self.extraction_stale_minutes + 1) * 60
        if self.celery_visibility_timeout_seconds < longest_countdown + CELERY_VISIBILITY_MARGIN_SECONDS:
            raise ValueError(
                "CELERY_VISIBILITY_TIMEOUT_SECONDS must be at least (EXTRACTION_STALE_MINUTES + 1) * 60 + "
                f"{CELERY_VISIBILITY_MARGIN_SECONDS} seconds."
            )
        return self

    @field_validator("grobid_url")
    @classmethod
    def _validate_grobid_url(cls, value: str) -> str:
        parts = urlsplit(value.strip())
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("GROBID_URL must be an http(s) URL such as http://127.0.0.1:8070.")
        if parts.username or parts.password:
            raise ValueError("GROBID_URL must not contain credentials.")
        if parts.path not in ("", "/") or parts.query or parts.fragment:
            raise ValueError("GROBID_URL must be a base URL without path, query or fragment.")
        try:
            parts.port  # noqa: B018 - raises ValueError for an out-of-range port
        except ValueError as exc:
            raise ValueError("GROBID_URL has an invalid port.") from exc
        return f"{parts.scheme}://{parts.netloc}"

    @field_validator("llm_base_url")
    @classmethod
    def _validate_llm_base_url(cls, value: str) -> str:
        parts = urlsplit(value.strip())
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("LLM_BASE_URL must be an http(s) URL such as http://127.0.0.1:11434/v1.")
        if parts.username or parts.password:
            raise ValueError("LLM_BASE_URL must not contain credentials; use LLM_API_KEY.")
        if parts.query or parts.fragment:
            raise ValueError("LLM_BASE_URL must not contain a query or fragment.")
        try:
            parts.port  # noqa: B018 - raises ValueError for an out-of-range port
        except ValueError as exc:
            raise ValueError("LLM_BASE_URL has an invalid port.") from exc
        return f"{parts.scheme}://{parts.netloc}{parts.path.rstrip('/')}"

    @field_validator("llm_api_key", mode="before")
    @classmethod
    def _empty_llm_api_key_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        if isinstance(value, SecretStr) and not value.get_secret_value().strip():
            return None
        return value

    @model_validator(mode="after")
    def _check_llm_settings(self) -> "Settings":
        if self.llm_provider == "openai_compatible" and not self.llm_model:
            raise ValueError("LLM_MODEL is required when LLM_PROVIDER=openai_compatible.")
        if self.llm_api_key is not None:
            parts = urlsplit(self.llm_base_url)
            if parts.scheme != "https" and not _is_loopback(parts.hostname or ""):
                # Error messages deliberately never include the key.
                raise ValueError("LLM_API_KEY may only be sent over https (or to a loopback address).")
        return self

    @model_validator(mode="after")
    def _check_chunk_sizes(self) -> "Settings":
        if not (self.chunk_min_words < self.chunk_target_words <= self.chunk_max_words):
            raise ValueError("Chunk sizes must satisfy CHUNK_MIN_WORDS < CHUNK_TARGET_WORDS <= CHUNK_MAX_WORDS.")
        return self

    @field_validator("jwt_secret_key")
    @classmethod
    def _reject_placeholder_secret(cls, value: SecretStr) -> SecretStr:
        # Error messages deliberately never include the secret itself.
        if value.get_secret_value().strip().lower().startswith(JWT_SECRET_PLACEHOLDER_PREFIX):
            raise ValueError("JWT_SECRET_KEY is still the placeholder from .env.example; generate a real secret.")
        return value

    @model_validator(mode="after")
    def _check_secret_length_for_algorithm(self) -> "Settings":
        minimum = JWT_SECRET_MIN_BYTES[self.jwt_algorithm]
        if len(self.jwt_secret_key.get_secret_value().encode("utf-8")) < minimum:
            raise ValueError(f"JWT_SECRET_KEY must be at least {minimum} bytes for {self.jwt_algorithm}.")
        return self

    @property
    def database_url(self) -> URL:
        """Build the async DSN with URL.create so special characters in the
        password are escaped correctly, and the password never appears in repr()."""
        return self.database_url_for(self.postgres_db)

    def database_url_for(self, database: str) -> URL:
        """Same server and credentials, different database (used for the test DB)."""
        return URL.create(
            drivername="postgresql+asyncpg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=database,
        )

    @property
    def docs_enabled(self) -> bool:
        return self.environment != "production"

    @property
    def paper_storage_root(self) -> Path:
        root = self.paper_storage_dir.expanduser()
        if not root.is_absolute():
            root = PROJECT_ROOT / root
        return root.resolve()

    @property
    def embedding_model_path(self) -> Path:
        path = self.embedding_model_dir.expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path.resolve()

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def celery_broker_url_redacted(self) -> str:
        """The broker URL safe for logs: any password is replaced by '***'."""
        parts = urlsplit(self.celery_broker_url.get_secret_value())
        if parts.password is None:
            return parts.geturl()
        user = f"{parts.username}:" if parts.username else ":"
        host = parts.hostname or ""
        if ":" in host:  # IPv6 literal
            host = f"[{host}]"
        netloc = f"{user}***@{host}" + (f":{parts.port}" if parts.port else "")
        return parts._replace(netloc=netloc).geturl()

    @property
    def job_heartbeat_seconds(self) -> float:
        """How often a running job renews its lease: a third of the lease."""
        return self.job_lease_seconds / 3


@lru_cache
def get_settings() -> Settings:
    """Cached so .env is parsed once. Tests call get_settings.cache_clear()."""
    return Settings()
