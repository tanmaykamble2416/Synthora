from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import Settings

VALID_SECRET = "a-valid-test-secret-that-is-long-enough-123456"


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "postgres_user": "u",
        "postgres_password": "p",
        "postgres_db": "d",
        "jwt_secret_key": VALID_SECRET,
    }
    values.update(overrides)
    # _env_file=None: ignore any real .env so the test is deterministic.
    return Settings(_env_file=None, **values)


def test_database_url_escapes_special_characters_in_password() -> None:
    settings = _settings(postgres_password="p@ss:w/rd#1", postgres_port=5433)
    url = settings.database_url
    assert url.drivername == "postgresql+asyncpg"
    assert url.password == "p@ss:w/rd#1"
    assert url.port == 5433
    # The rendered string must escape '@', ':', '/', '#' so they are not parsed as URL syntax.
    rendered = url.render_as_string(hide_password=False)
    assert "p%40ss%3Aw%2Frd%231@" in rendered


def test_password_is_hidden_in_repr_and_url_string() -> None:
    settings = _settings(postgres_password="super-secret")
    assert "super-secret" not in repr(settings)
    assert "super-secret" not in str(settings.database_url)


def test_invalid_port_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _settings(postgres_port=70000)


def test_missing_required_database_settings_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_docs_disabled_in_production() -> None:
    assert _settings(environment="development").docs_enabled is True
    assert _settings(environment="production").docs_enabled is False


# --- Day 2: JWT configuration -------------------------------------------------


def test_jwt_secret_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, postgres_user="u", postgres_password="p", postgres_db="d")


def test_short_jwt_secret_is_rejected_without_echoing_it() -> None:
    with pytest.raises(ValidationError) as exc_info:
        _settings(jwt_secret_key="short-secret-xyz")
    assert "short-secret-xyz" not in str(exc_info.value)


def test_database_password_not_echoed_in_validation_errors() -> None:
    with pytest.raises(ValidationError) as exc_info:
        _settings(postgres_password="db-pass-very-secret", postgres_port=70000)
    assert "db-pass-very-secret" not in str(exc_info.value)


@pytest.mark.parametrize(("algorithm", "min_bytes"), [("HS256", 32), ("HS384", 48), ("HS512", 64)])
def test_secret_length_depends_on_algorithm(algorithm: str, min_bytes: int) -> None:
    _settings(jwt_algorithm=algorithm, jwt_secret_key="k" * min_bytes)
    with pytest.raises(ValidationError):
        _settings(jwt_algorithm=algorithm, jwt_secret_key="k" * (min_bytes - 1))


def test_placeholder_jwt_secret_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _settings(jwt_secret_key="change-me-generate-a-real-secret-but-long-enough")


@pytest.mark.parametrize("algorithm", ["none", "RS256", "ES256", "HS1"])
def test_only_hmac_algorithms_are_configurable(algorithm: str) -> None:
    with pytest.raises(ValidationError):
        _settings(jwt_algorithm=algorithm)


@pytest.mark.parametrize("minutes", [0, 4, 1441])
def test_token_expiry_must_be_bounded(minutes: int) -> None:
    with pytest.raises(ValidationError):
        _settings(access_token_expire_minutes=minutes)


def test_jwt_secret_hidden_in_repr() -> None:
    assert VALID_SECRET not in repr(_settings())
    assert VALID_SECRET not in str(_settings().model_dump())


def test_database_url_for_other_database() -> None:
    url = _settings(postgres_db="dev").database_url_for("dev_test")
    assert url.database == "dev_test"


# --- Day 6: GROBID and chunking configuration -----------------------------------


def test_grobid_is_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROBID_ENABLED", raising=False)
    assert _settings().grobid_enabled is False


@pytest.mark.parametrize(
    ("raw", "normalized"),
    [
        ("http://127.0.0.1:8070", "http://127.0.0.1:8070"),
        ("http://grobid:8070/", "http://grobid:8070"),
        ("  https://grobid.internal  ", "https://grobid.internal"),
    ],
)
def test_grobid_url_is_normalized(raw: str, normalized: str) -> None:
    assert _settings(grobid_url=raw).grobid_url == normalized


@pytest.mark.parametrize(
    "url",
    [
        "ftp://127.0.0.1:8070",
        "file:///etc/passwd",
        "127.0.0.1:8070",
        "http://user:secret@127.0.0.1:8070",
        "http://127.0.0.1:8070/api/processFulltextDocument",
        "http://127.0.0.1:8070?x=1",
        "http://127.0.0.1:99999",
        "http://",
    ],
)
def test_unsafe_or_malformed_grobid_url_is_rejected(url: str) -> None:
    with pytest.raises(ValidationError) as excinfo:
        _settings(grobid_url=url)
    assert "secret" not in str(excinfo.value)


@pytest.mark.parametrize("seconds", [0, 4, 601])
def test_grobid_timeout_is_bounded(seconds: int) -> None:
    with pytest.raises(ValidationError):
        _settings(grobid_timeout_seconds=seconds)


def test_default_chunk_sizes() -> None:
    settings = _settings()
    assert (settings.chunk_min_words, settings.chunk_target_words, settings.chunk_max_words) == (60, 350, 500)


@pytest.mark.parametrize(
    ("minimum", "target", "maximum"),
    [(350, 350, 500), (60, 600, 500), (400, 350, 500)],
)
def test_inconsistent_chunk_sizes_are_rejected(minimum: int, target: int, maximum: int) -> None:
    with pytest.raises(ValidationError):
        _settings(chunk_min_words=minimum, chunk_target_words=target, chunk_max_words=maximum)


# --- Day 6 quality pass ---------------------------------------------------------------------


def test_quality_pass_defaults() -> None:
    settings = _settings()
    assert settings.extraction_detect_tables is True
    assert settings.chunk_token_counter == "word_proxy"
    assert settings.chunk_tokenizer_file is None
    assert settings.chunk_tokenizer_name == "BAAI/bge-small-en-v1.5"


@pytest.mark.parametrize("value", ["bert", "tokens", ""])
def test_unknown_token_counter_is_rejected(value: str) -> None:
    with pytest.raises(ValidationError):
        _settings(chunk_token_counter=value)


@pytest.mark.parametrize("name", ["has space", "x" * 51, "semi;colon", ""])
def test_tokenizer_label_is_restricted(name: str) -> None:
    with pytest.raises(ValidationError):
        _settings(chunk_tokenizer_name=name)


# --- Day 7: embeddings ---------------------------------------------------------------------------


def test_embedding_defaults() -> None:
    from app.core.config import PROJECT_ROOT

    settings = _settings()
    assert settings.embedding_model_dir == Path("backend/models/bge-small-en-v1.5")
    assert settings.embedding_model_path == (PROJECT_ROOT / "backend" / "models" / "bge-small-en-v1.5").resolve()
    assert settings.embedding_batch_size == 16
    assert settings.embedding_query_instruction == "Represent this sentence for searching relevant passages: "
    assert settings.embedding_num_threads is None


def test_absolute_embedding_model_dir_is_kept(tmp_path: Path) -> None:
    assert _settings(embedding_model_dir=tmp_path).embedding_model_path == tmp_path.resolve()


@pytest.mark.parametrize(("field", "value"), [("embedding_batch_size", 0), ("embedding_batch_size", 129),
                                              ("embedding_num_threads", 0), ("embedding_num_threads", 65),
                                              ("embedding_query_instruction", "x" * 201)])
def test_embedding_settings_are_bounded(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        _settings(**{field: value})


def test_query_instruction_can_be_disabled() -> None:
    assert _settings(embedding_query_instruction="").embedding_query_instruction == ""


def test_embedding_max_attempts_default_and_bounds() -> None:
    from app.core.config import EMBEDDING_MAX_ATTEMPTS_DEFAULT, EMBEDDING_MAX_ATTEMPTS_MAX, EMBEDDING_MAX_ATTEMPTS_MIN

    assert (EMBEDDING_MAX_ATTEMPTS_MIN, EMBEDDING_MAX_ATTEMPTS_DEFAULT, EMBEDDING_MAX_ATTEMPTS_MAX) == (1, 3, 10)
    assert _settings().embedding_max_attempts == 3
    assert _settings(embedding_max_attempts=1).embedding_max_attempts == 1
    assert _settings(embedding_max_attempts=10).embedding_max_attempts == 10
    for bad in (0, 11):
        with pytest.raises(ValidationError):
            _settings(embedding_max_attempts=bad)


# --- LLM and RAG settings (Day 9) ---------------------------------------------------------------------


def test_llm_defaults_are_disabled_and_need_no_key() -> None:
    settings = _settings()
    assert (settings.llm_provider, settings.llm_base_url, settings.llm_model, settings.llm_api_key) == (
        "disabled", "http://127.0.0.1:11434/v1", None, None
    )
    assert (settings.llm_temperature, settings.llm_max_output_tokens, settings.llm_timeout_seconds) == (0.1, 800, 60)
    assert settings.rag_context_token_budget == 6000


def test_an_enabled_provider_needs_a_model() -> None:
    with pytest.raises(ValidationError, match="LLM_MODEL is required"):
        _settings(llm_provider="openai_compatible")
    assert _settings(llm_provider="openai_compatible", llm_model="llama3.1:8b").llm_model == "llama3.1:8b"
    with pytest.raises(ValidationError):
        _settings(llm_provider="anthropic", llm_model="x")


@pytest.mark.parametrize(
    "model", ["llama3.1:8b", "qwen2.5:7b-instruct-q4_K_M", "meta-llama/Llama-3.1-8B", "gpt-4o-mini"]
)
def test_model_names_that_are_accepted(model: str) -> None:
    assert _settings(llm_model=model).llm_model == model


@pytest.mark.parametrize("model", ["", "two words", "a;b", "x" * 201, "quote'd"])
def test_model_names_that_are_rejected(model: str) -> None:
    with pytest.raises(ValidationError):
        _settings(llm_model=model)


@pytest.mark.parametrize(
    ("raw", "normalized"),
    [
        ("http://127.0.0.1:11434/v1/", "http://127.0.0.1:11434/v1"),
        ("  https://api.example.com/v1  ", "https://api.example.com/v1"),
        ("http://ollama:11434/v1", "http://ollama:11434/v1"),
        ("https://gateway.example.com/openai/v1", "https://gateway.example.com/openai/v1"),
    ],
)
def test_llm_base_url_is_normalized(raw: str, normalized: str) -> None:
    assert _settings(llm_base_url=raw).llm_base_url == normalized


@pytest.mark.parametrize(
    "url",
    ["ftp://host/v1", "127.0.0.1:11434/v1", "http:///v1", "https://user:pw@api.example.com/v1",
     "https://api.example.com/v1?key=abc", "https://api.example.com/v1#x", "http://host:99999/v1"],
)
def test_unsafe_or_malformed_llm_base_url_is_rejected(url: str) -> None:
    with pytest.raises(ValidationError):
        _settings(llm_base_url=url)


def test_an_api_key_is_never_sent_over_plain_http_to_a_remote_host() -> None:
    key = "sk-live-SECRET-value-123"
    with pytest.raises(ValidationError) as caught:
        _settings(llm_base_url="http://api.example.com/v1", llm_api_key=key)
    assert "LLM_API_KEY may only be sent over https" in str(caught.value)
    assert key not in str(caught.value)
    for url in ("https://api.example.com/v1", "http://127.0.0.1:11434/v1", "http://localhost:11434/v1",
                "http://[::1]:11434/v1"):
        assert _settings(llm_base_url=url, llm_api_key=key).llm_api_key.get_secret_value() == key


def test_an_empty_api_key_means_none_and_a_key_is_hidden() -> None:
    assert _settings(llm_api_key="").llm_api_key is None
    assert _settings(llm_api_key="   ").llm_api_key is None
    settings = _settings(llm_base_url="https://api.example.com/v1", llm_api_key="sk-hidden-123")
    assert "sk-hidden-123" not in repr(settings) and "sk-hidden-123" not in str(settings.llm_api_key)


@pytest.mark.parametrize(
    "overrides",
    [{"llm_temperature": -0.1}, {"llm_temperature": 2.1}, {"llm_temperature": float("nan")},
     {"llm_max_output_tokens": 0}, {"llm_max_output_tokens": 8193}, {"llm_timeout_seconds": 0},
     {"llm_timeout_seconds": 601}, {"rag_context_token_budget": 255}, {"rag_context_token_budget": 128_001}],
)
def test_llm_and_rag_limits_are_bounded(overrides: dict) -> None:
    with pytest.raises(ValidationError):
        _settings(**overrides)


# --- Background jobs: Celery + Redis (Day 10) ---------------------------------------------------------


def test_job_defaults_are_off_and_safe() -> None:
    settings = _settings()
    assert settings.jobs_enabled is False
    assert settings.celery_broker_url.get_secret_value() == "redis://127.0.0.1:6379/0"
    assert settings.celery_visibility_timeout_seconds == 3600
    assert (settings.job_lease_seconds, settings.job_heartbeat_seconds) == (60, 20)
    assert settings.job_max_retries == 5
    assert (settings.job_dispatch_grace_seconds, settings.job_requeue_grace_minutes) == (30, 20)
    assert settings.embedding_job_batches_per_slice == 1


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("redis://127.0.0.1:6379/0", "redis://127.0.0.1:6379/0"), ("  redis://127.0.0.1:6380/15 ", "redis://127.0.0.1:6380/15"),
     ("redis://127.0.0.1", "redis://127.0.0.1"), ("redis://localhost:6379/", "redis://localhost:6379/"),
     ("redis://:pw@127.0.0.1:6379/0", "redis://:pw@127.0.0.1:6379/0"),
     ("rediss://user:pw@cache.example.com:6380/1", "rediss://user:pw@cache.example.com:6380/1")],
)
def test_broker_urls_that_are_accepted(raw: str, expected: str) -> None:
    assert _settings(celery_broker_url=raw).celery_broker_url.get_secret_value() == expected


@pytest.mark.parametrize(
    "url",
    ["amqp://127.0.0.1:5672//", "http://127.0.0.1:6379", "redis://", "redis://127.0.0.1:99999/0",
     "redis://127.0.0.1:6379/16", "redis://127.0.0.1:6379/db", "redis://127.0.0.1:6379/0?ssl=true",
     "redis://127.0.0.1:6379/0#x", "redis://:pw@cache.example.com:6379/0"],
)
def test_broker_urls_that_are_rejected(url: str) -> None:
    with pytest.raises(ValidationError):
        _settings(celery_broker_url=url)


def test_broker_password_is_never_echoed_or_logged() -> None:
    with pytest.raises(ValidationError) as exc_info:
        _settings(celery_broker_url="redis://:broker-pass-xyz@cache.example.com:6379/0")
    assert "broker-pass-xyz" not in str(exc_info.value)
    settings = _settings(celery_broker_url="redis://user:broker-pass-xyz@127.0.0.1:6379/2")
    assert "broker-pass-xyz" not in repr(settings)
    assert settings.celery_broker_url_redacted == "redis://user:***@127.0.0.1:6379/2"
    assert _settings(celery_broker_url="redis://:p@[::1]:6379/0").celery_broker_url_redacted == "redis://:***@[::1]:6379/0"
    assert _settings().celery_broker_url_redacted == "redis://127.0.0.1:6379/0"


def test_visibility_timeout_must_outlast_the_longest_countdown() -> None:
    # Default EXTRACTION_STALE_MINUTES=15 -> (15 + 1) * 60 + 600 = 1560 s.
    assert _settings(celery_visibility_timeout_seconds=1560).celery_visibility_timeout_seconds == 1560
    with pytest.raises(ValidationError):
        _settings(celery_visibility_timeout_seconds=1559)
    with pytest.raises(ValidationError):  # 120 stale minutes need at least 7860 s
        _settings(extraction_stale_minutes=120)
    assert _settings(extraction_stale_minutes=120, celery_visibility_timeout_seconds=7860).extraction_stale_minutes == 120


@pytest.mark.parametrize(
    "overrides",
    [{"celery_visibility_timeout_seconds": 299}, {"celery_visibility_timeout_seconds": 86_401},
     {"job_lease_seconds": 14}, {"job_lease_seconds": 601}, {"job_max_retries": 0}, {"job_max_retries": 21},
     {"job_dispatch_grace_seconds": 4}, {"job_dispatch_grace_seconds": 3601},
     {"job_requeue_grace_minutes": 0}, {"job_requeue_grace_minutes": 1441},
     {"embedding_job_batches_per_slice": 0}, {"embedding_job_batches_per_slice": 1001}],
)
def test_job_settings_are_bounded(overrides: dict) -> None:
    with pytest.raises(ValidationError):
        _settings(**overrides)
