"""Business logic for health checks (kept out of the route layer)."""

import logging
import time

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.core.exceptions import (
    DatabaseUnavailableError,
    EmbeddingUnavailableError,
    ExtensionMissingError,
    GrobidUnavailableError,
)
from app.schemas.health import DatabaseHealthResponse, EmbeddingHealthResponse, GrobidHealthResponse
from app.services.embedding_provider import EmbeddingProviderHolder
from app.services.grobid_client import GrobidClient

logger = logging.getLogger(__name__)

REQUIRED_EXTENSION = "vector"


async def check_database(engine: AsyncEngine) -> DatabaseHealthResponse:
    """Open a real connection, run trivial queries and confirm pgvector is installed.

    Raises DatabaseUnavailableError (503) if Postgres cannot be reached or queried,
    ExtensionMissingError (503) if pgvector is not enabled in this database.
    """
    started = time.perf_counter()
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
            database = (await conn.execute(text("SELECT current_database()"))).scalar_one()
            server_version = (await conn.execute(text("SHOW server_version"))).scalar_one()
            # Bound parameter, never string formatting -> no SQL injection surface.
            pgvector_version = (
                await conn.execute(
                    text("SELECT extversion FROM pg_extension WHERE extname = :name"),
                    {"name": REQUIRED_EXTENSION},
                )
            ).scalar_one_or_none()
    except Exception as exc:
        # A health check must turn *any* connection failure (refused, timeout, bad
        # credentials, driver error) into "unhealthy" rather than a 500.
        logger.warning("Database health check failed: %s: %s", type(exc).__name__, exc)
        raise DatabaseUnavailableError("Database is unreachable.") from exc

    if pgvector_version is None:
        raise ExtensionMissingError(
            f"PostgreSQL extension '{REQUIRED_EXTENSION}' is not installed in this database."
        )

    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    return DatabaseHealthResponse(
        status="ok",
        database=database,
        server_version=server_version,
        pgvector_version=pgvector_version,
        latency_ms=latency_ms,
    )


async def check_grobid(client: GrobidClient | None) -> GrobidHealthResponse:
    """GROBID is optional: "disabled" is a healthy state. Raises GrobidUnavailableError (503)
    when it is enabled but GET /api/isalive does not answer "true"."""
    if client is None:
        return GrobidHealthResponse(status="disabled", latency_ms=None)
    alive, latency_ms = await client.is_alive()
    if not alive:
        raise GrobidUnavailableError(
            "GROBID is enabled but not reachable; extraction falls back to page-based chunks."
        )
    return GrobidHealthResponse(status="ok", latency_ms=latency_ms)


def check_embeddings(holder: EmbeddingProviderHolder) -> EmbeddingHealthResponse:
    """Cheap: never loads or hashes the model. Raises EmbeddingUnavailableError (503) when the
    pinned files are missing or the last load attempt in this process failed."""
    if not holder.loaded:
        if not holder.files_present():
            raise EmbeddingUnavailableError(
                "Embedding model files are not installed (see EMBEDDING_MODEL_DIR); "
                "upload and extraction are not affected."
            )
        if holder.last_error is not None:
            raise EmbeddingUnavailableError(f"Embedding model could not be loaded ({holder.last_error.code}).")
    spec = holder.spec
    return EmbeddingHealthResponse(
        status="ok",
        model=spec.name,
        revision=spec.revision,
        dimension=spec.dimension,
        max_input_tokens=spec.max_input_tokens,
        pooling=spec.pooling,
        embedding_config=spec.config_key,
        loaded=holder.loaded,
    )
