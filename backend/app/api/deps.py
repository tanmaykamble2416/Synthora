"""Shared FastAPI dependencies: DB session, settings, paper storage and the authenticated user."""

import uuid
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.core.exceptions import AuthenticationError
from app.core.security import INVALID_TOKEN_MESSAGE, decode_access_token
from app.db.session import get_db_session
from app.models.user import User
from app.repositories.user_repository import UserRepository
from app.services.embedding_provider import EmbeddingProviderHolder
from app.services.embedding_service import EmbeddingService
from app.services.grobid_client import GrobidClient
from app.services.job_dispatch import JobDispatcher
from app.services.job_service import JobService
from app.services.llm_provider import LLMProvider, build_llm_provider
from app.services.rag_service import RagService
from app.services.retrieval_service import RetrievalService
from app.services.storage_service import StorageService

# auto_error=False: we raise our own AuthenticationError so the error shape is consistent.
# tokenUrl is a literal (not read from settings) so importing this module never reads .env.
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login", auto_error=False)

DbSession = Annotated[AsyncSession, Depends(get_db_session)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


async def get_current_user(
    token: Annotated[str | None, Depends(oauth2_scheme)],
    session: DbSession,
    settings: SettingsDep,
) -> User:
    if not token:
        raise AuthenticationError("Not authenticated.")
    user_id = decode_access_token(token, settings)
    # Re-load on every request: deleted or deactivated users lose access immediately.
    user = await UserRepository(session).get_by_id(user_id)
    if user is None or not user.is_active:
        raise AuthenticationError(INVALID_TOKEN_MESSAGE)
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]


async def get_current_user_id_released(user: CurrentUser, session: DbSession) -> uuid.UUID:
    """For long-running routes: authenticates exactly like CurrentUser (same token checks, same
    inactive/deleted-user rejection), then COMMITS the request session's transaction, so the user
    lookup does not stay 'idle in transaction' holding locks on users for the rest of the request.
    Returns only the user's id (expire_on_commit=False keeps the loaded user readable regardless)."""
    user_id = user.id
    await session.commit()
    return user_id


ReleasedUserId = Annotated[uuid.UUID, Depends(get_current_user_id_released)]


def get_session_factory(request: Request) -> async_sessionmaker[AsyncSession]:
    """The process-wide session factory created in the app lifespan. Services that run their own
    short transactions (the embedding coordinator) take this instead of the request session."""
    return request.app.state.session_factory


SessionFactoryDep = Annotated[async_sessionmaker[AsyncSession], Depends(get_session_factory)]


def get_storage(settings: SettingsDep) -> StorageService:
    return StorageService(settings.paper_storage_root)


StorageDep = Annotated[StorageService, Depends(get_storage)]


def get_grobid_client(settings: SettingsDep) -> GrobidClient | None:
    """None when GROBID_ENABLED=false: extraction then uses the page fallback directly."""
    if not settings.grobid_enabled:
        return None
    return GrobidClient(settings.grobid_url, timeout_seconds=settings.grobid_timeout_seconds)


GrobidDep = Annotated[GrobidClient | None, Depends(get_grobid_client)]


def get_embedding_holder(request: Request) -> EmbeddingProviderHolder:
    """The process-wide holder created in the app lifespan (the model loads on first use)."""
    return request.app.state.embedding_holder


EmbeddingHolderDep = Annotated[EmbeddingProviderHolder, Depends(get_embedding_holder)]


def get_embedding_service(
    settings: SettingsDep, session_factory: SessionFactoryDep, holder: EmbeddingHolderDep
) -> EmbeddingService:
    """Cheap to build per request: it wraps the shared session factory and the process-wide model
    holder (no new holder, no model load). Batch size and attempt limit come from the settings."""
    return EmbeddingService.from_settings(settings, session_factory, holder)


EmbeddingServiceDep = Annotated[EmbeddingService, Depends(get_embedding_service)]


def get_retrieval_service(session_factory: SessionFactoryDep, holder: EmbeddingHolderDep) -> RetrievalService:
    """Search (Day 8): the shared session factory and the process-wide model holder (no new model)."""
    return RetrievalService(session_factory, holder)


RetrievalServiceDep = Annotated[RetrievalService, Depends(get_retrieval_service)]


def get_llm_provider(settings: SettingsDep) -> LLMProvider:
    """RAG (Day 9): the configured LLM provider, built per request. Cheap: it keeps no connection open
    (one HTTP client per generation), and LLM_PROVIDER=disabled (the default) never touches the network."""
    return build_llm_provider(settings)


LLMProviderDep = Annotated[LLMProvider, Depends(get_llm_provider)]


def get_rag_service(
    settings: SettingsDep, retriever: RetrievalServiceDep, llm: LLMProviderDep, holder: EmbeddingHolderDep
) -> RagService:
    """RAG (Day 9): Day 8 retrieval (ownership, filters) + the LLM provider; context budget from the
    settings, tokens counted with the embedding model folder's pinned tokenizer (or the labelled estimate)."""
    return RagService.from_settings(settings, retriever, llm, holder)


RagServiceDep = Annotated[RagService, Depends(get_rag_service)]


def get_job_dispatcher() -> JobDispatcher:
    """Background jobs (Day 10): publishes job messages to the Celery broker (Redis). Imported and
    built lazily: no Celery import at module load, and building it opens no connection (the first
    publish does). Overridden by tests with tests/fake_dispatcher.FakeDispatcher."""
    from app.worker.celery_app import get_celery_app
    from app.worker.dispatcher import CeleryJobDispatcher

    return CeleryJobDispatcher(get_celery_app())


JobDispatcherDep = Annotated[JobDispatcher, Depends(get_job_dispatcher)]


def get_job_service(
    session: DbSession,
    session_factory: SessionFactoryDep,
    settings: SettingsDep,
    dispatcher: JobDispatcherDep,
    embedding_service: EmbeddingServiceDep,
) -> JobService:
    """Background jobs (Day 10): submission and reads on the request session. EmbeddingService is used
    only read-only (status: ownership, the sync-run lock in pg_locks, model files present); it never
    loads the model here."""
    return JobService(session, session_factory, settings, dispatcher, embedding_service)


JobServiceDep = Annotated[JobService, Depends(get_job_service)]
