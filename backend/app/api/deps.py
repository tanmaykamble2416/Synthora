"""Shared FastAPI dependencies: DB session, settings, paper storage and the authenticated user."""

from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.exceptions import AuthenticationError
from app.core.security import INVALID_TOKEN_MESSAGE, decode_access_token
from app.db.session import get_db_session
from app.models.user import User
from app.repositories.user_repository import UserRepository
from app.services.embedding_provider import EmbeddingProviderHolder
from app.services.grobid_client import GrobidClient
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
