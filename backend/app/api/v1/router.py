"""Aggregates every v1 endpoint module. New feature routers are included here."""

from fastapi import APIRouter

from app.api.v1.endpoints import (
    auth,
    embeddings,
    extraction,
    health,
    jobs,
    papers,
    rag,
    search,
    structure,
    users,
    workspaces,
)

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(auth.router)
api_router.include_router(users.router)
api_router.include_router(workspaces.router)
api_router.include_router(papers.router)
api_router.include_router(extraction.router)
api_router.include_router(structure.router)
api_router.include_router(embeddings.router)
api_router.include_router(search.router)
api_router.include_router(rag.router)
api_router.include_router(jobs.router)
