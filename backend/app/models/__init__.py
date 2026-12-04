"""Importing this package registers every model on Base.metadata (needed by Alembic)."""

from app.models.paper import Paper
from app.models.paper_chunk import PaperChunk
from app.models.paper_chunk_embedding import PaperChunkEmbedding
from app.models.paper_page import PaperPage
from app.models.paper_reference import PaperReference
from app.models.paper_section import PaperSection
from app.models.processing_job import ProcessingJob
from app.models.user import User
from app.models.workspace import Workspace

__all__ = [
    "Paper",
    "PaperChunk",
    "PaperChunkEmbedding",
    "PaperPage",
    "PaperReference",
    "PaperSection",
    "ProcessingJob",
    "User",
    "Workspace",
]
