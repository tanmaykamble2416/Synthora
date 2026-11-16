"""Seeding helpers for the Day 8 retrieval tests (test database only).

Rows are inserted directly, so each test controls exactly which chunks exist, which papers are
processed and which vectors are stored. Vectors are built with `unit()` (hand-picked directions)
or `fake_vector()` (what FakeEmbeddingProvider would produce for a text).
"""

import hashlib
import math
import uuid
from collections.abc import Sequence

from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Paper, PaperChunk, PaperChunkEmbedding, User, Workspace
from app.models.paper_section import PaperSection
from app.repositories.embedding_repository import input_sha256
from app.services.embedding_provider import BGE_SMALL_EN_V1_5

CONFIG = BGE_SMALL_EN_V1_5.config_key
OTHER_CONFIG = "other-model@0000000:text-v1"
DIMENSION = 384


def unit(*components: float) -> list[float]:
    """A 384-dimension unit vector whose first components are `components` (normalised)."""
    values = [float(c) for c in components] + [0.0] * (DIMENSION - len(components))
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True)) / (
        math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    )


async def make_user(session: AsyncSession, email: str) -> User:
    user = User(email=email, hashed_password="x")
    session.add(user)
    await session.flush()
    return user


async def make_workspace(session: AsyncSession, owner: User, name: str | None = None) -> Workspace:
    workspace = Workspace(owner_id=owner.id, name=name or f"ws-{uuid.uuid4().hex[:8]}")
    session.add(workspace)
    await session.flush()
    return workspace


async def make_paper(
    session: AsyncSession, workspace: Workspace, *, status: str = "processed", title: str | None = None,
    filename: str = "paper.pdf",
) -> Paper:
    paper = Paper(
        workspace_id=workspace.id, original_filename=filename, storage_key=f"papers/{uuid.uuid4()}.pdf",
        sha256=hashlib.sha256(uuid.uuid4().bytes).hexdigest(), file_size_bytes=10, status=status, title=title,
    )
    session.add(paper)
    await session.flush()
    return paper


async def make_section(session: AsyncSession, paper: Paper, heading: str, number: str | None = None) -> PaperSection:
    section = PaperSection(paper_id=paper.id, order_index=0, heading=heading, section_number=number,
                           text=heading, page_start=1, page_end=1)
    session.add(section)
    await session.flush()
    return section


async def make_chunks(
    session: AsyncSession, paper: Paper, texts: Sequence[str], *, section: PaperSection | None = None,
    start_index: int = 0,
) -> list[PaperChunk]:
    chunks = [
        PaperChunk(
            paper_id=paper.id, workspace_id=paper.workspace_id, section_id=section.id if section else None,
            chunk_index=start_index + i, text=text, token_count=max(1, len(text.split())),
            token_count_method="word_proxy", content_type="text", page_start=i + 1, page_end=i + 2,
        )
        for i, text in enumerate(texts)
    ]
    session.add_all(chunks)
    await session.flush()
    return chunks


async def add_embedding(
    session: AsyncSession, chunk: PaperChunk, vector: Sequence[float] | None, *, status: str = "embedded",
    config: str = CONFIG,
) -> None:
    reason = {"embedded": None, "skipped": "too_long", "failed": "model_error"}[status]
    session.add(
        PaperChunkEmbedding(
            chunk_id=chunk.id, embedding_config=config, status=status, reason=reason,
            embedding=list(vector) if status == "embedded" else None,
            input_token_count={"embedded": 5, "skipped": 600, "failed": None}[status],
            input_sha256=input_sha256(chunk.text),
        )
    )
    await session.flush()
