import hashlib
from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from backend.auth import CurrentUser
from backend.config import MAX_PDF_BYTES, MAX_USER_BYTES
from backend.db import pool

router = APIRouter(prefix="/papers", tags=["papers"])

COLUMNS = "id, filename, size_bytes, status, page_count, error, created_at"


class Paper(BaseModel):
    id: UUID
    filename: str
    size_bytes: int
    status: Literal["queued", "processing", "ready", "failed"]
    page_count: int | None
    error: str | None
    created_at: datetime


@router.post("", status_code=202)
async def upload(
    request: Request,
    user: CurrentUser,
    filename: Annotated[str, Query(min_length=1, max_length=255, pattern=r"^[^\x00-\x1f]+$")],
) -> Paper:
    """
    Takes the raw PDF as the request body. Uploading the same file again returns
    the existing paper, and restarts it if it had failed.
    """
    # Read here rather than through a form, so login is checked before any of the body is accepted.
    data = bytearray()
    async for part in request.stream():
        data += part
        if len(data) > MAX_PDF_BYTES:
            raise HTTPException(413, f"PDF is larger than {MAX_PDF_BYTES // 2**20} MB")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(415, "File is not a PDF")
    return await run_in_threadpool(_store, user.id, filename, bytes(data))


def _store(user_id: UUID, filename: str, data: bytes) -> Paper:
    sha256 = hashlib.sha256(data).digest()
    with pool.connection() as conn:
        # Locking the user makes parallel uploads take turns, so they cannot pass the limit together.
        conn.execute("SELECT FROM users WHERE id = %s FOR UPDATE", (user_id,))
        used = conn.execute(
            "SELECT coalesce(sum(size_bytes), 0) AS n FROM papers WHERE user_id = %s AND sha256 <> %s",
            (user_id, sha256),
        ).fetchone()["n"]
        if used + len(data) > MAX_USER_BYTES:
            raise HTTPException(
                413, f"This upload would exceed your {MAX_USER_BYTES // 2**20} MB of storage. Delete a paper first."
            )
        row = conn.execute(
            f"""
            INSERT INTO papers AS p (user_id, sha256, filename, size_bytes) VALUES (%s, %s, %s, %s)
            ON CONFLICT (user_id, sha256) DO UPDATE SET
                status = CASE p.status WHEN 'failed' THEN 'queued' ELSE p.status END,
                attempts = CASE p.status WHEN 'failed' THEN 0 ELSE p.attempts END,
                run_after = CASE p.status WHEN 'failed' THEN now() ELSE p.run_after END,
                error = CASE p.status WHEN 'failed' THEN NULL ELSE p.error END
            RETURNING {COLUMNS}
            """,
            (user_id, sha256, filename, len(data)),
        ).fetchone()
        conn.execute(
            "INSERT INTO paper_files VALUES (%s, %s) ON CONFLICT DO NOTHING", (row["id"], data)
        )
    return Paper(**row)


@router.get("")
def list_papers(user: CurrentUser) -> list[Paper]:
    with pool.connection() as conn:
        rows = conn.execute(
            f"SELECT {COLUMNS} FROM papers WHERE user_id = %s ORDER BY created_at DESC", (user.id,)
        ).fetchall()
    return [Paper(**row) for row in rows]


@router.get("/{paper_id}")
def get_paper(paper_id: UUID, user: CurrentUser) -> Paper:
    with pool.connection() as conn:
        row = conn.execute(
            f"SELECT {COLUMNS} FROM papers WHERE id = %s AND user_id = %s", (paper_id, user.id)
        ).fetchone()
    if not row:
        raise HTTPException(404, "Paper not found")
    return Paper(**row)


@router.get("/{paper_id}/file")
def get_file(paper_id: UUID, user: CurrentUser) -> Response:
    with pool.connection() as conn:
        row = conn.execute(
            "SELECT f.data FROM paper_files f JOIN papers p ON p.id = f.paper_id"
            " WHERE p.id = %s AND p.user_id = %s",
            (paper_id, user.id),
        ).fetchone()
    if not row:
        raise HTTPException(404, "Paper not found")
    return Response(
        row["data"],
        media_type="application/pdf",
        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private"},
    )


@router.delete("/{paper_id}", status_code=204)
def delete_paper(paper_id: UUID, user: CurrentUser):
    with pool.connection() as conn:
        deleted = conn.execute(
            "DELETE FROM papers WHERE id = %s AND user_id = %s", (paper_id, user.id)
        ).rowcount
    if not deleted:
        raise HTTPException(404, "Paper not found")
