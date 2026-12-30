import logging
import signal
import threading

import fitz

from backend.config import MAX_PDF_PAGES
from backend.db import migrate, pool
from core.chunker import Chunker
from core.embedder import Embedder
from core.pdf_loader import PDFLoader

log = logging.getLogger("worker")

MAX_ATTEMPTS = 3
CLAIM_MINUTES = 15
POLL_SECONDS = 1


def claim() -> dict | None:
    """Takes the next due paper, including one whose worker died while processing it."""
    with pool.connection() as conn:
        conn.execute(
            "UPDATE papers SET status = 'failed', error = 'Processing stopped unexpectedly'"
            " WHERE status = 'processing' AND run_after <= now() AND attempts >= %s",
            (MAX_ATTEMPTS,),
        )
        return conn.execute(
            """
            UPDATE papers SET status = 'processing', attempts = attempts + 1,
                claim_id = gen_random_uuid(), run_after = now() + make_interval(mins => %s)
            WHERE id = (
                SELECT id FROM papers
                WHERE status IN ('queued', 'processing') AND run_after <= now()
                ORDER BY run_after LIMIT 1 FOR UPDATE SKIP LOCKED
            )
            RETURNING id, claim_id, attempts
            """,
            (CLAIM_MINUTES,),
        ).fetchone()
