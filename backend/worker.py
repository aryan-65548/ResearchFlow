import logging
import signal
import threading
import time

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
CLEANUP_SECONDS = 3600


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


def extract(data: bytes) -> tuple[int, list[tuple[int, str]]]:
    """Returns the page count and (page, text) chunks. Raises ValueError if the PDF is unusable."""
    try:
        loader = PDFLoader(data, max_pages=MAX_PDF_PAGES)
    except fitz.FileDataError:
        raise ValueError("This PDF is damaged and cannot be read") from None
    splitter = Chunker().splitter
    # Splitting page by page gives every chunk exactly one page to cite.
    return loader.page_count, [
        (page, text) for page, page_text in loader.pages for text in splitter.split_text(page_text)
    ]


def process(job: dict, embedder: Embedder):
    with pool.connection() as conn:
        file = conn.execute("SELECT data FROM paper_files WHERE paper_id = %s", (job["id"],)).fetchone()
    if not file:
        return  # The user deleted the paper after it was claimed.

    page_count, chunks = extract(file["data"])
    embeddings = embedder.embed_texts([text for _, text in chunks])

    with pool.connection() as conn:
        still_ours = conn.execute(
            "UPDATE papers SET status = 'ready', page_count = %s, error = NULL"
            " WHERE id = %s AND claim_id = %s AND status = 'processing'",
            (page_count, job["id"], job["claim_id"]),
        ).rowcount
        if not still_ours:
            return
        conn.execute("DELETE FROM chunks WHERE paper_id = %s", (job["id"],))
        with conn.cursor().copy("COPY chunks (paper_id, ordinal, page, text, embedding) FROM STDIN") as copy:
            for ordinal, ((page, text), embedding) in enumerate(zip(chunks, embeddings, strict=True)):
                copy.write_row((job["id"], ordinal, page, text, str(embedding)))


def _fail(job: dict, error: str, retry: bool):
    with pool.connection() as conn:
        conn.execute(
            "UPDATE papers SET status = %s, error = %s, run_after = now() + make_interval(secs => %s)"
            " WHERE id = %s AND claim_id = %s AND status = 'processing'",
            ("queued" if retry else "failed", error, 30 * job["attempts"], job["id"], job["claim_id"]),
        )


def run_once(embedder: Embedder) -> bool:
    """Processes one paper. Returns False when none is due."""
    job = claim()
    if not job:
        return False
    try:
        process(job, embedder)
    except ValueError as e:
        _fail(job, str(e), retry=False)
    except Exception:
        log.exception("Paper %s failed on attempt %s", job["id"], job["attempts"])
        _fail(job, "Something went wrong while processing this paper", retry=job["attempts"] < MAX_ATTEMPTS)
    return True


def cleanup():
    with pool.connection() as conn:
        conn.execute("DELETE FROM sessions WHERE expires_at < now()")
        conn.execute("DELETE FROM email_codes WHERE expires_at < now()")
        conn.execute("DELETE FROM rate_limits WHERE window_ends < now()")


def main():
    logging.basicConfig(level=logging.INFO)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())

    migrate()
    embedder = Embedder()
    with pool:
        log.info("Worker ready")
        next_cleanup = 0.0
        while not stop.is_set():
            try:
                if time.monotonic() >= next_cleanup:
                    cleanup()
                    next_cleanup = time.monotonic() + CLEANUP_SECONDS
                busy = run_once(embedder)
            except Exception:
                log.exception("Could not reach the database")
                busy = False
            if not busy:
                stop.wait(POLL_SECONDS)


if __name__ == "__main__":
    main()
