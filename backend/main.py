from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend import auth, papers
from backend.db import migrate, pool


@asynccontextmanager
async def lifespan(app: FastAPI):
    migrate()
    pool.open(wait=True)
    yield
    pool.close()


app = FastAPI(title="ResearchFlow", lifespan=lifespan)
app.include_router(auth.router)
app.include_router(papers.router)


@app.get("/health")
def health():
    with pool.connection() as conn:
        conn.execute("SELECT 1")
    return {"status": "ok"}
