from pathlib import Path

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from backend.config import DATABASE_URL

MIGRATIONS = Path(__file__).parent / "migrations"

# Leaving a `with pool.connection()` block commits, or rolls back on an exception.
pool = ConnectionPool(DATABASE_URL, open=False, kwargs={"row_factory": dict_row})


def migrate():
    """Applies new migrations in filename order. Safe to run from several processes at once."""
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("SELECT pg_advisory_xact_lock(727001)")
        conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations (name text PRIMARY KEY)")
        applied = {name for (name,) in conn.execute("SELECT name FROM schema_migrations")}
        for path in sorted(MIGRATIONS.glob("*.sql")):
            if path.name not in applied:
                conn.execute(path.read_text())
                conn.execute("INSERT INTO schema_migrations VALUES (%s)", (path.name,))


if __name__ == "__main__":
    migrate()
