import ipaddress

from fastapi import HTTPException, Request

from backend.db import pool


def client_ip(request: Request) -> str:
    ip = ipaddress.ip_address(request.client.host)
    if ip.version == 6:
        # One IPv6 customer usually controls a whole /64.
        return str(ipaddress.ip_network((ip, 64), strict=False))
    return str(ip)


def hit(key: str, limit: int, minutes: int):
    """Counts one attempt, and raises 429 once a window has more than `limit` of them."""
    with pool.connection() as conn:
        row = conn.execute(
            """
            INSERT INTO rate_limits AS r VALUES (%s, 1, now() + make_interval(mins => %s))
            ON CONFLICT (key) DO UPDATE SET
                count = CASE WHEN r.window_ends <= now() THEN 1 ELSE r.count + 1 END,
                window_ends = CASE WHEN r.window_ends <= now() THEN excluded.window_ends ELSE r.window_ends END
            RETURNING count, ceil(extract(epoch FROM window_ends - now()))::int AS wait
            """,
            (key, minutes),
        ).fetchone()
    if row["count"] > limit:
        raise HTTPException(
            429, "Too many attempts. Try again later.", headers={"Retry-After": str(max(row["wait"], 1))}
        )


def reset(key: str):
    with pool.connection() as conn:
        conn.execute("DELETE FROM rate_limits WHERE key = %s", (key,))
