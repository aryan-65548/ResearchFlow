import hashlib
import hmac
import secrets
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Cookie, Depends, HTTPException, Response
from pydantic import AfterValidator, BaseModel, Field

from backend.config import COOKIE_SECURE, SESSION_DAYS
from backend.db import pool

router = APIRouter(prefix="/auth", tags=["auth"])

COOKIE = "session"


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    return f"{salt.hex()}${_scrypt(password, salt).hex()}"


def verify_password(password: str, stored: str) -> bool:
    salt, digest = (bytes.fromhex(part) for part in stored.split("$"))
    return hmac.compare_digest(_scrypt(password, salt), digest)


def _scrypt(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=5)


# Checked when the email is unknown, so response time does not reveal which emails exist.
_DUMMY_HASH = hash_password(secrets.token_hex())


def _hash_token(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


class Credentials(BaseModel):
    email: Annotated[
        str,
        Field(max_length=254, pattern=r"^[^@\s\x00-\x1f]+@[^@\s\x00-\x1f]+\.[^@\s\x00-\x1f]+$"),
        AfterValidator(str.lower),
    ]
    password: Annotated[str, Field(min_length=10, max_length=128)]


class User(BaseModel):
    id: UUID
    email: str


def _start_session(conn, user_id: UUID, response: Response):
    token = secrets.token_urlsafe(32)
    conn.execute("DELETE FROM sessions WHERE expires_at < now()")
    conn.execute(
        "INSERT INTO sessions VALUES (%s, %s, now() + make_interval(days => %s))",
        (_hash_token(token), user_id, SESSION_DAYS),
    )
    response.set_cookie(
        COOKIE, token, max_age=SESSION_DAYS * 86400, httponly=True, secure=COOKIE_SECURE, samesite="lax"
    )


def current_user(session: Annotated[str | None, Cookie()] = None) -> User:
    if session:
        with pool.connection() as conn:
            row = conn.execute(
                "SELECT u.id, u.email FROM sessions s JOIN users u ON u.id = s.user_id"
                " WHERE s.token_hash = %s AND s.expires_at > now()",
                (_hash_token(session),),
            ).fetchone()
        if row:
            return User(**row)
    raise HTTPException(401, "Not logged in")


CurrentUser = Annotated[User, Depends(current_user)]
