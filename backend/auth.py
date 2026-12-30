import hashlib
import hmac
import secrets
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal
from uuid import UUID

import jwt
from fastapi import APIRouter, BackgroundTasks, Cookie, Depends, HTTPException, Request, Response
from pydantic import AfterValidator, BaseModel, Field

from backend import mail, ratelimit
from backend.config import ACCESS_MINUTES, COOKIE_SECURE, JWT_SECRET, SESSION_DAYS
from backend.db import pool

if len(JWT_SECRET) < 32:
    raise RuntimeError("Set JWT_SECRET to at least 32 random characters. See .env.example.")

router = APIRouter(prefix="/auth", tags=["auth"])

ACCESS, REFRESH = "access", "refresh"
CODE_MINUTES = 15
CODE_ATTEMPTS = 5
# Two tabs can refresh with the same token at once. A later reuse means the token was copied.
REUSE_GRACE_SECONDS = 30

Purpose = Literal["verify", "reset"]
Email = Annotated[
    str,
    Field(max_length=254, pattern=r"^[A-Za-z0-9._%+'-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"),
    AfterValidator(str.lower),
]
Password = Annotated[str, Field(min_length=10, max_length=128)]
Code = Annotated[str, Field(pattern=r"^[0-9]{8}$")]


class EmailOnly(BaseModel):
    email: Email


class Credentials(EmailOnly):
    password: Password


class CredentialsWithCode(Credentials):
    code: Code


class User(BaseModel):
    id: UUID
    email: str


class Message(BaseModel):
    detail: str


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


def _find_user(email: str) -> dict | None:
    with pool.connection() as conn:
        return conn.execute("SELECT * FROM users WHERE email = %s", (email,)).fetchone()


def _check_password(email: str, password: str) -> dict | None:
    user = _find_user(email)
    valid = verify_password(password, user["password_hash"] if user else _DUMMY_HASH)
    return user if user and valid else None


# Sessions


def _hash_token(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


def _set_cookie(response: Response, name: str, value: str, max_age: timedelta):
    response.set_cookie(
        name, value, max_age=int(max_age.total_seconds()), path="/auth" if name == REFRESH else "/",
        httponly=True, secure=COOKIE_SECURE, samesite="lax",
    )


def _set_access(response: Response, user: User):
    lifetime = timedelta(minutes=ACCESS_MINUTES)
    claims = {"sub": str(user.id), "email": user.email, "exp": datetime.now(UTC) + lifetime}
    _set_cookie(response, ACCESS, jwt.encode(claims, JWT_SECRET, algorithm="HS256"), lifetime)


def _clear_cookies(response: Response):
    for name in (ACCESS, REFRESH):
        _set_cookie(response, name, "", timedelta(0))


def _start_session(conn, user: User, response: Response):
    token = secrets.token_urlsafe(32)
    conn.execute(
        "INSERT INTO sessions (user_id, token_hash, expires_at) VALUES (%s, %s, now() + make_interval(days => %s))",
        (user.id, _hash_token(token), SESSION_DAYS),
    )
    _set_cookie(response, REFRESH, token, timedelta(days=SESSION_DAYS))
    _set_access(response, user)


def current_user(access: Annotated[str | None, Cookie()] = None) -> User:
    try:
        claims = jwt.decode(access or "", JWT_SECRET, algorithms=["HS256"], options={"require": ["exp", "sub"]})
    except jwt.InvalidTokenError:
        raise HTTPException(401, "Not logged in") from None
    return User(id=claims["sub"], email=claims["email"])


CurrentUser = Annotated[User, Depends(current_user)]


# Email codes


def _hash_code(user_id: UUID, purpose: Purpose, code: str) -> bytes:
    # Keyed, because an 8-digit code is quick to guess from a plain hash.
    return hmac.digest(JWT_SECRET.encode(), f"{purpose}:{user_id}:{code}".encode(), "sha256")


def _send_code(email: str, purpose: Purpose):
    """Runs after the response is sent, so timing does not reveal which emails exist."""
    user = _find_user(email)
    if not user:
        return
    if purpose == "verify" and user["verified_at"]:
        mail.send(
            email, "You already have a ResearchFlow account",
            "Someone tried to register with this email, but it already has an account.\n\n"
            "If this was you, log in or reset your password. Otherwise, ignore this email.",
        )
        return
    code = f"{secrets.randbelow(10**8):08d}"
    with pool.connection() as conn:
        conn.execute(
            "INSERT INTO email_codes (user_id, purpose, code_hash, expires_at)"
            " VALUES (%s, %s, %s, now() + make_interval(mins => %s))"
            " ON CONFLICT (user_id, purpose) DO UPDATE SET"
            " code_hash = excluded.code_hash, expires_at = excluded.expires_at, attempts = 0",
            (user["id"], purpose, _hash_code(user["id"], purpose, code), CODE_MINUTES),
        )
    action = "verify your email" if purpose == "verify" else "reset your password"
    mail.send(
        email, f"Your ResearchFlow code to {action}",
        f"Your code to {action} is {code}\n\nIt expires in {CODE_MINUTES} minutes."
        " If you did not ask for it, ignore this email.",
    )


def _use_code(conn, user_id: UUID, purpose: Purpose, code: str) -> bool:
    """Returns False rather than raising, so the caller's transaction commits the attempt count."""
    row = conn.execute(
        "UPDATE email_codes SET attempts = attempts + 1"
        " WHERE user_id = %s AND purpose = %s AND attempts < %s AND expires_at > now() RETURNING code_hash",
        (user_id, purpose, CODE_ATTEMPTS),
    ).fetchone()
    if not row or not hmac.compare_digest(row["code_hash"], _hash_code(user_id, purpose, code)):
        return False
    conn.execute("DELETE FROM email_codes WHERE user_id = %s AND purpose = %s", (user_id, purpose))
    return True


def _limit_mail(request: Request, email: str):
    ratelimit.hit(f"mail:ip:{ratelimit.client_ip(request)}", limit=20, minutes=60)
    ratelimit.hit(f"mail:email:{email}", limit=5, minutes=60)


def _limit_guesses(request: Request, email: str):
    ratelimit.hit(f"guess:ip:{ratelimit.client_ip(request)}", limit=50, minutes=15)
    ratelimit.hit(f"guess:email:{email}", limit=10, minutes=15)


# Routes. Those that take an email answer the same way whether or not it has an account.

CHECK_EMAIL = Message(detail="If this email can be used, a message is on its way.")
BAD_CODE = "Wrong or expired code"


@router.post("/register", status_code=202)
def register(body: Credentials, request: Request, tasks: BackgroundTasks) -> Message:
    _limit_mail(request, body.email)
    password_hash = hash_password(body.password)
    with pool.connection() as conn:
        # Registering again replaces the password only while nobody has proved they own the email.
        conn.execute(
            "INSERT INTO users AS u (email, password_hash) VALUES (%s, %s)"
            " ON CONFLICT (email) DO UPDATE SET password_hash = excluded.password_hash"
            " WHERE u.verified_at IS NULL",
            (body.email, password_hash),
        )
    tasks.add_task(_send_code, body.email, "verify")
    return CHECK_EMAIL


@router.post("/resend-code", status_code=202)
def resend_code(body: EmailOnly, request: Request, tasks: BackgroundTasks) -> Message:
    _limit_mail(request, body.email)
    tasks.add_task(_send_code, body.email, "verify")
    return CHECK_EMAIL


@router.post("/verify-email")
def verify_email(body: CredentialsWithCode, request: Request, response: Response) -> User:
    """
    Verifies the email and logs in. The password is required so that someone who registered
    another person's email cannot have the real owner activate the account for them.
    """
    _limit_guesses(request, body.email)
    row = _check_password(body.email, body.password)
    if not row:
        raise HTTPException(400, BAD_CODE)
    user = User(id=row["id"], email=row["email"])
    with pool.connection() as conn:
        # The password is matched again here in case another registration replaced it meanwhile.
        verified = _use_code(conn, user.id, "verify", body.code) and conn.execute(
            "UPDATE users SET verified_at = now() WHERE id = %s AND password_hash = %s",
            (user.id, row["password_hash"]),
        ).rowcount
        if verified:
            _start_session(conn, user, response)
    if not verified:
        raise HTTPException(400, BAD_CODE)
    ratelimit.reset(f"guess:email:{body.email}")
    return user


@router.post("/login")
def login(body: Credentials, request: Request, response: Response) -> User:
    _limit_guesses(request, body.email)
    row = _check_password(body.email, body.password)
    if not row:
        raise HTTPException(401, "Wrong email or password")
    if not row["verified_at"]:
        raise HTTPException(403, "Verify your email first")
    ratelimit.reset(f"guess:email:{body.email}")
    user = User(id=row["id"], email=row["email"])
    with pool.connection() as conn:
        _start_session(conn, user, response)
    return user


@router.post("/refresh")
def refresh(response: Response, refresh: Annotated[str | None, Cookie()] = None) -> User:
    """Swaps the refresh token for a new one and issues a new access token."""
    old = _hash_token(refresh or "")
    token = secrets.token_urlsafe(32)
    with pool.connection() as conn:
        row = conn.execute(
            "UPDATE sessions s SET token_hash = %s, previous_hash = token_hash, rotated_at = now(),"
            " expires_at = now() + make_interval(days => %s)"
            " FROM users u WHERE u.id = s.user_id AND token_hash = %s AND expires_at > now()"
            " RETURNING u.id, u.email",
            (_hash_token(token), SESSION_DAYS, old),
        ).fetchone()
        if row:
            _set_cookie(response, REFRESH, token, timedelta(days=SESSION_DAYS))
        else:
            row = conn.execute(
                "SELECT u.id, u.email FROM sessions s JOIN users u ON u.id = s.user_id"
                " WHERE previous_hash = %s AND rotated_at > now() - make_interval(secs => %s)",
                (old, REUSE_GRACE_SECONDS),
            ).fetchone()
            if not row:
                conn.execute("DELETE FROM sessions WHERE previous_hash = %s", (old,))
    if not row:
        raise HTTPException(401, "Not logged in")
    user = User(**row)
    _set_access(response, user)
    return user


@router.post("/logout", status_code=204)
def logout(response: Response, refresh: Annotated[str | None, Cookie()] = None):
    if refresh:
        token_hash = _hash_token(refresh)
        with pool.connection() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = %s OR previous_hash = %s", (token_hash, token_hash))
    _clear_cookies(response)


@router.post("/forgot-password", status_code=202)
def forgot_password(body: EmailOnly, request: Request, tasks: BackgroundTasks) -> Message:
    _limit_mail(request, body.email)
    tasks.add_task(_send_code, body.email, "reset")
    return CHECK_EMAIL


@router.post("/reset-password", status_code=204)
def reset_password(body: CredentialsWithCode, request: Request, response: Response):
    """Sets a new password and logs out every device."""
    _limit_guesses(request, body.email)
    password_hash = hash_password(body.password)
    user = _find_user(body.email)
    with pool.connection() as conn:
        done = user and _use_code(conn, user["id"], "reset", body.code)
        if done:
            # Receiving the code also proves ownership of the email.
            conn.execute(
                "UPDATE users SET password_hash = %s, verified_at = coalesce(verified_at, now()) WHERE id = %s",
                (password_hash, user["id"]),
            )
            conn.execute("DELETE FROM sessions WHERE user_id = %s", (user["id"],))
    if not done:
        raise HTTPException(400, BAD_CODE)
    ratelimit.reset(f"guess:email:{body.email}")
    _clear_cookies(response)


@router.get("/me")
def me(user: CurrentUser) -> User:
    return user
