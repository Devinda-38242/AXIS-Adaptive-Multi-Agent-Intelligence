"""Password, CSRF, and server-session primitives for the HTTP API."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import UTC, datetime, timedelta

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from fastapi import Cookie, Depends, Header, HTTPException, Request, status
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, joinedload

from app.core.config import settings
from app.db.models import AuthSession, User
from app.db.session import get_db

SESSION_COOKIE_NAME = "axis_session"
CSRF_COOKIE_NAME = "axis_csrf"
CSRF_HEADER_NAME = "X-CSRF-Token"

password_hasher = PasswordHasher()
_development_csrf_key = secrets.token_bytes(32)
_dummy_password_hash = password_hasher.hash(secrets.token_urlsafe(32))


def _csrf_key() -> bytes:
    configured = settings.AUTH_CSRF_SECRET.encode("utf-8")
    return configured if configured else _development_csrf_key


def create_csrf_token() -> str:
    nonce = secrets.token_urlsafe(32)
    signature = hmac.new(_csrf_key(), nonce.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{nonce}.{signature}"


def validate_csrf_token(cookie_token: str | None, header_token: str | None) -> bool:
    if not cookie_token or not header_token or not hmac.compare_digest(cookie_token, header_token):
        return False
    try:
        nonce, signature = cookie_token.rsplit(".", 1)
        message = nonce.encode("ascii")
    except (ValueError, UnicodeEncodeError):
        return False
    expected = hmac.new(_csrf_key(), message, hashlib.sha256).hexdigest()
    return hmac.compare_digest(signature, expected)


def require_csrf(
    request: Request,
    csrf_header: str | None = Header(default=None, alias=CSRF_HEADER_NAME),
) -> None:
    if not validate_csrf_token(request.cookies.get(CSRF_COOKIE_NAME), csrf_header):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="The request could not be verified. Refresh and try again.",
        )


def hash_session_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_session(db: Session, user: User) -> tuple[str, datetime]:
    now = datetime.now(UTC)
    expires_at = now + timedelta(hours=settings.AUTH_SESSION_TTL_HOURS)
    raw_token = secrets.token_urlsafe(32)
    db.add(
        AuthSession(
            user_id=user.id,
            token_hash=hash_session_token(raw_token),
            created_at=now,
            expires_at=expires_at,
        )
    )
    db.commit()
    return raw_token, expires_at


def register_user(db: Session, *, email: str, full_name: str, password: str) -> tuple[User, str, datetime]:
    db.execute(delete(AuthSession).where(AuthSession.expires_at <= datetime.now(UTC)))
    user = User(
        email=email,
        full_name=full_name,
        password_hash=password_hasher.hash(password),
    )
    db.add(user)
    try:
        db.flush()
        now = datetime.now(UTC)
        expires_at = now + timedelta(hours=settings.AUTH_SESSION_TTL_HOURS)
        raw_token = secrets.token_urlsafe(32)
        db.add(
            AuthSession(
                user_id=user.id,
                token_hash=hash_session_token(raw_token),
                created_at=now,
                expires_at=expires_at,
            )
        )
        db.commit()
        db.refresh(user)
    except IntegrityError:
        db.rollback()
        raise
    return user, raw_token, expires_at


def authenticate_user(db: Session, *, email: str, password: str) -> User | None:
    user = db.scalar(select(User).where(User.email == email))
    encoded = user.password_hash if user else _dummy_password_hash
    try:
        verified = password_hasher.verify(encoded, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return None
    if not user or not verified:
        return None
    if password_hasher.check_needs_rehash(user.password_hash):
        user.password_hash = password_hasher.hash(password)
        db.commit()
    return user


def get_current_user(
    session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    db: Session = Depends(get_db),  # noqa: B008 - FastAPI dependency injection.
) -> User:
    if not session_token:
        raise HTTPException(status_code=401, detail="Authentication required.")
    session = db.scalar(
        select(AuthSession)
        .options(joinedload(AuthSession.user))
        .where(AuthSession.token_hash == hash_session_token(session_token))
    )
    if session is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    expires_at = session.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    if expires_at <= datetime.now(UTC):
        db.delete(session)
        db.commit()
        raise HTTPException(status_code=401, detail="Authentication required.")
    return session.user


def revoke_session(db: Session, raw_token: str | None) -> None:
    if raw_token:
        db.execute(delete(AuthSession).where(AuthSession.token_hash == hash_session_token(raw_token)))
        db.commit()
