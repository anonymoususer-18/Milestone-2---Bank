"""auth-service: registration, login, JWT issue/validation, roles (CUSTOMER, ADMIN). Owns the `users` DB."""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
import secrets
import threading
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, Request
from pydantic import BaseModel, EmailStr, Field, field_validator
from sqlalchemy import DateTime, Integer, String, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, Session, mapped_column

from bank_common import create_app
from bank_common.db import Base, Database
from bank_common.errors import ApiError
from bank_common.events import EventPublisher, make_event, ping_broker
from bank_common.logging import correlation_id_var
from bank_common.security import JWT_ALGORITHM, JWT_ISSUER, CurrentUser, bearer_token, decode_token, get_current_user

log = logging.getLogger("auth-service")
db = Database()
publisher = EventPublisher()
JWT_EXPIRES_MINUTES = int(os.getenv("JWT_EXPIRES_MINUTES", "60"))
PBKDF2_ITERATIONS = 210_000


# ---------------------------------------------------------------- model
class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(50), unique=True, index=True)
    email: Mapped[str | None] = mapped_column(String(255), unique=True, nullable=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(20), default="CUSTOMER")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


# ---------------------------------------------------------------- passwords (PBKDF2-SHA256, stdlib)
def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, iterations, salt_hex, digest_hex = stored.split("$")
        digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), int(iterations))
        return hmac.compare_digest(digest.hex(), digest_hex)
    except ValueError:
        return False


def issue_token(user: User) -> tuple[str, int]:
    now = datetime.now(timezone.utc)
    exp = now + timedelta(minutes=JWT_EXPIRES_MINUTES)
    claims = {"sub": str(user.id), "username": user.username, "role": user.role, "iss": JWT_ISSUER,
              "iat": int(now.timestamp()), "exp": int(exp.timestamp()), "jti": secrets.token_hex(8)}
    return jwt.encode(claims, os.environ["JWT_SECRET"], algorithm=JWT_ALGORITHM), JWT_EXPIRES_MINUTES * 60


# ---------------------------------------------------------------- schemas
class RegisterIn(BaseModel):
    username: str = Field(min_length=3, max_length=50, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=8, max_length=128)
    email: EmailStr | None = None

    @field_validator("password")
    @classmethod
    def strong_enough(cls, v: str) -> str:
        if v.isdigit() or v.isalpha():
            raise ValueError("password must contain letters and digits")
        return v


class LoginIn(BaseModel):
    username: str
    password: str


class UserOut(BaseModel):
    id: int
    username: str
    role: str


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserOut


# ---------------------------------------------------------------- app
app = create_app("auth-service", checks={"database": db.ping},
                 description="Registration, login and JWT issuance for NovaHarbor Bank")


@app.on_event("startup")
def startup() -> None:
    db.create_all()
    _bootstrap_admin()


def _bootstrap_admin() -> None:
    username, password = os.getenv("ADMIN_USERNAME", "admin"), os.getenv("ADMIN_PASSWORD")
    if not password:
        log.warning("ADMIN_PASSWORD not set; no admin user bootstrapped")
        return
    with db.SessionLocal() as s:
        if s.scalar(select(User).where(User.username == username)) is None:
            s.add(User(username=username, password_hash=hash_password(password), role="ADMIN"))
            try:
                s.commit()
                log.info("bootstrapped ADMIN user '%s'", username)
            except IntegrityError:
                s.rollback()


def _publish_async(event: dict) -> None:
    """Login events are informational: publish in the background so login never waits on the broker."""
    def _go():
        try:
            publisher.publish(event)
        except Exception as exc:
            log.warning("could not publish %s: %s", event["event_type"], exc)
    threading.Thread(target=_go, daemon=True).start()


@app.post("/auth/register", response_model=UserOut, status_code=201, tags=["auth"])
def register(body: RegisterIn, s: Session = Depends(db.session)):
    user = User(username=body.username, email=str(body.email) if body.email else None,
                password_hash=hash_password(body.password), role="CUSTOMER")
    s.add(user)
    try:
        s.commit()
    except IntegrityError:
        s.rollback()
        raise ApiError(409, "Username or email already registered", "USER_EXISTS")
    log.info("user registered", extra={"new_user_id": user.id})
    return UserOut(id=user.id, username=user.username, role=user.role)


@app.post("/auth/login", response_model=TokenOut, tags=["auth"])
def login(body: LoginIn, request: Request, s: Session = Depends(db.session)):
    user = s.scalar(select(User).where(User.username == body.username))
    if user is None or not verify_password(body.password, user.password_hash):
        log.info("failed login", extra={"attempted_username": body.username[:50]})
        raise ApiError(401, "Invalid username or password", "INVALID_CREDENTIALS")
    user.last_login_at = datetime.now(timezone.utc)
    s.commit()
    token, expires_in = issue_token(user)
    _publish_async(make_event("user.login", {
        "user_id": user.id, "username": user.username, "role": user.role,
        "client_ip": request.headers.get("X-Forwarded-For", request.client.host if request.client else "-"),
    }, correlation_id_var.get()))
    log.info("login ok", extra={"login_user_id": user.id})
    return TokenOut(access_token=token, expires_in=expires_in,
                    user=UserOut(id=user.id, username=user.username, role=user.role))


@app.get("/auth/validate", tags=["auth"])
def validate(request: Request):
    """Used by the api-gateway to validate every protected request."""
    claims = decode_token(bearer_token(request))
    return {"valid": True, "user_id": int(claims["sub"]), "username": claims.get("username"),
            "role": claims.get("role"), "exp": claims["exp"]}


@app.get("/auth/me", response_model=UserOut, tags=["auth"])
def me(user: CurrentUser = Depends(get_current_user), s: Session = Depends(db.session)):
    row = s.get(User, user.id)
    if row is None:
        raise ApiError(404, "User no longer exists")
    return UserOut(id=row.id, username=row.username, role=row.role)


@app.get("/auth/broker-health", include_in_schema=False)
def broker_health():
    return {"rabbitmq": "up" if ping_broker() else "down"}
