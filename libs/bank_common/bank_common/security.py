"""JWT verification and role checks used by every protected service.

The gateway validates tokens with auth-service; each service ALSO verifies the
signature locally (defence in depth: a request that bypasses the gateway on the
internal network still needs a valid token).
"""
from __future__ import annotations

import hmac
import os
from dataclasses import dataclass

import jwt
from fastapi import Depends, Header, Request

from .errors import ApiError
from .logging import user_id_var

JWT_ALGORITHM = "HS256"
JWT_ISSUER = "novaharbor-auth"


def _secret() -> str:
    secret = os.getenv("JWT_SECRET", "")
    if len(secret) < 16:
        raise RuntimeError("JWT_SECRET is missing or too short (min 16 chars)")
    return secret


@dataclass(frozen=True)
class CurrentUser:
    id: int
    username: str
    role: str
    token: str

    @property
    def is_admin(self) -> bool:
        return self.role == "ADMIN"


def decode_token(token: str) -> dict:
    try:
        return jwt.decode(token, _secret(), algorithms=[JWT_ALGORITHM], issuer=JWT_ISSUER,
                          options={"require": ["exp", "sub", "iss"]})
    except jwt.ExpiredSignatureError:
        raise ApiError(401, "Token has expired", "TOKEN_EXPIRED")
    except jwt.InvalidTokenError:
        raise ApiError(401, "Invalid token", "INVALID_TOKEN")


def bearer_token(request: Request) -> str:
    auth = request.headers.get("Authorization", "")
    if not auth.lower().startswith("bearer "):
        raise ApiError(401, "Missing bearer token", "UNAUTHORIZED", headers={"WWW-Authenticate": "Bearer"})
    return auth.split(" ", 1)[1].strip()


def get_current_user(request: Request) -> CurrentUser:
    token = bearer_token(request)
    claims = decode_token(token)
    user = CurrentUser(id=int(claims["sub"]), username=claims.get("username", ""), role=claims.get("role", "CUSTOMER"),
                       token=token)
    user_id_var.set(str(user.id))
    return user


def require_admin(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    if not user.is_admin:
        raise ApiError(403, "ADMIN role required", "FORBIDDEN")
    return user


def require_internal(x_internal_api_key: str | None = Header(default=None)) -> None:
    """Service-to-service endpoints (/internal/*) are not routed by the gateway and need a shared key."""
    expected = os.getenv("INTERNAL_API_KEY", "")
    if not expected or not x_internal_api_key or not hmac.compare_digest(expected, x_internal_api_key):
        raise ApiError(401, "Internal endpoint: invalid service credentials", "UNAUTHORIZED")
