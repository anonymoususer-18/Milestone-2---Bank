"""api-gateway: single entry point. Routing, JWT validation (via auth-service), rate limiting,
correlation IDs, aggregated health and the demo web UI. Owns no data store."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import time
from collections import OrderedDict, defaultdict, deque
from pathlib import Path

import httpx
from fastapi import Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from bank_common import create_app
from bank_common.errors import error_body
from bank_common.logging import correlation_id_var, user_id_var

log = logging.getLogger("api-gateway")

SERVICES = {
    "auth": os.getenv("AUTH_SERVICE_URL", "http://auth-service:8000"),
    "customer": os.getenv("CUSTOMER_SERVICE_URL", "http://customer-service:8000"),
    "account": os.getenv("ACCOUNT_SERVICE_URL", "http://account-service:8000"),
    "transaction": os.getenv("TRANSACTION_SERVICE_URL", "http://transaction-service:8000"),
    "notification": os.getenv("NOTIFICATION_SERVICE_URL", "http://notification-service:8000"),
    "document": os.getenv("DOCUMENT_SERVICE_URL", "http://document-service:8000"),
    "ai-assistant": os.getenv("AI_SERVICE_URL", "http://ai-assistant-service:8000"),
}

# order matters: first match wins
ROUTES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"^/auth(/|$)"), "auth"),
    (re.compile(r"^/customers(/|$)"), "customer"),
    (re.compile(r"^/accounts/[^/]+/statement/?$"), "transaction"),
    (re.compile(r"^/accounts(/|$)"), "account"),
    (re.compile(r"^/transactions(/|$)"), "transaction"),
    (re.compile(r"^/notifications(/|$)"), "notification"),
    (re.compile(r"^/documents(/|$)"), "document"),
    (re.compile(r"^/ai(/|$)"), "ai-assistant"),
]
PUBLIC = {("POST", "/auth/register"), ("POST", "/auth/login")}
RATE_LIMIT = int(os.getenv("GATEWAY_RATE_LIMIT_PER_MINUTE", "300"))
MAX_BODY_BYTES = 12 * 1024 * 1024
SLOW_PATHS = {"/ai/ingest": httpx.Timeout(300.0, connect=3.0)}  # ingestion embeds whole documents
HOP_HEADERS = {"host", "content-length", "connection", "keep-alive", "transfer-encoding", "upgrade",
               "x-user-id", "x-user-role", "x-internal-api-key"}

client = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=3.0))  # AI calls can take several seconds
auth_client = httpx.AsyncClient(timeout=httpx.Timeout(3.0, connect=2.0))

app = create_app("api-gateway", description="NovaHarbor Bank API gateway")
STATIC_DIR = Path(__file__).parent / "static"
if STATIC_DIR.exists():
    app.mount("/ui", StaticFiles(directory=STATIC_DIR, html=True), name="ui")


# ---------------------------------------------------------------- token validation cache
class TokenCache:
    def __init__(self, ttl: float = 30.0, size: int = 5000):
        self.ttl, self.size, self.data = ttl, size, OrderedDict()

    def get(self, key: str):
        item = self.data.get(key)
        if item and item[0] > time.monotonic():
            return item[1]
        self.data.pop(key, None)
        return None

    def put(self, key: str, value: dict):
        self.data[key] = (time.monotonic() + self.ttl, value)
        self.data.move_to_end(key)
        while len(self.data) > self.size:
            self.data.popitem(last=False)


token_cache = TokenCache()


# ---------------------------------------------------------------- sliding-window rate limiter
class RateLimiter:
    def __init__(self, limit: int, window: float = 60.0):
        self.limit, self.window, self.hits = limit, window, defaultdict(deque)

    def check(self, key: str) -> tuple[bool, int]:
        now, q = time.monotonic(), self.hits[key]
        while q and q[0] <= now - self.window:
            q.popleft()
        if len(q) >= self.limit:
            return False, int(self.window - (now - q[0])) + 1
        q.append(now)
        return True, 0


limiter = RateLimiter(RATE_LIMIT)


def _err(status: int, code: str, message: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse(error_body(status, code, message), status_code=status,
                        headers={"X-Correlation-ID": correlation_id_var.get(), **(headers or {})})


async def _validate(request: Request) -> tuple[dict | None, JSONResponse | None]:
    auth = request.headers.get("authorization", "")
    if not auth.lower().startswith("bearer "):
        return None, _err(401, "UNAUTHORIZED", "Missing bearer token", {"WWW-Authenticate": "Bearer"})
    key = hashlib.sha256(auth.encode()).hexdigest()
    cached = token_cache.get(key)
    if cached:
        return cached, None
    try:
        resp = await auth_client.get(f"{SERVICES['auth']}/auth/validate",
                                     headers={"Authorization": auth, "X-Correlation-ID": correlation_id_var.get()})
    except httpx.HTTPError:
        return None, _err(503, "AUTH_UNAVAILABLE", "Authentication service unavailable")
    if resp.status_code != 200:
        msg = "Invalid or expired token"
        try:
            msg = resp.json()["error"]["message"]
        except Exception:
            pass
        return None, _err(401, "UNAUTHORIZED", msg, {"WWW-Authenticate": "Bearer"})
    claims = resp.json()
    token_cache.put(key, claims)
    return claims, None


# ---------------------------------------------------------------- routes
@app.get("/", include_in_schema=False)
async def root():
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(index)
    return {"service": "api-gateway", "ui": "/ui", "health": "/health/all"}


@app.get("/health/all", tags=["health"])
async def health_all():
    """Aggregated health of every service (used in the demo)."""
    async def one(name: str, url: str):
        try:
            r = await auth_client.get(f"{url}/health", headers={"X-Correlation-ID": correlation_id_var.get()})
            return name, r.json() if r.headers.get("content-type", "").startswith("application/json") else {
                "status": "DOWN"}
        except Exception:
            return name, {"status": "DOWN", "error": "unreachable"}

    results = dict(await asyncio.gather(*(one(n, u) for n, u in SERVICES.items())))
    ok = all(v.get("status") == "UP" for v in results.values())
    return JSONResponse({"status": "UP" if ok else "DEGRADED", "gateway": "UP", "services": results},
                        status_code=200 if ok else 503)


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"], include_in_schema=False)
async def proxy(path: str, request: Request):
    path = "/" + path
    if path.startswith("/internal") or "/internal/" in path:
        return _err(404, "NOT_FOUND", "Not found")
    service = next((svc for rx, svc in ROUTES if rx.match(path)), None)
    if service is None:
        return _err(404, "NOT_FOUND", f"No route for {path}")

    claims = None
    if (request.method, path.rstrip("/")) not in PUBLIC:
        claims, error = await _validate(request)
        if error:
            return error
        user_id_var.set(str(claims["user_id"]))

    client_ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "unknown")
    allowed, retry_after = limiter.check(f"user:{claims['user_id']}" if claims else f"ip:{client_ip}")
    if not allowed:
        log.warning("gateway rate limit exceeded")
        return _err(429, "RATE_LIMITED", "Too many requests, slow down", {"Retry-After": str(retry_after)})

    body = await request.body()
    if len(body) > MAX_BODY_BYTES:
        return _err(413, "PAYLOAD_TOO_LARGE", "Request body too large")

    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}
    headers["X-Correlation-ID"] = correlation_id_var.get()
    headers["X-Forwarded-For"] = client_ip
    if claims:
        headers["X-User-Id"] = str(claims["user_id"])
        headers["X-User-Role"] = str(claims["role"])

    url = f"{SERVICES[service]}{path}"
    try:
        upstream = await client.request(request.method, url, params=request.query_params, content=body,
                                        headers=headers, timeout=SLOW_PATHS.get(path, client.timeout))
    except httpx.TimeoutException:
        log.warning("upstream timeout", extra={"upstream": service})
        return _err(504, "GATEWAY_TIMEOUT", f"{service}-service did not respond in time")
    except httpx.HTTPError:
        log.warning("upstream unavailable", extra={"upstream": service})
        return _err(503, "SERVICE_UNAVAILABLE", f"{service}-service is unavailable")

    resp_headers = {k: v for k, v in upstream.headers.items()
                    if k.lower() not in {"content-length", "transfer-encoding", "connection", "content-encoding"}}
    resp_headers["X-Correlation-ID"] = correlation_id_var.get()
    return Response(content=upstream.content, status_code=upstream.status_code, headers=resp_headers)
