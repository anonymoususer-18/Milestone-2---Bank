"""Correlation-ID middleware: accept or create X-Correlation-ID, log each request, echo it back."""
from __future__ import annotations

import logging
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from .logging import correlation_id_var, user_id_var

HEADER = "X-Correlation-ID"
log = logging.getLogger("request")


class CorrelationIdMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        cid = request.headers.get(HEADER) or str(uuid.uuid4())
        # never trust a huge or weird header value
        cid = cid.strip()[:64] or str(uuid.uuid4())
        token = correlation_id_var.set(cid)
        utoken = user_id_var.set("-")
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers[HEADER] = cid
            return response
        finally:
            if request.url.path != "/health":
                log.info("%s %s -> %s", request.method, request.url.path, status,
                         extra={"http_method": request.method, "path": request.url.path, "status": status,
                                "duration_ms": round((time.perf_counter() - start) * 1000, 1)})
            correlation_id_var.reset(token)
            user_id_var.reset(utoken)
