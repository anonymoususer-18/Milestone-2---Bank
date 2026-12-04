"""Synchronous REST calls between services: timeouts, correlation-ID propagation and clean errors."""
from __future__ import annotations

import logging
import os
from typing import Any

import httpx

from .errors import ApiError
from .logging import correlation_id_var

log = logging.getLogger("http")

DEFAULT_TIMEOUT = httpx.Timeout(float(os.getenv("HTTP_TIMEOUT_SECONDS", "5")), connect=2.0)


class ServiceClient:
    """Thin wrapper around httpx for calling another service.

    * adds X-Correlation-ID (and optionally the caller's bearer token or the internal API key)
    * converts timeouts / connection errors into a 503/504 ApiError with a clear message
    * passes downstream 4xx errors through with their structured body
    """

    def __init__(self, name: str, base_url: str, timeout: httpx.Timeout = DEFAULT_TIMEOUT):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout)

    def _headers(self, token: str | None, internal: bool) -> dict[str, str]:
        headers = {"X-Correlation-ID": correlation_id_var.get()}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if internal:
            headers["X-Internal-Api-Key"] = os.getenv("INTERNAL_API_KEY", "")
        return headers

    def request(self, method: str, path: str, *, token: str | None = None, internal: bool = False,
                passthrough_status: tuple[int, ...] = (400, 401, 403, 404, 409, 422), **kwargs: Any) -> httpx.Response:
        try:
            resp = self._client.request(method, path, headers=self._headers(token, internal), **kwargs)
        except httpx.TimeoutException:
            log.warning("timeout calling %s %s %s", self.name, method, path)
            raise ApiError(504, f"{self.name} did not respond in time", "UPSTREAM_TIMEOUT")
        except httpx.HTTPError as exc:
            log.warning("error calling %s %s %s: %s", self.name, method, path, exc)
            raise ApiError(503, f"{self.name} is unavailable", "UPSTREAM_UNAVAILABLE")

        if resp.status_code >= 500:
            log.warning("%s returned %s for %s %s", self.name, resp.status_code, method, path)
            raise ApiError(502, f"{self.name} failed to process the request", "UPSTREAM_ERROR")
        if resp.status_code >= 400 and resp.status_code in passthrough_status:
            err = _extract_error(resp)
            raise ApiError(resp.status_code, err.get("message", f"{self.name} rejected the request"),
                           err.get("code"), err.get("details"))
        return resp

    def get(self, path: str, **kw: Any) -> httpx.Response:
        return self.request("GET", path, **kw)

    def post(self, path: str, **kw: Any) -> httpx.Response:
        return self.request("POST", path, **kw)


def _extract_error(resp: httpx.Response) -> dict:
    try:
        body = resp.json()
        if isinstance(body, dict) and isinstance(body.get("error"), dict):
            return body["error"]
    except ValueError:
        pass
    return {}
