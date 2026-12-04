"""Build a FastAPI app with the platform defaults every service needs."""
from __future__ import annotations

from collections.abc import Callable

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from .errors import install_error_handlers
from .logging import configure_logging
from .middleware import CorrelationIdMiddleware


def create_app(service_name: str, version: str = "1.0.0",
               checks: dict[str, Callable[[], bool]] | None = None, **kwargs) -> FastAPI:
    """checks: name -> callable returning True when the dependency is healthy (used by /health)."""
    configure_logging(service_name)
    app = FastAPI(title=service_name, version=version, **kwargs)
    app.add_middleware(CorrelationIdMiddleware)
    install_error_handlers(app)
    health_checks = checks or {}

    @app.get("/health", tags=["health"])
    def health():
        results = {}
        for name, fn in health_checks.items():
            try:
                results[name] = "up" if fn() else "down"
            except Exception:
                results[name] = "down"
        ok = all(v == "up" for v in results.values())
        body = {"service": service_name, "status": "UP" if ok else "DOWN", "version": version, "checks": results}
        return JSONResponse(body, status_code=200 if ok else 503)

    return app
