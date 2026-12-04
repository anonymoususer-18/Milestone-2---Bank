"""Shared, framework-level helpers for NovaHarbor microservices.

This package holds *only* cross-cutting technical concerns (logging, correlation IDs,
error format, JWT verification, HTTP client defaults, event publishing). It holds no
business logic and no data access to another service's data, so service boundaries
stay intact.
"""

from .app_factory import create_app  # noqa: F401
