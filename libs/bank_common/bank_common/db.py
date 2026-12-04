"""SQLAlchemy engine/session helpers. Each service points at ITS OWN database via DATABASE_URL."""
from __future__ import annotations

import logging
import os
import time
from collections.abc import Iterator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

log = logging.getLogger("db")


class Base(DeclarativeBase):
    pass


class Database:
    def __init__(self, url: str | None = None):
        self.url = url or os.environ["DATABASE_URL"]
        self.engine: Engine = create_engine(self.url, pool_pre_ping=True, pool_size=5, max_overflow=10)
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False)

    def wait_until_ready(self, attempts: int = 30, delay: float = 2.0) -> None:
        for i in range(1, attempts + 1):
            try:
                with self.engine.connect() as conn:
                    conn.execute(text("SELECT 1"))
                return
            except Exception as exc:  # pragma: no cover - startup timing
                log.warning("database not ready (attempt %s/%s): %s", i, attempts, exc)
                time.sleep(delay)
        raise RuntimeError("database not reachable")

    def create_all(self, base=Base) -> None:
        self.wait_until_ready()
        base.metadata.create_all(self.engine)

    def session(self) -> Iterator[Session]:
        """FastAPI dependency."""
        db = self.SessionLocal()
        try:
            yield db
        finally:
            db.close()

    def ping(self) -> bool:
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False
