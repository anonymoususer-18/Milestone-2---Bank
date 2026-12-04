"""notification-service: consumes bank events (transfer completed, login, ...) and records notifications.

* Durable queue `notification-service.events` bound to the `bank.events` topic exchange:
  events published while this service is down wait in RabbitMQ and are processed on restart.
* Consumption is idempotent: (event_id, user_id) is UNIQUE, so a redelivered event is ignored.
* Failed messages go to the dead-letter queue `notification-service.events.dlq`.
"""
from __future__ import annotations

import logging
from datetime import datetime

from fastapi import Depends, Query
from pydantic import BaseModel
from sqlalchemy import JSON, DateTime, Integer, String, UniqueConstraint, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, Session, mapped_column

from bank_common import create_app
from bank_common.db import Base, Database
from bank_common.events import ping_broker, start_consumer
from bank_common.logging import correlation_id_var
from bank_common.security import CurrentUser, get_current_user, require_admin

log = logging.getLogger("notification-service")
db = Database()
QUEUE = "notification-service.events"
ROUTING_KEYS = ["transfer.completed", "deposit.completed", "withdrawal.completed", "user.login"]


class Notification(Base):
    __tablename__ = "notifications"
    __table_args__ = (UniqueConstraint("event_id", "user_id", name="uq_event_user"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    event_id: Mapped[str] = mapped_column(String(36), index=True)
    event_type: Mapped[str] = mapped_column(String(50))
    user_id: Mapped[int] = mapped_column(Integer, index=True)
    channel: Mapped[str] = mapped_column(String(20), default="IN_APP")
    message: Mapped[str] = mapped_column(String(300))
    payload: Mapped[dict] = mapped_column(JSON)
    correlation_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class NotificationOut(BaseModel):
    id: int
    event_id: str
    event_type: str
    user_id: int
    channel: str
    message: str
    correlation_id: str | None
    created_at: datetime

    model_config = {"from_attributes": True}


def build_notifications(event: dict) -> list[tuple[int, str]]:
    """Map one event to (user_id, message) pairs. Pure function: unit-testable."""
    p, et = event.get("payload", {}), event.get("event_type")
    if et == "transfer.completed":
        out = []
        if p.get("from_user_id"):
            out.append((p["from_user_id"], f"{p['currency']} {p['amount']} was transferred from your account "
                                           f"{p['from_account']} to {p['to_account']}."))
        if p.get("to_user_id"):
            out.append((p["to_user_id"], f"{p['currency']} {p['amount']} was credited to your account "
                                         f"{p['to_account']} from {p['from_account']}."))
        return out
    if et == "deposit.completed":
        return [(p["to_user_id"], f"{p['currency']} {p['amount']} was deposited into your account {p['to_account']}.")]
    if et == "withdrawal.completed":
        return [(p["from_user_id"], f"{p['currency']} {p['amount']} was withdrawn from your account "
                                    f"{p['from_account']}.")]
    if et == "user.login":
        return [(p["user_id"], "New sign-in to your NovaHarbor account. If this was not you, contact the bank.")]
    return []


def handle_event(event: dict) -> None:
    cid = event.get("correlation_id", "-")
    token = correlation_id_var.set(cid)  # keep the originating request's correlation ID in our logs
    try:
        with db.SessionLocal() as s:
            for user_id, message in build_notifications(event):
                s.add(Notification(event_id=event["event_id"], event_type=event["event_type"], user_id=user_id,
                                   channel="IN_APP", message=message[:300], payload=event.get("payload", {}),
                                   correlation_id=cid))
                try:
                    s.commit()
                    log.info("notification recorded", extra={"event_type": event["event_type"],
                                                             "event_id": event["event_id"], "for_user": user_id})
                except IntegrityError:
                    s.rollback()
                    log.info("duplicate event ignored", extra={"event_id": event["event_id"]})
    finally:
        correlation_id_var.reset(token)


app = create_app("notification-service", checks={"database": db.ping, "rabbitmq": ping_broker},
                 description="Event-driven customer notifications")


@app.on_event("startup")
def startup() -> None:
    db.create_all()
    start_consumer(QUEUE, ROUTING_KEYS, handle_event)


@app.get("/notifications", response_model=list[NotificationOut], tags=["notifications"])
def my_notifications(event_type: str | None = None, limit: int = Query(50, ge=1, le=200),
                     user: CurrentUser = Depends(get_current_user), s: Session = Depends(db.session)):
    stmt = select(Notification).where(Notification.user_id == user.id)
    if event_type:
        stmt = stmt.where(Notification.event_type == event_type)
    return list(s.scalars(stmt.order_by(Notification.id.desc()).limit(limit)))


@app.get("/notifications/all", response_model=list[NotificationOut], tags=["admin"])
def all_notifications(limit: int = Query(100, ge=1, le=500), _: CurrentUser = Depends(require_admin),
                      s: Session = Depends(db.session)):
    return list(s.scalars(select(Notification).order_by(Notification.id.desc()).limit(limit)))
