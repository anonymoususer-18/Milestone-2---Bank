"""transaction-service: deposit, withdraw, transfer, statement. Owns the `transactions` DB.

Idempotency
-----------
Every money movement carries a `request_id` (mandatory for transfers). The
`transactions.request_id` column is UNIQUE, and the id of the transaction row is used
as the `op_id` for account-service's idempotent `/internal/postings`. So:
  * replaying a completed request returns the original result (no double debit);
  * a crash/timeout after posting but before completion is healed by replaying the
    same request_id: account-service returns the stored result and nothing is re-applied.

Events (transactional outbox)
-----------------------------
Completion writes the ledger entries, the COMPLETED status and an `outbox` row in ONE
DB transaction. A background thread publishes outbox rows to RabbitMQ. The transfer
API never waits for notification-service, and events are not lost if the broker is down.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import uuid
from datetime import date, datetime, time as dtime, timedelta, timezone
from decimal import Decimal
from typing import Annotated

from fastapi import Depends, Query, Response
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import JSON, DateTime, ForeignKey, Integer, Numeric, String, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, Session, mapped_column

from bank_common import create_app
from bank_common.db import Base, Database
from bank_common.errors import ApiError
from bank_common.events import EventPublisher, make_event, ping_broker
from bank_common.http import ServiceClient
from bank_common.logging import correlation_id_var
from bank_common.security import CurrentUser, get_current_user, require_internal

log = logging.getLogger("transaction-service")
db = Database()
accounts = ServiceClient("account-service", os.getenv("ACCOUNT_SERVICE_URL", "http://account-service:8000"))
publisher = EventPublisher()
MAX_AMOUNT = Decimal(os.getenv("MAX_TRANSACTION_AMOUNT", "1000000"))


# ---------------------------------------------------------------- model
class Transaction(Base):
    __tablename__ = "transactions"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    request_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    request_hash: Mapped[str] = mapped_column(String(64))
    user_id: Mapped[int] = mapped_column(Integer, index=True)
    type: Mapped[str] = mapped_column(String(12))  # DEPOSIT | WITHDRAWAL | TRANSFER
    from_account_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    to_account_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    amount: Mapped[Decimal] = mapped_column(Numeric(14, 2))
    currency: Mapped[str] = mapped_column(String(3), default="INR")
    description: Mapped[str | None] = mapped_column(String(140), nullable=True)
    status: Mapped[str] = mapped_column(String(10), default="PENDING")  # PENDING | COMPLETED | FAILED
    failure_reason: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class LedgerEntry(Base):
    __tablename__ = "ledger_entries"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    transaction_id: Mapped[str] = mapped_column(String(36), ForeignKey("transactions.id"), index=True)
    account_id: Mapped[int] = mapped_column(Integer, index=True)
    entry_type: Mapped[str] = mapped_column(String(6))  # DEBIT | CREDIT
    amount: Mapped[Decimal] = mapped_column(Numeric(14, 2))
    balance_after: Mapped[Decimal] = mapped_column(Numeric(14, 2))
    counterparty: Mapped[str | None] = mapped_column(String(20), nullable=True)
    description: Mapped[str | None] = mapped_column(String(140), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)


class Outbox(Base):
    __tablename__ = "outbox"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    event_id: Mapped[str] = mapped_column(String(36), unique=True)
    event_type: Mapped[str] = mapped_column(String(50))
    body: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)


# ---------------------------------------------------------------- schemas
Amount = Annotated[Decimal, Field(gt=Decimal("0"), max_digits=14, decimal_places=2)]


class CashIn(BaseModel):
    account_id: int
    amount: Amount
    request_id: str | None = Field(default=None, min_length=8, max_length=64,
                                   description="Optional idempotency key; generated if omitted")
    description: str | None = Field(default=None, max_length=140)


class TransferIn(BaseModel):
    request_id: str = Field(min_length=8, max_length=64, description="Idempotency key (e.g. a UUID)")
    from_account_id: int
    to_account_id: int | None = None
    to_account_number: str | None = Field(default=None, pattern=r"^[0-9]{12}$")
    amount: Amount
    description: str | None = Field(default=None, max_length=140)

    @model_validator(mode="after")
    def one_destination(self):
        if (self.to_account_id is None) == (self.to_account_number is None):
            raise ValueError("provide exactly one of to_account_id or to_account_number")
        return self


class TransactionOut(BaseModel):
    id: str
    request_id: str
    type: str
    status: str
    amount: Decimal
    currency: str
    from_account_id: int | None
    to_account_id: int | None
    description: str | None
    failure_reason: str | None
    created_at: datetime
    completed_at: datetime | None
    balances: dict[str, str] | None = None
    idempotent_replay: bool = False


# ---------------------------------------------------------------- app
app = create_app("transaction-service", checks={"database": db.ping, "rabbitmq": ping_broker},
                 description="Deposits, withdrawals, idempotent transfers and statements")


@app.on_event("startup")
def startup() -> None:
    db.create_all()
    threading.Thread(target=_outbox_loop, name="outbox-publisher", daemon=True).start()


def _hash(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _mask(number: str | None) -> str | None:
    return f"XXXX{number[-4:]}" if number else None


def _to_out(tx: Transaction, balances: dict | None = None, replay: bool = False) -> TransactionOut:
    return TransactionOut(id=tx.id, request_id=tx.request_id, type=tx.type, status=tx.status, amount=tx.amount,
                          currency=tx.currency, from_account_id=tx.from_account_id, to_account_id=tx.to_account_id,
                          description=tx.description, failure_reason=tx.failure_reason, created_at=tx.created_at,
                          completed_at=tx.completed_at, balances=balances, idempotent_replay=replay)


def _owned_account(account_id: int, user: CurrentUser) -> dict:
    """Ownership check is delegated to account-service using the caller's own JWT (403/404 pass through)."""
    return accounts.get(f"/accounts/{account_id}", token=user.token).json()


def _execute(s: Session, user: CurrentUser, *, request_id: str, tx_type: str, amount: Decimal,
             description: str | None, from_acc: dict | None, to_acc: dict | None, request_payload: dict,
             response: Response) -> TransactionOut:
    req_hash = _hash(request_payload)

    # 1) idempotency: same request_id seen before?
    tx = s.scalar(select(Transaction).where(Transaction.request_id == request_id))
    if tx is not None:
        if tx.user_id != user.id or tx.request_hash != req_hash:
            raise ApiError(409, "request_id was already used for a different request", "IDEMPOTENCY_CONFLICT")
        if tx.status == "COMPLETED":
            log.info("idempotent replay", extra={"request_id": request_id, "transaction_id": tx.id})
            response.status_code = 200
            return _to_out(tx, replay=True)
        if tx.status == "FAILED":
            raise ApiError(422, tx.failure_reason or "Transaction failed", "TRANSACTION_FAILED")
        # PENDING -> resume below with the same op_id (safe: postings are idempotent)
    else:
        acc_for_currency = from_acc or to_acc
        tx = Transaction(request_id=request_id, request_hash=req_hash, user_id=user.id, type=tx_type,
                         from_account_id=from_acc["id"] if from_acc else None,
                         to_account_id=to_acc["id"] if to_acc else None,
                         amount=amount, currency=acc_for_currency["currency"], description=description)
        s.add(tx)
        try:
            s.commit()
        except IntegrityError:  # concurrent duplicate request
            s.rollback()
            raise ApiError(409, "A request with this request_id is already being processed", "DUPLICATE_IN_FLIGHT")

    # 2) apply balances atomically in account-service (idempotent on op_id = tx.id)
    postings = []
    if from_acc:
        postings.append({"account_id": from_acc["id"], "amount": str(-amount)})
    if to_acc:
        postings.append({"account_id": to_acc["id"], "amount": str(amount)})
    try:
        result = accounts.post("/internal/postings", internal=True, json={"op_id": tx.id, "postings": postings}).json()
    except ApiError as e:
        if e.status in (404, 422):  # business rejection, e.g. INSUFFICIENT_FUNDS -> final failure
            tx.status, tx.failure_reason = "FAILED", e.message[:255]
            s.commit()
            log.info("transaction rejected", extra={"transaction_id": tx.id, "reason": e.code})
            raise
        # timeout / unavailable: leave PENDING; client may safely retry with the same request_id
        raise ApiError(503, "Could not complete the transaction right now. Retry with the same request_id; "
                            "it will not be applied twice.", "RETRY_WITH_SAME_REQUEST_ID")

    balances = result["balances"]
    # 3) ledger + status + outbox event in ONE local DB transaction
    now = datetime.now(timezone.utc)
    if from_acc:
        s.add(LedgerEntry(transaction_id=tx.id, account_id=from_acc["id"], entry_type="DEBIT", amount=amount,
                          balance_after=Decimal(balances[str(from_acc["id"])]),
                          counterparty=_mask(to_acc["account_number"]) if to_acc else None,
                          description=description or tx_type.title(), created_at=now))
    if to_acc:
        s.add(LedgerEntry(transaction_id=tx.id, account_id=to_acc["id"], entry_type="CREDIT", amount=amount,
                          balance_after=Decimal(balances[str(to_acc["id"])]),
                          counterparty=_mask(from_acc["account_number"]) if from_acc else None,
                          description=description or tx_type.title(), created_at=now))
    tx.status, tx.completed_at = "COMPLETED", now

    event_type = {"TRANSFER": "transfer.completed", "DEPOSIT": "deposit.completed",
                  "WITHDRAWAL": "withdrawal.completed"}[tx_type]
    payload = {"transaction_id": tx.id, "request_id": tx.request_id, "type": tx_type, "amount": str(amount),
               "currency": tx.currency, "initiated_by_user_id": user.id,
               "from_account": _mask(from_acc["account_number"]) if from_acc else None,
               "from_user_id": from_acc["user_id"] if from_acc else None,
               "to_account": _mask(to_acc["account_number"]) if to_acc else None,
               "to_user_id": to_acc["user_id"] if to_acc else None}
    event = make_event(event_type, payload, correlation_id_var.get())
    s.add(Outbox(event_id=event["event_id"], event_type=event_type, body=event))
    s.commit()
    log.info("transaction completed", extra={"transaction_id": tx.id, "type": tx_type, "amount": str(amount)})
    response.status_code = 201
    return _to_out(tx, balances=balances)


@app.post("/transactions/deposit", response_model=TransactionOut, status_code=201, tags=["transactions"])
def deposit(body: CashIn, response: Response, user: CurrentUser = Depends(get_current_user),
            s: Session = Depends(db.session)):
    if body.amount > MAX_AMOUNT:
        raise ApiError(422, f"Amount exceeds the per-transaction limit of {MAX_AMOUNT}", "LIMIT_EXCEEDED")
    acc = _owned_account(body.account_id, user)
    return _execute(s, user, request_id=body.request_id or str(uuid.uuid4()), tx_type="DEPOSIT", amount=body.amount,
                    description=body.description, from_acc=None, to_acc=_internal(acc["id"]),
                    request_payload={"t": "D", "a": body.account_id, "amt": str(body.amount)}, response=response)


@app.post("/transactions/withdraw", response_model=TransactionOut, status_code=201, tags=["transactions"])
def withdraw(body: CashIn, response: Response, user: CurrentUser = Depends(get_current_user),
             s: Session = Depends(db.session)):
    acc = _owned_account(body.account_id, user)
    return _execute(s, user, request_id=body.request_id or str(uuid.uuid4()), tx_type="WITHDRAWAL",
                    amount=body.amount, description=body.description, from_acc=_internal(acc["id"]), to_acc=None,
                    request_payload={"t": "W", "a": body.account_id, "amt": str(body.amount)}, response=response)


@app.post("/transactions/transfer", response_model=TransactionOut, status_code=201, tags=["transactions"])
def transfer(body: TransferIn, response: Response, user: CurrentUser = Depends(get_current_user),
             s: Session = Depends(db.session)):
    if body.amount > MAX_AMOUNT:
        raise ApiError(422, f"Amount exceeds the per-transaction limit of {MAX_AMOUNT}", "LIMIT_EXCEEDED")
    _owned_account(body.from_account_id, user)  # 403 if the source account is not the caller's
    src = _internal(body.from_account_id)
    dst = (accounts.get(f"/internal/accounts/by-number/{body.to_account_number}", internal=True).json()
           if body.to_account_number else _internal(body.to_account_id))
    if src["id"] == dst["id"]:
        raise ApiError(422, "Source and destination accounts must be different", "SAME_ACCOUNT")
    if src["currency"] != dst["currency"]:
        raise ApiError(422, "Cross-currency transfers are not supported", "CURRENCY_MISMATCH")
    if dst["status"] != "ACTIVE":
        raise ApiError(422, "Destination account is not active", "ACCOUNT_INACTIVE")
    return _execute(s, user, request_id=body.request_id, tx_type="TRANSFER", amount=body.amount,
                    description=body.description, from_acc=src, to_acc=dst,
                    request_payload={"t": "T", "f": src["id"], "to": dst["id"], "amt": str(body.amount)},
                    response=response)


def _internal(account_id: int) -> dict:
    return accounts.get(f"/internal/accounts/{account_id}", internal=True).json()


@app.get("/transactions/{transaction_id}", response_model=TransactionOut, tags=["transactions"])
def get_transaction(transaction_id: str, user: CurrentUser = Depends(get_current_user),
                    s: Session = Depends(db.session)):
    tx = s.get(Transaction, transaction_id)
    if tx is None:
        raise ApiError(404, "Transaction not found")
    if tx.user_id != user.id and not user.is_admin:
        raise ApiError(403, "You do not have access to this transaction", "FORBIDDEN")
    return _to_out(tx)


@app.get("/accounts/{account_id}/statement", tags=["statement"])
def statement(account_id: int, from_: date | None = Query(None, alias="from"), to: date | None = None,
              limit: int = Query(100, ge=1, le=500),
              user: CurrentUser = Depends(get_current_user), s: Session = Depends(db.session)):
    """Ledger entries newest first; `balance_after` is the running balance after each entry."""
    acc = _owned_account(account_id, user)  # 403 for someone else's account
    if from_ and to and from_ > to:
        raise ApiError(422, "'from' must be on or before 'to'", "INVALID_DATE_RANGE")
    stmt = select(LedgerEntry).where(LedgerEntry.account_id == account_id)
    if from_:
        stmt = stmt.where(LedgerEntry.created_at >= datetime.combine(from_, dtime.min, tzinfo=timezone.utc))
    if to:
        stmt = stmt.where(LedgerEntry.created_at < datetime.combine(to + timedelta(days=1), dtime.min,
                                                                     tzinfo=timezone.utc))
    entries = list(s.scalars(stmt.order_by(LedgerEntry.created_at.desc(), LedgerEntry.id.desc()).limit(limit)))
    return {
        "account_id": account_id,
        "account_number": acc["account_number"],
        "currency": acc["currency"],
        "from": from_, "to": to,
        "current_balance": acc["balance"],
        "count": len(entries),
        "entries": [{"transaction_id": e.transaction_id, "date": e.created_at, "type": e.entry_type,
                     "amount": str(e.amount), "running_balance": str(e.balance_after),
                     "counterparty": e.counterparty, "description": e.description} for e in entries],
    }


# ---------------------------------------------------------------- outbox publisher
def _outbox_loop() -> None:
    while True:
        try:
            with db.SessionLocal() as s:
                rows = list(s.scalars(select(Outbox).where(Outbox.published_at.is_(None)).order_by(Outbox.id)
                                      .limit(50).with_for_update(skip_locked=True)))
                for row in rows:
                    try:
                        publisher.publish(row.body)
                        row.published_at = datetime.now(timezone.utc)
                        log.info("event published", extra={"event_type": row.event_type, "event_id": row.event_id})
                    except Exception as exc:
                        row.attempts += 1
                        log.warning("event publish failed (will retry): %s", exc)
                        break
                s.commit()
        except Exception as exc:
            log.warning("outbox loop error: %s", exc)
        time.sleep(1.0)


@app.get("/internal/outbox", dependencies=[Depends(require_internal)], include_in_schema=False)
def outbox_stats(s: Session = Depends(db.session)):
    pending = s.scalar(select(func.count()).select_from(Outbox).where(Outbox.published_at.is_(None)))
    total = s.scalar(select(func.count()).select_from(Outbox))
    return {"pending": pending, "total": total}
