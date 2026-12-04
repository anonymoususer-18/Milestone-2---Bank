"""account-service: open account, view balance, list accounts. Owns the `accounts` DB.

Balances are owned here. Money movement is requested by transaction-service through
the internal, idempotent `/internal/postings` endpoint, which applies every leg of a
transfer inside ONE database transaction (row locks, ordered by id), so both balances
change atomically or not at all.
"""
from __future__ import annotations

import logging
import os
import secrets
from datetime import datetime
from decimal import Decimal
from typing import Literal

from fastapi import Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy import JSON, DateTime, Integer, Numeric, String, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, Session, mapped_column

from bank_common import create_app
from bank_common.db import Base, Database
from bank_common.errors import ApiError
from bank_common.http import ServiceClient
from bank_common.security import CurrentUser, get_current_user, require_internal

log = logging.getLogger("account-service")
db = Database()
customers = ServiceClient("customer-service", os.getenv("CUSTOMER_SERVICE_URL", "http://customer-service:8000"))

AccountType = Literal["SAVINGS", "CURRENT"]


class Account(Base):
    __tablename__ = "accounts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    account_number: Mapped[str] = mapped_column(String(20), unique=True, index=True)
    user_id: Mapped[int] = mapped_column(Integer, index=True)
    customer_id: Mapped[int] = mapped_column(Integer, index=True)
    account_type: Mapped[str] = mapped_column(String(10))
    currency: Mapped[str] = mapped_column(String(3), default="INR")
    balance: Mapped[Decimal] = mapped_column(Numeric(14, 2), default=Decimal("0.00"))
    status: Mapped[str] = mapped_column(String(10), default="ACTIVE")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class BalanceOperation(Base):
    """Idempotency record: one row per applied posting operation (op_id = transaction id)."""
    __tablename__ = "balance_operations"
    op_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    result: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class OpenAccountIn(BaseModel):
    account_type: AccountType = "SAVINGS"


class AccountOut(BaseModel):
    id: int
    account_number: str
    account_type: str
    currency: str
    balance: Decimal
    status: str
    created_at: datetime

    model_config = {"from_attributes": True}


class Posting(BaseModel):
    account_id: int
    amount: Decimal = Field(description="positive = credit, negative = debit")


class PostingsIn(BaseModel):
    op_id: str = Field(min_length=8, max_length=64)
    postings: list[Posting] = Field(min_length=1, max_length=2)


app = create_app("account-service", checks={"database": db.ping}, description="Accounts and balances")


@app.on_event("startup")
def startup() -> None:
    db.create_all()


def _new_account_number(s: Session) -> str:
    # 12-digit number with the bank prefix 5010; retry on the (unlikely) collision
    for _ in range(10):
        number = "5010" + "".join(secrets.choice("0123456789") for _ in range(8))
        if s.scalar(select(Account.id).where(Account.account_number == number)) is None:
            return number
    raise ApiError(500, "Could not allocate account number")


def _load_owned(s: Session, account_id: int, user: CurrentUser) -> Account:
    acc = s.get(Account, account_id)
    if acc is None:
        raise ApiError(404, "Account not found", "ACCOUNT_NOT_FOUND")
    if acc.user_id != user.id and not user.is_admin:
        log.warning("forbidden account access", extra={"account_id": account_id})
        raise ApiError(403, "You do not have access to this account", "FORBIDDEN")
    return acc


@app.post("/accounts", response_model=AccountOut, status_code=201, tags=["accounts"])
def open_account(body: OpenAccountIn, user: CurrentUser = Depends(get_current_user), s: Session = Depends(db.session)):
    # Synchronous REST call (with timeout) to customer-service: a profile is required first.
    try:
        profile = customers.get(f"/internal/customers/by-user/{user.id}", internal=True).json()
    except ApiError as e:
        if e.status == 404:
            raise ApiError(400, "Create your customer profile (POST /customers) before opening an account",
                           "PROFILE_REQUIRED")
        raise
    if profile.get("kyc_status") == "REJECTED":
        raise ApiError(403, "KYC rejected: account opening is not allowed", "KYC_REJECTED")

    acc = Account(account_number=_new_account_number(s), user_id=user.id, customer_id=profile["id"],
                  account_type=body.account_type, balance=Decimal("0.00"))
    s.add(acc)
    s.commit()
    log.info("account opened", extra={"account_id": acc.id, "account_type": acc.account_type})
    return acc


@app.get("/accounts", response_model=list[AccountOut], tags=["accounts"])
def list_accounts(all: bool = Query(False, description="ADMIN only: list every account"),
                  user: CurrentUser = Depends(get_current_user), s: Session = Depends(db.session)):
    stmt = select(Account).order_by(Account.id)
    if not (all and user.is_admin):
        stmt = stmt.where(Account.user_id == user.id)
    return list(s.scalars(stmt))


@app.get("/accounts/{account_id}", response_model=AccountOut, tags=["accounts"])
def get_account(account_id: int, user: CurrentUser = Depends(get_current_user), s: Session = Depends(db.session)):
    return _load_owned(s, account_id, user)


# ---------------------------------------------------------------- internal (service-to-service only)
def _internal_view(a: Account) -> dict:
    return {"id": a.id, "account_number": a.account_number, "user_id": a.user_id, "currency": a.currency,
            "status": a.status, "balance": str(a.balance), "account_type": a.account_type}


@app.get("/internal/accounts/{account_id}", dependencies=[Depends(require_internal)], include_in_schema=False)
def internal_get(account_id: int, s: Session = Depends(db.session)):
    a = s.get(Account, account_id)
    if a is None:
        raise ApiError(404, "Account not found", "ACCOUNT_NOT_FOUND")
    return _internal_view(a)


@app.get("/internal/accounts/by-number/{number}", dependencies=[Depends(require_internal)], include_in_schema=False)
def internal_by_number(number: str, s: Session = Depends(db.session)):
    a = s.scalar(select(Account).where(Account.account_number == number))
    if a is None:
        raise ApiError(404, "Destination account not found", "ACCOUNT_NOT_FOUND")
    return _internal_view(a)


@app.post("/internal/postings", dependencies=[Depends(require_internal)], include_in_schema=False)
def apply_postings(body: PostingsIn, s: Session = Depends(db.session)):
    """Atomically apply 1-2 balance changes. Idempotent on op_id: a replay returns the first result."""
    existing = s.get(BalanceOperation, body.op_id)
    if existing is not None:
        return {**existing.result, "replayed": True}

    ids = sorted({p.account_id for p in body.postings})
    # lock rows in a consistent order -> no deadlock between concurrent transfers
    rows = {a.id: a for a in s.scalars(select(Account).where(Account.id.in_(ids)).order_by(Account.id).with_for_update())}
    for p in body.postings:
        acc = rows.get(p.account_id)
        if acc is None:
            s.rollback()
            raise ApiError(404, f"Account {p.account_id} not found", "ACCOUNT_NOT_FOUND")
        if acc.status != "ACTIVE":
            s.rollback()
            raise ApiError(422, f"Account {acc.account_number} is not active", "ACCOUNT_INACTIVE")
        new_balance = acc.balance + p.amount
        if new_balance < 0:
            s.rollback()
            raise ApiError(422, f"Insufficient funds: available balance is {acc.balance} {acc.currency}, "
                                f"requested {abs(p.amount)} {acc.currency}", "INSUFFICIENT_FUNDS",
                           {"available": str(acc.balance), "requested": str(abs(p.amount))})
        acc.balance = new_balance

    result = {"op_id": body.op_id, "balances": {str(a.id): str(a.balance) for a in rows.values()}}
    s.add(BalanceOperation(op_id=body.op_id, result=result))
    try:
        s.commit()  # balances + idempotency record committed together
    except IntegrityError:
        # a concurrent replay of the same op won the race -> return its result, apply nothing
        s.rollback()
        existing = s.get(BalanceOperation, body.op_id)
        return {**existing.result, "replayed": True}
    log.info("postings applied", extra={"op_id": body.op_id, "accounts": ids})
    return {**result, "replayed": False}
