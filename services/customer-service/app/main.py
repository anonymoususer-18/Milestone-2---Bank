"""customer-service: customer profile and KYC status. Owns the `customers` DB."""
from __future__ import annotations

import logging
from datetime import date, datetime
from typing import Literal

from fastapi import Depends
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import Date, DateTime, Integer, String, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, Session, mapped_column

from bank_common import create_app
from bank_common.db import Base, Database
from bank_common.errors import ApiError
from bank_common.security import CurrentUser, get_current_user, require_admin, require_internal

log = logging.getLogger("customer-service")
db = Database()

KycStatus = Literal["PENDING", "VERIFIED", "REJECTED"]


class Customer(Base):
    __tablename__ = "customers"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(Integer, unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(120))
    email: Mapped[str | None] = mapped_column(String(255), nullable=True)
    phone: Mapped[str | None] = mapped_column(String(20), nullable=True)
    address: Mapped[str | None] = mapped_column(String(255), nullable=True)
    date_of_birth: Mapped[date | None] = mapped_column(Date, nullable=True)
    kyc_status: Mapped[str] = mapped_column(String(20), default="PENDING")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class CustomerIn(BaseModel):
    full_name: str = Field(min_length=2, max_length=120)
    email: EmailStr | None = None
    phone: str | None = Field(default=None, pattern=r"^\+?[0-9 \-]{7,20}$")
    address: str | None = Field(default=None, max_length=255)
    date_of_birth: date | None = None


class CustomerOut(BaseModel):
    id: int
    user_id: int
    full_name: str
    email: str | None
    phone: str | None
    address: str | None
    date_of_birth: date | None
    kyc_status: str
    created_at: datetime

    model_config = {"from_attributes": True}


class KycIn(BaseModel):
    kyc_status: KycStatus


app = create_app("customer-service", checks={"database": db.ping},
                 description="Customer profile and KYC status")


@app.on_event("startup")
def startup() -> None:
    db.create_all()


def _own_profile(s: Session, user_id: int) -> Customer:
    c = s.scalar(select(Customer).where(Customer.user_id == user_id))
    if c is None:
        raise ApiError(404, "No customer profile yet. Create one with POST /customers", "PROFILE_NOT_FOUND")
    return c


@app.post("/customers", response_model=CustomerOut, status_code=201, tags=["customers"])
def create_profile(body: CustomerIn, user: CurrentUser = Depends(get_current_user), s: Session = Depends(db.session)):
    c = Customer(user_id=user.id, **body.model_dump(mode="python"))
    if c.email is not None:
        c.email = str(c.email)
    s.add(c)
    try:
        s.commit()
    except IntegrityError:
        s.rollback()
        raise ApiError(409, "A customer profile already exists for this user", "PROFILE_EXISTS")
    log.info("customer profile created", extra={"customer_id": c.id})
    return c


@app.get("/customers/me", response_model=CustomerOut, tags=["customers"])
def get_me(user: CurrentUser = Depends(get_current_user), s: Session = Depends(db.session)):
    return _own_profile(s, user.id)


@app.put("/customers/me", response_model=CustomerOut, tags=["customers"])
def update_me(body: CustomerIn, user: CurrentUser = Depends(get_current_user), s: Session = Depends(db.session)):
    c = _own_profile(s, user.id)
    for k, v in body.model_dump(mode="python").items():
        setattr(c, k, str(v) if k == "email" and v is not None else v)
    s.commit()
    return c


@app.get("/customers/{customer_id}", response_model=CustomerOut, tags=["customers"])
def get_customer(customer_id: int, user: CurrentUser = Depends(get_current_user), s: Session = Depends(db.session)):
    c = s.get(Customer, customer_id)
    if c is None:
        raise ApiError(404, "Customer not found")
    if c.user_id != user.id and not user.is_admin:
        raise ApiError(403, "You can only view your own customer profile", "FORBIDDEN")
    return c


@app.get("/customers", response_model=list[CustomerOut], tags=["admin"])
def list_customers(_: CurrentUser = Depends(require_admin), s: Session = Depends(db.session)):
    return list(s.scalars(select(Customer).order_by(Customer.id)))


@app.patch("/customers/{customer_id}/kyc", response_model=CustomerOut, tags=["admin"])
def set_kyc(customer_id: int, body: KycIn, _: CurrentUser = Depends(require_admin), s: Session = Depends(db.session)):
    c = s.get(Customer, customer_id)
    if c is None:
        raise ApiError(404, "Customer not found")
    c.kyc_status = body.kyc_status
    s.commit()
    log.info("kyc status changed", extra={"customer_id": c.id, "kyc_status": c.kyc_status})
    return c


# ---------------------------------------------------------------- internal (service-to-service only)
@app.get("/internal/customers/by-user/{user_id}", dependencies=[Depends(require_internal)], include_in_schema=False)
def internal_by_user(user_id: int, s: Session = Depends(db.session)):
    c = s.scalar(select(Customer).where(Customer.user_id == user_id))
    if c is None:
        raise ApiError(404, "No customer profile for this user", "PROFILE_NOT_FOUND")
    return {"id": c.id, "user_id": c.user_id, "kyc_status": c.kyc_status}
