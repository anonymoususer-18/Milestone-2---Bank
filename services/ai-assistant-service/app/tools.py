"""Function (tool) calling for the transaction-explanation use case.

The model never sees the database. It can only *request* a tool; this module:
  1. validates the arguments,
  2. checks ownership: the account must be in the AUTHENTICATED user's own account list
     (fetched from account-service with the user's own JWT; ADMINs get no exception),
  3. fetches data from transaction-service with the user's JWT (second, independent ownership check),
  4. returns a minimal, masked view to the model.
"""
from __future__ import annotations

import json
import logging

from bank_common.errors import ApiError
from bank_common.http import ServiceClient
from bank_common.security import CurrentUser

from .guardrails import mask_pii

log = logging.getLogger("tools")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_my_accounts",
            "description": "List the authenticated customer's own bank accounts (id, type, masked number).",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_recent_transactions",
            "description": "Get the most recent transactions (newest first) for one of the authenticated customer's "
                           "own accounts. Access to any other account is denied.",
            "parameters": {
                "type": "object",
                "properties": {
                    "account_id": {"type": "integer", "description": "Internal id of the customer's account"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20,
                              "description": "How many recent transactions to return (default 3)"},
                },
                "required": ["account_id"],
                "additionalProperties": False,
            },
        },
    },
]


def _mask_number(n: str | None) -> str | None:
    return f"XXXX{n[-4:]}" if n else None


class ToolExecutor:
    def __init__(self, accounts: ServiceClient, transactions: ServiceClient):
        self.accounts = accounts
        self.transactions = transactions

    def _own_accounts(self, user: CurrentUser) -> list[dict]:
        # GET /accounts without ?all=true returns ONLY the caller's accounts, even for ADMIN
        return self.accounts.get("/accounts", token=user.token).json()

    def execute(self, user: CurrentUser, name: str, raw_args: str | None) -> tuple[dict, dict]:
        """Returns (result_for_model, trace_for_response_and_audit)."""
        trace: dict = {"name": name, "arguments": None, "authorized": None, "rows": 0}
        try:
            args = json.loads(raw_args or "{}")
            if not isinstance(args, dict):
                raise ValueError
        except ValueError:
            trace["error"] = "INVALID_ARGUMENTS"
            return {"error": "INVALID_ARGUMENTS: arguments must be a JSON object"}, trace
        trace["arguments"] = args

        if name == "list_my_accounts":
            accs = self._own_accounts(user)
            trace.update(authorized=True, rows=len(accs))
            return {"accounts": [{"account_id": a["id"], "account_type": a["account_type"],
                                  "account_number": _mask_number(a["account_number"]), "currency": a["currency"]}
                                 for a in accs]}, trace

        if name == "get_recent_transactions":
            try:
                account_id = int(args["account_id"])
                limit = max(1, min(20, int(args.get("limit", 3))))
            except (KeyError, TypeError, ValueError):
                trace["error"] = "INVALID_ARGUMENTS"
                return {"error": "INVALID_ARGUMENTS: account_id (integer) is required"}, trace

            owned = {a["id"]: a for a in self._own_accounts(user)}
            if account_id not in owned:
                trace.update(authorized=False, error="ACCESS_DENIED")
                log.warning("tool call denied: account not owned by caller",
                            extra={"tool": name, "requested_account_id": account_id})
                return {"error": "ACCESS_DENIED: this account does not belong to the authenticated customer"}, trace
            try:
                stmt = self.transactions.get(f"/accounts/{account_id}/statement", params={"limit": limit},
                                             token=user.token).json()
            except ApiError as e:
                trace.update(authorized=e.status != 403, error=e.code)
                return {"error": f"{e.code}: {e.message}"}, trace
            rows = [{
                "date": str(e["date"])[:10],
                "direction": "money in (credit)" if e["type"] == "CREDIT" else "money out (debit)",
                "amount": e["amount"],
                "balance_after": e["running_balance"],
                "counterparty_account": e.get("counterparty"),
                "description": mask_pii(e.get("description") or "").text,
            } for e in stmt["entries"]]
            trace.update(authorized=True, rows=len(rows), account_id=account_id)
            log.info("tool executed", extra={"tool": name, "account_id": account_id, "rows": len(rows)})
            return {"account_number": _mask_number(owned[account_id]["account_number"]),
                    "currency": stmt["currency"], "current_balance": stmt["current_balance"],
                    "transactions": rows}, trace

        trace["error"] = "UNKNOWN_TOOL"
        return {"error": f"UNKNOWN_TOOL: {name}"}, trace
