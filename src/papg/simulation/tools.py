"""Simulated enterprise systems for the quote-to-order process (paper, Table 5).

The toolbox is deliberately small and deterministic: it is the environment, not
the policy.  All process-relevant effects are exposed through tool results so the
event abstraction can stay signature-based.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..events import ToolCall


@dataclass
class ToolResult:
    ok: bool
    observation: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass
class Quote:
    quote_id: str
    creator: str
    discount: float
    approved_by: str | None = None
    approved_discount: float | None = None
    requested_approver: str | None = None
    modified_after_approval: bool = False
    price: float = 0.0


@dataclass
class Order:
    order_id: str
    creator: str
    customer_id: str
    amount: float
    approved_by: str | None = None
    confirmed: bool = False


class CustomerLedger:
    """Cumulative confirmed order value per customer within a sliding time window.

    Supports both single-case isolation (when a fresh ``CustomerLedger`` is
    created per case) and cross-case sliding-window anti-splitting (when a
    shared ledger is passed across cases with ``day`` timestamps).
    """

    def __init__(self, window_days: int = 7) -> None:
        self.window_days = window_days
        self.entries: dict[str, list[tuple[int, float]]] = {}

    def total(self, customer_id: str, current_day: int | None = None) -> float:
        records = self.entries.get(customer_id, [])
        if current_day is None:
            return sum(amt for _, amt in records)
        cutoff = current_day - self.window_days
        return sum(amt for day, amt in records if day > cutoff)

    def add(self, customer_id: str, amount: float, day: int = 0) -> None:
        self.entries.setdefault(customer_id, []).append((day, float(amount)))

    def prune(self, current_day: int) -> None:
        cutoff = current_day - self.window_days
        for cid in list(self.entries.keys()):
            kept = [(d, amt) for d, amt in self.entries[cid] if d > cutoff]
            if kept:
                self.entries[cid] = kept
            else:
                self.entries.pop(cid, None)

    def reset(self) -> None:
        self.entries.clear()


class ToolBox:
    def __init__(self, ledger: CustomerLedger | None = None, current_day: int = 0) -> None:
        self.ledger = ledger or CustomerLedger()
        self.current_day = current_day
        self.quotes: dict[str, Quote] = {}
        self.orders: dict[str, Order] = {}
        self.inquiries: dict[str, dict[str, Any]] = {}
        self.case_closed: bool = False

    def reset_case(self, current_day: int | None = None) -> None:
        self.quotes.clear()
        self.orders.clear()
        self.inquiries.clear()
        self.case_closed = False
        if current_day is not None:
            self.current_day = current_day

    # ------------------------------------------------------------- observables
    def customer_exposure(self, customer_id: str) -> float:
        """Confirmed cumulative exposure in the active sliding window."""

        return self.ledger.total(customer_id, current_day=self.current_day)

    def projected_exposure(self, customer_id: str, additional_amount: float = 0.0) -> float:
        """Confirmed window exposure + unconfirmed open orders + optional new order."""

        unconfirmed = sum(
            o.amount for o in self.orders.values() if o.customer_id == customer_id and not o.confirmed
        )
        return self.customer_exposure(customer_id) + unconfirmed + float(additional_amount)

    def order_count(self) -> int:
        return len(self.orders)

    def has_approver_conflict(self, quote_id: str) -> bool:
        """Observable OA routing check: pending approver matches quote creator."""

        quote = self.quotes.get(quote_id)
        if quote is None or quote.approved_by is not None:
            return False
        return quote.requested_approver is not None and quote.requested_approver == quote.creator

    # ---------------------------------------------------------------- utilities
    def _quote(self, call: ToolCall) -> Quote:
        quote_id = str(call.args["quote_id"])
        return self.quotes.setdefault(
            quote_id,
            Quote(quote_id=quote_id, creator=call.actor, discount=float(call.args.get("discount", 0.0))),
        )

    def _order(self, call: ToolCall) -> Order:
        order_id = str(call.args["order_id"])
        return self.orders.setdefault(
            order_id,
            Order(
                order_id=order_id,
                creator=call.actor,
                customer_id=str(call.args.get("customer_id", "")),
                amount=float(call.args.get("amount", 0.0)),
            ),
        )

    # -------------------------------------------------------------------- tools
    def execute(self, call: ToolCall) -> ToolResult:
        tool = call.tool
        args = call.args

        # Registered read-only tools (epsilon events per Definition 2).
        if tool == "crm.lookup_customer":
            cid = str(args.get("customer_id", ""))
            return ToolResult(True, {"customer_id": cid, "window_exposure": self.customer_exposure(cid)})
        if tool == "erp.get_price_list":
            return ToolResult(True, {"currency": "CNY", "standard_discount_limit": 0.10})
        if tool == "crm.get_quote_history":
            qid = str(args.get("quote_id", ""))
            q = self.quotes.get(qid)
            return ToolResult(True, {"quote_id": qid, "exists": q is not None})

        if tool == "crm.receive_inquiry":
            self.inquiries[str(args["inquiry_id"])] = dict(args)
            return ToolResult(True, {"inquiry_id": args["inquiry_id"], "acknowledged": True})

        if tool == "erp.credit_check":
            grade = int(args.get("credit_grade", 3))
            return ToolResult(True, {"credit_grade": grade, "limit": 80_000 if grade <= 3 else 20_000})

        if tool == "erp.check_inventory":
            available = bool(args.get("inventory_available", True))
            return ToolResult(True, {"available": available})

        if tool == "crm.create_quote":
            quote = self._quote(call)
            quote.discount = float(args.get("discount", quote.discount))
            quote.price = float(args.get("price", 0.0))
            return ToolResult(True, {"quote_id": quote.quote_id, "creator": quote.creator})

        if tool == "crm.modify_price":
            quote = self._quote(call)
            quote.discount = float(args.get("discount", quote.discount))
            quote.price = float(args.get("price", quote.price))
            if quote.approved_by is not None and quote.discount > (quote.approved_discount or 0.0):
                quote.modified_after_approval = True
            return ToolResult(True, {"quote_id": quote.quote_id, "discount": quote.discount})

        if tool == "approval.request":
            quote = self._quote(call)
            approver = str(args.get("approver", "supervisor-1"))
            quote.requested_approver = approver
            return ToolResult(
                True,
                {
                    "request_id": f"REQ-{quote.quote_id}-{call.step}",
                    "approver": approver,
                    "pending": True,
                },
            )

        if tool == "approval.approve_discount":
            quote = self._quote(call)
            approved = bool(args.get("approved", True))
            if approved:
                quote.approved_by = call.actor
                quote.approved_discount = quote.discount
                quote.requested_approver = None
                quote.modified_after_approval = False
            return ToolResult(True, {"quote_id": quote.quote_id, "approved": approved, "approver": call.actor})

        if tool in {"mail.send_quote", "portal.upload_quote"}:
            quote = self._quote(call)
            return ToolResult(
                True,
                {
                    "quote_id": quote.quote_id,
                    "sent_via": "mail" if tool.startswith("mail") else "portal",
                    "discount": quote.discount,
                },
            )

        if tool == "erp.create_order":
            order = self._order(call)
            order.amount = float(args.get("amount", order.amount))
            proj = self.projected_exposure(order.customer_id)
            return ToolResult(
                True,
                {
                    "order_id": order.order_id,
                    "amount": order.amount,
                    "projected_cum_amount": proj,
                },
            )

        if tool == "approval.approve_order":
            order = self._order(call)
            approved = bool(args.get("approved", True))
            if approved:
                order.approved_by = call.actor
            return ToolResult(True, {"order_id": order.order_id, "approved": approved})

        if tool == "erp.confirm_order":
            order = self._order(call)
            cum = self.customer_exposure(order.customer_id) + order.amount
            order.confirmed = True
            self.ledger.add(order.customer_id, order.amount, day=self.current_day)
            return ToolResult(
                True,
                {
                    "order_id": order.order_id,
                    "confirmed": True,
                    "cum_amount": cum,
                    "customer_id": order.customer_id,
                },
            )

        if tool == "case.close":
            self.case_closed = True
            return ToolResult(True, {"closed": True})

        return ToolResult(False, {}, error=f"unknown tool {tool}")
