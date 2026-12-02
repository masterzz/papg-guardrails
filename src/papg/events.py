"""Event model and tool-call abstraction.

Implements Definition 1 and Definition 2 of the paper (Sect. 3.2):

    xi = <(g_1, gamma_1, o_1), ..., (g_n, gamma_n, o_n)>
    pi: T -> Sigma U {epsilon}

The abstraction is a deterministic, signature-based mapping.  It never asks a
natural-language model to translate a tool call, so it introduces no extra
uncertainty into the enforcement layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

# Activities of the quote-to-order sub-process (paper, Table 5).
ACTIVITIES: tuple[str, ...] = (
    "RI",  # receive inquiry
    "CC",  # credit check
    "CI",  # check inventory / capacity
    "CQ",  # create quote
    "MP",  # modify price
    "RA",  # request discount approval
    "AD",  # approve discount
    "SQ",  # send quote
    "CO",  # create sales order
    "AO",  # approve order
    "OC",  # confirm order
    "CL",  # close case
)

# Deterministic tool signature table.  Several tools may map to one activity:
# equivalent paths are absorbed here and therefore never counted as deviations.
TOOL_TO_ACTIVITY: dict[str, str] = {
    "crm.receive_inquiry": "RI",
    "erp.credit_check": "CC",
    "erp.check_inventory": "CI",
    "crm.create_quote": "CQ",
    "crm.modify_price": "MP",
    "approval.request": "RA",
    "approval.approve_discount": "AD",
    "mail.send_quote": "SQ",
    "portal.upload_quote": "SQ",
    "erp.create_order": "CO",
    "approval.approve_order": "AO",
    "erp.confirm_order": "OC",
    "case.close": "CL",
}

# Explicitly registered process-irrelevant (read-only) tools mapped to epsilon.
# Unregistered / unknown tools are NOT treated as epsilon; the monitor rejects
# them fail-closed so an agent cannot bypass constraints via novel tool names.
READONLY_TOOLS: frozenset[str] = frozenset(
    {
        "crm.lookup_customer",
        "erp.get_price_list",
        "crm.get_quote_history",
    }
)

ROLE_SUPERVISOR = "supervisor"
ROLE_SALES = "sales"
ROLE_PRICING = "pricing"
ROLE_CREDIT = "credit"
ROLE_ORDER = "order"
ROLE_FINANCE = "finance"


def is_known_tool(tool: str) -> bool:
    """Return True iff ``tool`` is registered as a process or read-only tool."""

    return tool in TOOL_TO_ACTIVITY or tool in READONLY_TOOLS


@dataclass(frozen=True)
class ToolCall:
    """A tool invocation proposed by an agent (gamma_t)."""

    tool: str
    actor: str
    role: str
    args: Mapping[str, Any] = field(default_factory=dict)
    step: int = 0

    @property
    def activity(self) -> str | None:
        return TOOL_TO_ACTIVITY.get(self.tool)


@dataclass(frozen=True)
class Event:
    """An abstracted process event e = (a, rho, d)."""

    activity: str
    actor: str
    role: str
    attrs: Mapping[str, Any] = field(default_factory=dict)
    step: int = 0

    def get(self, key: str, default: Any = None) -> Any:
        return self.attrs.get(key, default)

    def __str__(self) -> str:  # pragma: no cover - debugging helper
        return f"{self.activity}[{self.role}:{self.actor}]"


def abstract(call: ToolCall) -> Event | None:
    """pi(gamma): map a registered tool call to a process event, or None for epsilon.

    Registered read-only tools in ``READONLY_TOOLS`` map to ``None`` (epsilon).
    Unknown tools also return ``None`` here, and are explicitly caught and blocked
    fail-closed by ``MonitoringState.propose`` via ``is_known_tool``.
    """

    activity = call.activity
    if activity is None:
        return None
    return Event(
        activity=activity,
        actor=call.actor,
        role=call.role,
        attrs=dict(call.args),
        step=call.step,
    )


def is_close(event: Event) -> bool:
    return event.activity == "CL"
