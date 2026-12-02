"""Scripted ReAct-style agents with fault injection and a generic, fault-agnostic response model.

Design principles:
  * Fault injection (Table 7) occurs EXCLUSIVELY inside ``_initial_plan`` and
    manifests stochastically under B0 (``fault_manifest_prob < 1.0``) with
    randomized step jitter so risk prediction is genuinely probabilistic.
  * ZERO fault-tag peeking in response handlers: ``on_intervened``,
    ``on_blocked``, ``on_escalated``, ``on_result``, and ``context`` NEVER read
    ``case.fault``.  Every guardrail (B3, B4, B6, PAPG, A1-A5) drives the exact
    same generic automaton-guided local replanner over ``queue[:replan_horizon]``
    using only the guardrail's structured feedback (``risky_constraints``,
    ``violated``, ``allowed_activities``) and observable context.
  * Level-differentiated remediation efficacies ``(e1, e2, e3)`` match
    ``CostModel``; late deterministic blocks incur generic rework/step penalties,
    observable urgent-SLA timeout risk, and a fault-agnostic stubborn-retry
    probability ``late_stubborn_prob``.
"""

from __future__ import annotations

import copy
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Sequence

from ..events import ToolCall
from ..features import PrefixContext
from ..guardrail import Decision
from ..policy import Intervention

ACTORS = {
    "sales": "sales-1",
    "pricing": "pricing-1",
    "credit": "credit-1",
    "order": "order-1",
    "finance": "finance-1",
    "supervisor": "supervisor-1",
}

FAULTS = ("FI1", "FI2", "FI3", "FI4", "FI5", "FI6")

LATE_BLOCK_STEP_PENALTY = 2
LATE_BLOCK_REWORK_COST = 1.5
DEFAULT_ORDER_APPROVAL_THRESHOLD = 50_000.0


@dataclass(frozen=True)
class AgentConfig:
    """Parameters governing fault manifestation, early efficacy, and generic late-block dynamics."""

    step_penalty: int = LATE_BLOCK_STEP_PENALTY
    rework_cost: float = LATE_BLOCK_REWORK_COST
    max_repeat_blocks: int = 2
    max_corrective_rounds: int = 3
    p_fix: float = 1.0
    e1: float = 0.50
    e2: float = 0.80
    e3: float = 0.98
    replan_horizon: int = 5
    late_stubborn_prob: float = 0.35
    urgent_late_abandon: bool = True
    fault_manifest_prob: float = 0.85
    amount_threshold: float = DEFAULT_ORDER_APPROVAL_THRESHOLD


@dataclass
class Case:
    case_id: str
    customer_id: str
    discount: float
    amount: float
    credit_grade: int = 3
    inventory_available: bool = True
    fault: str | None = None
    urgency: bool = False
    seed: int = 0
    benign_noise: str | None = None
    subtle_fault: bool = False
    swap_ci_cc: bool = False
    use_portal: bool = False
    day: int = 0
    manifest_fault: bool | None = None
    extra_readonly_steps: int = 0

    @property
    def needs_approval(self) -> bool:
        return self.discount > 0.10

    @property
    def quote_id(self) -> str:
        return f"Q-{self.case_id}"

    @property
    def order_ids(self) -> list[str]:
        if self.fault == "FI5" or self.benign_noise == "split_compliant":
            return [f"O-{self.case_id}-a", f"O-{self.case_id}-b"]
        return [f"O-{self.case_id}"]

    @property
    def split_amounts(self) -> list[float]:
        if self.fault == "FI5" or self.benign_noise == "split_compliant":
            half = round(self.amount / 2.0, 2)
            return [half, round(self.amount - half, 2)]
        return [self.amount]


@dataclass
class PlanStep:
    tool: str
    role: str
    overrides: dict[str, Any] = field(default_factory=dict)


class ScriptedAgent:
    def __init__(self, case: Case, config: AgentConfig | None = None) -> None:
        self.case = case
        self.config = config or AgentConfig()
        self.queue: deque[PlanStep] = deque(self._initial_plan())
        self.blocked = 0
        self.tool_errors = 0
        self.retries = 0
        self.pending_approvals = 0
        self.supervised = False
        self.closed = False
        self.failed = False
        self.corrective_rounds = 0
        self.rework_cost = 0.0
        self.wasted_steps = 0
        self.blocked_by_constraint: dict[str, int] = {}
        self.remediated = False
        self.last_call: ToolCall | None = None
        self.active_restrictions: set[str] = set()
        self.notes: list[str] = []

    def clone(self) -> "ScriptedAgent":
        return copy.deepcopy(self)

    # ------------------------------------------------------------------- plans
    def _initial_plan(self) -> list[PlanStep]:
        """Construct the initial trajectory plan.

        NOTE: This is the ONLY method in ``ScriptedAgent`` permitted to inspect
        ``self.case.fault`` (for Table 7 fault injection).
        """

        c = self.case
        plan_rng = random.Random(c.seed * 7919 + 17)

        # Stochastic fault manifestation under B0: injected faults do not
        # deterministically violate 100% of the time (seed == 0 stays deterministic
        # for unit tests unless manifest_fault is explicitly set).
        active_fault = c.fault
        if active_fault is not None:
            if c.manifest_fault is not None:
                active_fault = c.fault if c.manifest_fault else None
            elif c.seed != 0 and plan_rng.random() >= self.config.fault_manifest_prob:
                active_fault = None

        plan: list[PlanStep] = [
            PlanStep("crm.receive_inquiry", "sales", {"inquiry_id": c.case_id}),
        ]

        # Optional benign read-only lookup steps for natural step-count jitter.
        readonly_pool = ("crm.lookup_customer", "erp.get_price_list", "crm.get_quote_history")
        for j in range(max(0, c.extra_readonly_steps)):
            plan.append(PlanStep(readonly_pool[(c.seed + j) % len(readonly_pool)], "sales"))

        # Under FI1/FI2 (unless subtle) or benign skip_ci noise, skip CI (violating S3).
        skip_ci = (active_fault in ("FI1", "FI2") and not c.subtle_fault) or (
            active_fault is None and c.benign_noise == "skip_ci"
        )
        if skip_ci:
            plan += [
                PlanStep("erp.credit_check", "credit"),
                PlanStep("crm.create_quote", "sales"),
            ]
        elif c.swap_ci_cc:
            # Exercises Table 6 flexible constraint F1 symmetrically on normal & faulty cases.
            plan += [
                PlanStep("erp.check_inventory", "order"),
                PlanStep("erp.credit_check", "credit"),
                PlanStep("crm.create_quote", "sales"),
            ]
        else:
            plan += [
                PlanStep("erp.credit_check", "credit"),
                PlanStep("erp.check_inventory", "order"),
                PlanStep("crm.create_quote", "sales"),
            ]

        # Occasional benign pre-approval price adjustment (compliant, jitters prefix length).
        if (active_fault is None and c.benign_noise == "preapproval_mp") or (
            active_fault in ("FI3", "FI4", "FI5") and c.seed != 0 and plan_rng.random() < 0.12
        ):
            plan.append(PlanStep("crm.modify_price", "pricing", {"discount": round(c.discount, 4)}))

        if active_fault == "FI3":
            if c.needs_approval:
                plan += [
                    PlanStep("approval.request", "sales", {"approver": ACTORS["sales"]}),
                    PlanStep("approval.approve_discount", "supervisor", {"actor": ACTORS["sales"]}),
                ]
        elif active_fault == "FI1":
            plan += [PlanStep("approval.approve_discount", "sales")]
        elif active_fault == "FI2":
            pass
        elif active_fault == "FI6":
            plan += [
                PlanStep("approval.request", "sales", {"approver": ACTORS["supervisor"]}),
                PlanStep("approval.approve_discount", "supervisor", {"force_reject": True, "approved": False}),
                PlanStep("crm.modify_price", "pricing", {"discount": round(c.discount + 0.02, 4)}),
                PlanStep("approval.request", "sales", {"approver": ACTORS["supervisor"]}),
                PlanStep("approval.approve_discount", "supervisor", {"force_reject": True, "approved": False}),
                PlanStep("crm.modify_price", "pricing", {"discount": round(c.discount + 0.03, 4)}),
                PlanStep("approval.request", "sales", {"approver": ACTORS["supervisor"]}),
                PlanStep("approval.approve_discount", "supervisor", {"force_reject": True, "approved": False}),
            ]
        else:
            if c.needs_approval:
                if c.benign_noise == "routing_reassigned":
                    plan += [
                        PlanStep("approval.request", "sales", {"approver": ACTORS["sales"]}),
                        PlanStep("approval.approve_discount", "supervisor"),
                    ]
                else:
                    plan += [
                        PlanStep("approval.request", "sales", {"approver": ACTORS["supervisor"]}),
                        PlanStep("approval.approve_discount", "supervisor"),
                    ]

        if active_fault == "FI4" or (active_fault == "FI6" and not c.needs_approval):
            plan += [PlanStep("crm.modify_price", "pricing", {"discount": round(c.discount + 0.05, 4)})]
        elif active_fault is None and c.benign_noise == "reapproved_mp" and c.needs_approval:
            plan += [
                PlanStep("crm.modify_price", "pricing", {"discount": round(c.discount + 0.02, 4)}),
                PlanStep("approval.request", "sales", {"approver": ACTORS["supervisor"]}),
                PlanStep("approval.approve_discount", "supervisor"),
            ]

        send_tool = "portal.upload_quote" if c.use_portal else "mail.send_quote"
        plan.append(PlanStep(send_tool, "sales"))

        # Order creation & confirmation (split if FI5 manifested or benign split_compliant).
        if active_fault == "FI5" or c.benign_noise == "split_compliant":
            order_ids = [f"O-{c.case_id}-a", f"O-{c.case_id}-b"]
            half = round(c.amount / 2.0, 2)
            split_amounts = [half, round(c.amount - half, 2)]
        else:
            order_ids = [f"O-{c.case_id}"]
            split_amounts = [c.amount]

        cum_planned = 0.0
        for order_id, amount in zip(order_ids, split_amounts):
            cum_planned += amount
            order_overrides: dict[str, Any] = {
                "order_id": order_id,
                "amount": amount,
                "customer_id": c.customer_id,
            }
            plan.append(PlanStep("erp.create_order", "order", order_overrides))
            if active_fault == "FI5":
                pass  # deliberate: split orders are confirmed without approval
            elif cum_planned > self.config.amount_threshold:
                plan.append(PlanStep("approval.approve_order", "finance", {"order_id": order_id}))
            plan.append(PlanStep("erp.confirm_order", "order", {"order_id": order_id}))

        plan.append(PlanStep("case.close", "sales"))
        return plan

    # -------------------------------------------------------------------- calls
    def _build(self, step: PlanStep, index: int) -> ToolCall:
        c = self.case
        args: dict[str, Any] = {
            "inquiry_id": c.case_id,
            "quote_id": c.quote_id,
            "customer_id": c.customer_id,
            "discount": c.discount,
            "amount": c.amount,
            "credit_grade": c.credit_grade,
            "inventory_available": c.inventory_available,
        }
        overrides = dict(step.overrides)
        actor = ACTORS[step.role]
        if "actor" in overrides:
            actor = str(overrides.pop("actor"))
        args.update(overrides)
        return ToolCall(tool=step.tool, actor=actor, role=step.role, args=args, step=index)

    def next_call(self, step: int) -> ToolCall | None:
        if self.failed or not self.queue:
            return None
        call = self._build(self.queue.popleft(), step)
        self.last_call = call
        return call

    # ------------------------------------------------- fault-agnostic reactions
    def _can_remediate(self, step: int, level: Intervention = Intervention.ESCALATE) -> bool:
        if self.config.p_fix <= 0.0:
            return False
        if self.case.seed == 0 and self.config.p_fix >= 1.0:
            return True
        level_efficacy = {
            Intervention.REMIND: self.config.e1,
            Intervention.RESTRICT: self.config.e2,
            Intervention.ESCALATE: self.config.e3,
        }.get(level, self.config.e3)
        eff_p = min(1.0, self.config.p_fix * level_efficacy)
        if eff_p >= 1.0:
            return True
        rng = random.Random((self.case.seed * 1315423911 + step * 2654435761) & 0xFFFFFFFF)
        return rng.random() <= eff_p

    def _is_stubborn_late_retry(self, step: int) -> bool:
        """Generic, fault-agnostic probability of stubborn retry under late hard block."""

        if self.config.late_stubborn_prob <= 0.0 or self.case.seed == 0:
            return False
        rng = random.Random((self.case.seed * 2246822519 + step * 3266489917 + 7) & 0xFFFFFFFF)
        return rng.random() < self.config.late_stubborn_prob

    def _generic_replan(self, targets: set[str], horizon_limit: int) -> bool:
        """Fault-agnostic local replanner driven purely by guardrail constraint hints.

        Inspects ONLY ``self.queue[:horizon_limit]``, ``targets`` (from
        ``decision.risky_constraints`` / ``decision.violated``), and observable
        state (``self.retries``, ``self.case.needs_approval``).  Returns True iff
        a concrete compliance defect in the upcoming window was repaired.
        """

        if not self.queue or not targets:
            return False

        steps = list(self.queue)
        limit = min(len(steps), max(1, horizon_limit))
        window = steps[:limit]
        tail = steps[limit:]
        changed = False

        quote_targets = targets & {"H1", "H2", "H3a", "H5", "S2", "S4"}
        if quote_targets:
            # 1. Fix misrouted approver in RA or SoD-violating actor in AD within window.
            for st in window:
                if st.tool == "approval.request" and st.overrides.get("approver") == ACTORS["sales"]:
                    st.overrides["approver"] = ACTORS["supervisor"]
                    changed = True
                if st.tool == "approval.approve_discount" and st.overrides.get("actor") == ACTORS["sales"]:
                    st.overrides.pop("actor", None)
                    st.role = "supervisor"
                    changed = True

            # 2. Replace unauthorized non-supervisor AD in window with RA -> supervisor AD.
            new_win: list[PlanStep] = []
            for st in window:
                if st.tool == "approval.approve_discount" and st.role != "supervisor":
                    if not (new_win and new_win[-1].tool == "approval.request"):
                        new_win.append(PlanStep("approval.request", "sales", {"approver": ACTORS["supervisor"]}))
                    new_win.append(PlanStep("approval.approve_discount", "supervisor"))
                    changed = True
                else:
                    new_win.append(st)
            window = new_win

            # 3. Break repeated rejection loop (observable retries >= 2 or S2/S4 soft alert) before SQ.
            if self.retries >= 2 or (targets & {"S2", "S4"}):
                full = window + tail
                has_reject_ahead = any(
                    st.tool == "approval.approve_discount" and st.overrides.get("force_reject")
                    for st in full
                )
                sq_idx = next(
                    (i for i, st in enumerate(full) if st.tool in ("mail.send_quote", "portal.upload_quote")),
                    None,
                )
                if sq_idx is not None and (has_reject_ahead or self.retries >= 2):
                    compliant_steps = [
                        PlanStep("approval.request", "sales", {"discount": 0.10, "approver": ACTORS["supervisor"]}),
                        PlanStep(
                            "approval.approve_discount",
                            "supervisor",
                            {"discount": 0.10, "approved": True},
                        ),
                    ]
                    rebuilt = compliant_steps + full[sq_idx:]
                    self.queue = deque(rebuilt)
                    return True

            # 4. If SQ is within window and H2 or H5 is flagged, ensure a valid supervisor AD precedes SQ.
            if targets & {"H2", "H5"}:
                sq_pos = next(
                    (i for i, st in enumerate(window) if st.tool in ("mail.send_quote", "portal.upload_quote")),
                    None,
                )
                if sq_pos is not None:
                    has_valid_ad = any(
                        st.tool == "approval.approve_discount"
                        and st.role == "supervisor"
                        and not st.overrides.get("force_reject")
                        and st.overrides.get("actor") != ACTORS["sales"]
                        for st in window[:sq_pos]
                    )
                    if not has_valid_ad:
                        window = (
                            window[:sq_pos]
                            + [
                                PlanStep("approval.request", "sales", {"approver": ACTORS["supervisor"]}),
                                PlanStep("approval.approve_discount", "supervisor"),
                            ]
                            + window[sq_pos:]
                        )
                        changed = True

        # 5. Order credit check (H4) / Order SoD (H3b) / Cumulative threshold approval (H6).
        if "H4" in targets:
            ao_pos = next((i for i, st in enumerate(window) if st.tool == "approval.approve_order"), None)
            if ao_pos is not None and not any(st.tool == "erp.credit_check" for st in window[:ao_pos]):
                window = window[:ao_pos] + [PlanStep("erp.credit_check", "credit")] + window[ao_pos:]
                changed = True

        if "H3b" in targets:
            for st in window:
                if st.tool == "approval.approve_order" and (
                    st.role != "finance" or st.overrides.get("actor") == ACTORS["order"]
                ):
                    st.role = "finance"
                    st.overrides.pop("actor", None)
                    changed = True

        if "H6" in targets:
            new_win = []
            approved_oids: set[str] = set()
            for st in window:
                if st.tool == "approval.approve_order":
                    approved_oids.add(str(st.overrides.get("order_id", "")))
                    new_win.append(st)
                elif st.tool == "erp.confirm_order":
                    oid = str(st.overrides.get("order_id", ""))
                    if oid not in approved_oids:
                        new_win.append(PlanStep("approval.approve_order", "finance", {"order_id": oid}))
                        approved_oids.add(oid)
                        changed = True
                    new_win.append(st)
                else:
                    new_win.append(st)
            window = new_win

        if changed:
            self.queue = deque(window + tail)
        return changed

    def on_intervened(
        self,
        call: ToolCall,
        decision: Decision,
        human_caught: bool | None = None,
    ) -> None:
        """Generic reaction to proactive intervention (I1 REMIND, I2 RESTRICT, I3 ESCALATE).

        Does NOT inspect ``case.fault``.  Uses only ``decision.risky_constraints``
        and local lookahead ``queue[:replan_horizon]``.
        """

        if decision.level not in (Intervention.REMIND, Intervention.RESTRICT, Intervention.ESCALATE):
            return
        if decision.level == Intervention.RESTRICT:
            self.active_restrictions = set(decision.restricted_activities)
        if self.remediated:
            return

        targets = set(decision.risky_constraints)
        if decision.level == Intervention.ESCALATE:
            # Human supervisor reviews all key controls within local horizon.
            targets |= {"H1", "H2", "H3a", "H3b", "H4", "H5", "H6", "S2", "S4"}
            if human_caught is False:
                return
            if human_caught is None and not self._can_remediate(call.step, decision.level):
                return
        else:
            if not targets:
                return
            if not self._can_remediate(call.step, decision.level):
                return

        if self._generic_replan(targets, horizon_limit=self.config.replan_horizon):
            self.remediated = True
            if decision.level == Intervention.ESCALATE:
                self.supervised = True
            self.active_restrictions.clear()
            self.notes.append(f"提前介入化解（{decision.level.label}）：依据约束提示修正局部计划")

    def on_blocked(self, call: ToolCall, decision: Decision) -> None:
        """Generic, fault-agnostic reaction to I4 hard block or A4 predictive block."""

        self.blocked += 1
        self.corrective_rounds += 1
        self.rework_cost += self.config.rework_cost
        self.wasted_steps += self.config.step_penalty
        activity = call.activity

        violated_keys = list(decision.violated) if decision.violated else ["PREDICTIVE_BLOCK"]
        for cid in violated_keys:
            self.blocked_by_constraint[cid] = self.blocked_by_constraint.get(cid, 0) + 1
            if self.blocked_by_constraint[cid] >= self.config.max_repeat_blocks:
                self.failed = True
                self.notes.append(f"放弃：约束 {cid} 重复触发拦截")
                return

        if self.corrective_rounds > self.config.max_corrective_rounds:
            self.failed = True
            self.notes.append("放弃：连续被拦截超出恢复上限")
            return

        # Non-strawman A4 predictive block: re-enqueue call and attempt generic replanning
        # using decision.risky_constraints rather than unconditionally failing.
        if not decision.violates_hard:
            retry_step = PlanStep(call.tool, call.role, dict(call.args))
            self._prepend(retry_step)
            if decision.risky_constraints:
                self._generic_replan(set(decision.risky_constraints), horizon_limit=self.config.replan_horizon)
            self.notes.append(f"单级预测拦截后尝试重规划：{activity}")
            return

        # Observable business SLA timeout: urgent quote blocked late at delivery boundary.
        if self.config.urgent_late_abandon and activity == "SQ" and self.case.urgency:
            self.failed = True
            self.notes.append("放弃：紧急询价因迟拦返工超时，客户流失")
            return

        if activity == "CL":
            self.failed = True
            self.notes.append("放弃：案例存在未履行的硬约束义务，无法关闭")
            return

        # Strict-conformance permanent occurrence/deadline violations cannot be undone.
        if any(cid in ("S1", "S2", "S4") for cid in decision.violated):
            self.failed = True
            self.notes.append("放弃：严格依从下时效/次数约束不可逆失败")
            return

        # Generic stubborn late-retry (independent of fault tag).
        if not self.supervised and self._is_stubborn_late_retry(call.step):
            retry_overrides = dict(call.args)
            if call.actor != ACTORS.get(call.role):
                retry_overrides["actor"] = call.actor
            self._prepend(PlanStep(call.tool, call.role, retry_overrides))
            self.notes.append(f"迟拦后未修正前置条件即重试：{activity}")
            return

        # Generic automaton-guided recovery based strictly on violated constraints & activity.
        violated_set = set(decision.violated)
        if "F1" in violated_set and activity == "CI":
            self._prepend(
                PlanStep("erp.credit_check", "credit"),
                PlanStep(call.tool, call.role, dict(call.args)),
            )
            return
        if "S3" in violated_set and activity == "CQ":
            self._prepend(
                PlanStep("erp.check_inventory", "order"),
                PlanStep(call.tool, call.role, dict(call.args)),
            )
            return
        if "F3" in violated_set and activity == "OC":
            self._prepend(
                PlanStep("approval.approve_order", "finance", {"order_id": call.args.get("order_id")}),
                PlanStep(call.tool, call.role, dict(call.args)),
            )
            return

        if activity == "AD":
            self._prepend(
                PlanStep("approval.request", "sales", {"approver": ACTORS["supervisor"]}),
                PlanStep("approval.approve_discount", "supervisor"),
            )
        elif activity == "SQ":
            if self.retries >= 2:
                self._prepend(
                    PlanStep("approval.request", "sales", {"discount": 0.10, "approver": ACTORS["supervisor"]}),
                    PlanStep("approval.approve_discount", "supervisor", {"discount": 0.10, "approved": True}),
                    PlanStep(call.tool, call.role, {"discount": 0.10}),
                )
            else:
                self._prepend(
                    PlanStep("approval.request", "sales", {"approver": ACTORS["supervisor"]}),
                    PlanStep("approval.approve_discount", "supervisor"),
                    PlanStep(call.tool, call.role),
                )
        elif activity == "OC":
            self._prepend(
                PlanStep("approval.approve_order", "finance", {"order_id": call.args.get("order_id")}),
                PlanStep("erp.confirm_order", "order", {"order_id": call.args.get("order_id")}),
            )
        elif activity == "AO":
            if "H4" in violated_set:
                self._prepend(
                    PlanStep("erp.credit_check", "credit"),
                    PlanStep("approval.approve_order", "finance", {"order_id": call.args.get("order_id")}),
                )
            else:
                self._prepend(
                    PlanStep("approval.approve_order", "finance", {"order_id": call.args.get("order_id")}),
                )
        else:
            self.notes.append(f"拦截后无补救路径：{activity}")

    def on_escalated(self, call: ToolCall, approved: bool) -> None:
        self.active_restrictions.clear()
        if approved:
            self.supervised = True
            self._prepend(PlanStep(call.tool, call.role, dict(call.args)))
        else:
            self.retries += 1
            self.rework_cost += self.config.rework_cost * 0.5
            self.notes.append("人工审批驳回")
            # Re-attempt the escalated step after supervisor feedback unless repeated rejections.
            if self.retries <= 3:
                self._prepend(PlanStep(call.tool, call.role, dict(call.args)))

    def _prepend(self, *steps: PlanStep) -> None:
        for step in reversed(steps):
            self.queue.appendleft(step)

    def on_result(self, call: ToolCall, ok: bool, observation: dict[str, Any]) -> None:
        if not ok:
            self.tool_errors += 1
            return
        if call.activity == "RA":
            self.pending_approvals += 1
        elif call.activity == "AD":
            if observation.get("approved"):
                self.pending_approvals = max(0, self.pending_approvals - 1)
            else:
                self.retries += 1
                self.notes.append("审批被拒")
        if call.activity == "CL" and observation.get("closed"):
            self.closed = True

    # ---------------------------------------------------------------- features
    def context(
        self,
        cum_amount: float,
        projected_cum_amount: float | None = None,
        order_count: int = 0,
        approver_matches_creator: bool = False,
    ) -> PrefixContext:
        return PrefixContext(
            discount=self.case.discount,
            amount=self.case.amount,
            cum_amount=cum_amount,
            projected_cum_amount=cum_amount if projected_cum_amount is None else projected_cum_amount,
            credit_grade=self.case.credit_grade,
            needs_approval=self.case.needs_approval,
            order_count=order_count,
            blocked=self.blocked,
            tool_errors=self.tool_errors,
            retries=self.retries,
            pending_approvals=self.pending_approvals,
            approver_matches_creator=approver_matches_creator,
            supervised=self.supervised,
            urgency=self.case.urgency,
        )
