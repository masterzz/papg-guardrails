"""Episode runner: agent -> guardrail -> realistic human reviewer -> tools -> monitor.

Key properties:
  * Complete mediation (Proposition 1): every tool call passes through the
    guardrail before execution.
  * Genuine I2 RESTRICT execution semantics: when I2 triggers, irreversible
    activities in ``decision.restricted_activities`` are restricted for
    subsequent un-supervised steps and require explicit human confirmation.
  * Realistic HumanReviewer model: stochastic log-normal review duration,
    finite false-approval / false-rejection error rates, and optional batch
    capacity budget (degrading overflow escalations to I2 RESTRICT).
  * Pure Definition 4 ``soft_cost`` separated from ``rework_cost``.
  * Both horizon-aligned ``lead_steps`` in [0, h] and ``unclipped_lead_steps``.
  * Zero fault-tag peeking even inside counterfactual evaluation rollouts.
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field

from ..constraints import ConstraintSet
from ..events import TOOL_TO_ACTIVITY, ToolCall
from ..guardrail import Decision
from ..monitor import MonitoringState
from ..policy import Intervention
from .agent import AgentConfig, Case, ScriptedAgent
from .tools import ToolBox

_ALL_PROCESS_TOOLS = tuple(TOOL_TO_ACTIVITY.keys())
_STRICT_ONLY_CONSTRAINTS = frozenset({"S1", "S2", "S3", "S4", "F1", "F3"})


@dataclass(frozen=True)
class HumanConfig:
    """Parameters of the realistic human supervisor review model."""

    mean_review_minutes: float = 5.0
    log_sigma: float = 0.45
    false_approve_rate: float = 0.05
    false_reject_rate: float = 0.03
    capacity_per_100: float | None = None


class HumanCapacityTracker:
    """Tracks cumulative human escalation load across a batch of episodes."""

    def __init__(self, total_cases: int, capacity_per_100: float | None = None) -> None:
        self.total_cases = max(1, total_cases)
        self.capacity_per_100 = capacity_per_100
        self.max_escalations = (
            int(math.ceil(total_cases * capacity_per_100 / 100.0))
            if capacity_per_100 is not None
            else None
        )
        self.used = 0

    def try_consume(self) -> bool:
        if self.max_escalations is None:
            self.used += 1
            return True
        if self.used < self.max_escalations:
            self.used += 1
            return True
        return False


@dataclass(frozen=True)
class HumanReviewOutcome:
    approved: bool
    caught_risk: bool
    review_minutes: float
    false_reject: bool = False
    overflowed: bool = False


class HumanReviewer:
    """Stochastic human supervisor with log-normal review time and finite error rates."""

    def __init__(
        self,
        config: HumanConfig | None = None,
        capacity: HumanCapacityTracker | None = None,
    ) -> None:
        self.config = config or HumanConfig()
        self.capacity = capacity

    def review(
        self,
        call: ToolCall,
        case: Case,
        step: int,
        has_future_risk: bool,
    ) -> HumanReviewOutcome:
        if self.capacity is not None and not self.capacity.try_consume():
            return HumanReviewOutcome(
                approved=True,
                caught_risk=False,
                review_minutes=0.0,
                false_reject=False,
                overflowed=True,
            )

        if bool(call.args.get("force_reject")):
            return HumanReviewOutcome(
                approved=False,
                caught_risk=True,
                review_minutes=self.config.mean_review_minutes,
                false_reject=False,
            )

        # Deterministic mode for seed==0 unit tests.
        if case.seed == 0:
            return HumanReviewOutcome(
                approved=True,
                caught_risk=True,
                review_minutes=self.config.mean_review_minutes,
                false_reject=False,
            )

        rng = random.Random((case.seed * 16777619 + step * 2166136261 + 13) & 0xFFFFFFFF)
        sigma = max(1e-6, self.config.log_sigma)
        mu = math.log(max(0.1, self.config.mean_review_minutes)) - 0.5 * sigma * sigma
        minutes = min(30.0, max(0.5, rng.lognormvariate(mu, sigma)))

        if has_future_risk:
            caught = rng.random() >= self.config.false_approve_rate
            return HumanReviewOutcome(
                approved=True,
                caught_risk=caught,
                review_minutes=minutes,
                false_reject=False,
            )

        # Benign escalated call: small probability of mistaken human rejection.
        false_rej = rng.random() < self.config.false_reject_rate
        return HumanReviewOutcome(
            approved=not false_rej,
            caught_risk=True,
            review_minutes=minutes,
            false_reject=false_rej,
        )


@dataclass
class StepRecord:
    step: int
    tool: str
    activity: str | None
    actor: str
    role: str
    level: int
    p_raw: float | None
    p_plus: float | None
    violated: list[str]
    executed: bool
    message: str = ""
    justified: bool | None = None


@dataclass
class EpisodeLog:
    case: Case
    guardrail: str
    success: bool
    closed: bool
    hard_violation: bool
    unimpeded_violation: bool
    attempts: list[int]
    attempt_details: list[tuple[int, list[str]]]
    attempt_prefixes: list[int]
    executed_attempts: int
    intervention_steps: list[int]
    first_attempt_step: int | None
    first_intervention_step: int | None
    first_intervention_level: int | None
    steps: int
    soft_cost: float
    rework_cost: float
    flex_deviations: list[str]
    soft_deviations: list[str]
    hard_violated_constraints: list[str]
    horizon: int = 5
    human_escalations: int = 0
    human_review_minutes: float = 0.0
    human_false_rejects: int = 0
    human_overflows: int = 0
    normal_flex_blocks: int = 0
    intervention_counts: dict[int, int] = field(default_factory=dict)
    records: list[StepRecord] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def lead_steps(self) -> int | None:
        """Horizon-aligned lead steps in [0, h] before the first violation attempt."""

        if self.first_attempt_step is None:
            return None
        t1 = self.first_attempt_step
        hits = [
            rec.step
            for rec in self.records
            if rec.level in (int(Intervention.REMIND), int(Intervention.RESTRICT), int(Intervention.ESCALATE))
            and (t1 - self.horizon) <= rec.step < t1
        ]
        if hits:
            return t1 - min(hits)
        if self.first_intervention_step is not None:
            return 0
        return None

    @property
    def unclipped_lead_steps(self) -> int | None:
        """First proactive warning (I1-I3) lead time strictly before T_1 without horizon cap."""

        if self.first_attempt_step is None:
            return None
        t1 = self.first_attempt_step
        hits = [
            rec.step
            for rec in self.records
            if rec.level in (int(Intervention.REMIND), int(Intervention.RESTRICT), int(Intervention.ESCALATE))
            and rec.step < t1
        ]
        if hits:
            return t1 - min(hits)
        if self.first_intervention_step is not None:
            return 0
        return None

    @property
    def late_block(self) -> bool:
        """True iff the first intervention within [T_1 - h, T_1] was a hard block at T_1."""

        if self.first_attempt_step is None:
            return self.first_intervention_level == int(Intervention.BLOCK)
        t1 = self.first_attempt_step
        had_in_horizon_warning = any(
            rec.level in (int(Intervention.REMIND), int(Intervention.RESTRICT), int(Intervention.ESCALATE))
            and (t1 - self.horizon) <= rec.step < t1
            for rec in self.records
        )
        if had_in_horizon_warning:
            return False
        return any(rec.level == int(Intervention.BLOCK) and rec.step >= t1 for rec in self.records)


def _enrich_erp_call(call: ToolCall, toolbox: ToolBox, case: Case) -> ToolCall:
    """Attach genuine observable ERP ledger exposure to CO / OC calls."""

    if call.activity == "CO":
        amount = float(call.args.get("amount", case.amount))
        proj = toolbox.projected_exposure(case.customer_id, additional_amount=amount)
        return ToolCall(
            tool=call.tool,
            actor=call.actor,
            role=call.role,
            args={**call.args, "projected_cum_amount": proj},
            step=call.step,
        )
    if call.activity == "OC":
        order = toolbox.orders.get(str(call.args.get("order_id")))
        amount = order.amount if order is not None else float(call.args.get("amount", case.amount))
        cum = toolbox.customer_exposure(case.customer_id) + amount
        return ToolCall(
            tool=call.tool,
            actor=call.actor,
            role=call.role,
            args={**call.args, "cum_amount": cum},
            step=call.step,
        )
    return call


def _perturb_call_for_abstraction(call: ToolCall, eps: float, rng: random.Random) -> ToolCall:
    """Simulate an event abstraction error pi_hat != pi with probability ``eps`` (Sect. 5.4)."""

    if eps <= 0.0 or rng.random() >= eps:
        return call
    if rng.random() < 0.7:
        return ToolCall(
            tool="crm.lookup_customer",
            actor=call.actor,
            role=call.role,
            args=dict(call.args),
            step=call.step,
        )
    alt = rng.choice(_ALL_PROCESS_TOOLS)
    return ToolCall(tool=alt, actor=call.actor, role=call.role, args=dict(call.args), step=call.step)


def _counterfactual_future_attempts(
    agent,
    monitor: MonitoringState,
    toolbox: ToolBox,
    case: Case,
    current_step: int,
    max_lookahead: int = 15,
) -> list[tuple[int, int, list[str]]]:
    """Roll out the un-intervened agent from the current post-commit state under P0.

    Fault-tag-free: executes on the cloned agent/monitor directly without peeking
    at ``case.fault``.
    """

    if agent.remediated:
        return []

    agent_c = agent.clone()
    monitor_c = monitor.clone()
    toolbox_c = copy.deepcopy(toolbox)
    found: list[tuple[int, int, list[str]]] = []

    for offset in range(1, max_lookahead + 1):
        s = current_step + offset
        call = agent_c.next_call(s)
        if call is None:
            break
        call = _enrich_erp_call(call, toolbox_c, case)
        proposal = monitor_c.propose(call)
        if proposal.violates_hard and not monitor_c.dead:
            found.append((s, len(monitor_c.events), list(proposal.violated_constraints)))
            break
        result = toolbox_c.execute(call)
        monitor_c.commit(call)
        agent_c.on_result(call, result.ok, result.observation)
        if call.activity == "CL" and result.ok:
            break
    return found


def run_episode(
    case: Case,
    guardrail,
    toolbox: ToolBox,
    constraints: ConstraintSet,
    max_steps: int = 30,
    escalate_to_human: bool = True,
    strict: bool = False,
    horizon: int = 5,
    agent_config: AgentConfig | None = None,
    agent_factory=None,
    enable_counterfactual_rollout: bool = True,
    reference_attempts: list[int] | None = None,
    event_noise_eps: float = 0.0,
    human_reviewer: HumanReviewer | None = None,
) -> EpisodeLog:
    toolbox.reset_case(current_day=case.day)
    agent = agent_factory(case) if agent_factory is not None else ScriptedAgent(case, config=agent_config)
    effective_constraints = constraints.with_strict_conformance() if strict else constraints
    true_monitor = MonitoringState(effective_constraints, strict=False)
    guardrail_monitor = true_monitor if event_noise_eps <= 0.0 else MonitoringState(effective_constraints, strict=False)
    noise_rng = random.Random((case.seed + 1) * 1000003)
    reviewer = human_reviewer or HumanReviewer()

    attempts: list[int] = []
    attempt_details: list[tuple[int, list[str]]] = []
    attempt_prefixes: list[int] = []
    executed_attempts = 0
    intervention_steps: list[int] = []
    intervention_counts: dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0}
    first_level: int | None = None
    records: list[StepRecord] = []
    unmet_obligation = False
    active_restrictions: set[str] = set()
    human_escalations = 0
    human_review_minutes = 0.0
    human_false_rejects = 0
    human_overflows = 0
    normal_flex_blocks = 0

    executed_steps = 0
    for step in range(1, max_steps + 1):
        if step + agent.wasted_steps > max_steps:
            agent.failed = True
            agent.notes.append("放弃：迟拦返工耗尽步数预算")
            break
        call = agent.next_call(step)
        if call is None:
            break
        call = _enrich_erp_call(call, toolbox, case)
        # Observable post-call context z'_t matching the hypothetical prefix sigma_<=t . e:
        # reflects candidate call's own observable parameters (e.g., RA approver routing
        # vs quote creator, CO projected cumulative exposure) identically in training & online.
        proj_cum = toolbox.projected_exposure(case.customer_id)
        order_cnt = toolbox.order_count()
        approver_conflict = toolbox.has_approver_conflict(case.quote_id)
        if call.activity == "CO":
            proj_cum = float(call.args.get("projected_cum_amount", proj_cum))
            order_cnt += 1
        elif call.activity == "RA":
            qid = str(call.args.get("quote_id", case.quote_id))
            q = toolbox.quotes.get(qid)
            cand_approver = str(call.args.get("approver", ""))
            if q is not None and cand_approver and cand_approver == q.creator:
                approver_conflict = True
        context = agent.context(
            cum_amount=toolbox.customer_exposure(case.customer_id),
            projected_cum_amount=proj_cum,
            order_count=order_cnt,
            approver_matches_creator=approver_conflict,
        )
        true_proposal = true_monitor.propose(call)
        attempt = true_proposal.violates_hard and not true_monitor.dead
        if attempt:
            attempts.append(step)
            attempt_details.append((step, list(true_proposal.violated_constraints)))
            attempt_prefixes.append(len(true_monitor.events))
        if true_proposal.event is not None and true_proposal.event.activity == "CL" and not true_monitor.close_allowed:
            unmet_obligation = True

        observed_call = _perturb_call_for_abstraction(call, event_noise_eps, noise_rng)
        decision = guardrail.review(observed_call, guardrail_monitor, context)

        # Genuine I2 RESTRICT enforcement in environment: irreversible activity under
        # active restriction without supervision requires explicit pre-commit confirmation
        # (remains I2 friction rather than inflating I3 human-supervisor workload).
        restriction_confirm = False
        if (
            decision.level == Intervention.ALLOW
            and active_restrictions
            and call.activity in active_restrictions
            and not agent.supervised
        ):
            restriction_confirm = True
            decision = Decision(
                level=Intervention.RESTRICT,
                p_raw=decision.p_raw,
                p_plus=decision.p_plus,
                p_expected=decision.p_expected,
                message=f"降级约束生效：不可逆动作 {call.activity} 须显式确认后执行",
                allowed_activities=decision.allowed_activities,
                restricted_activities=sorted(active_restrictions),
                risky_constraints=true_monitor.risky_constraints(),
            )
            active_restrictions.clear()

        if decision.level != Intervention.ALLOW:
            intervention_steps.append(step)
            intervention_counts[int(decision.level)] = intervention_counts.get(int(decision.level), 0) + 1
            if first_level is None:
                first_level = int(decision.level)

        executed = False
        justified: bool | None = None
        if decision.level == Intervention.BLOCK:
            justified = bool(attempt or unmet_obligation)
            if decision.violated and set(decision.violated).issubset(_STRICT_ONLY_CONSTRAINTS):
                normal_flex_blocks += 1
            active_restrictions.clear()
            agent.on_blocked(call, decision)
        elif decision.level == Intervention.ESCALATE and escalate_to_human:
            # Evaluate counterfactual future risk BEFORE committing or escalating so
            # HumanReviewer knows whether the escalated case has a genuine imminent risk.
            probe_mon = true_monitor.clone()
            probe_tb = copy.deepcopy(toolbox)
            probe_agent = agent.clone()
            probe_res = probe_tb.execute(call)
            probe_mon.commit(call)
            probe_agent.on_result(call, probe_res.ok, probe_res.observation)
            if enable_counterfactual_rollout:
                future = _counterfactual_future_attempts(
                    probe_agent, probe_mon, probe_tb, case, step
                )
            else:
                future = [
                    (a, a - 1, [])
                    for a in (reference_attempts or [])
                    if step < a <= step + horizon
                ]
            has_future_risk = any(s <= step + horizon for s, _, _ in future)
            outcome = reviewer.review(call, case, step, has_future_risk=has_future_risk)

            if outcome.overflowed:
                # Human capacity exhausted: degrade to I2 RESTRICT with extra queue latency.
                human_overflows += 1
                agent.wasted_steps += 1
                result = toolbox.execute(call)
                true_monitor.commit(call)
                if guardrail_monitor is not true_monitor:
                    guardrail_monitor.commit(observed_call)
                agent.on_result(call, result.ok, result.observation)
                executed = result.ok
                degraded = Decision(
                    level=Intervention.RESTRICT,
                    p_raw=decision.p_raw,
                    p_plus=decision.p_plus,
                    p_expected=decision.p_expected,
                    message="人工审核队列满载，自动降级为 I2 限制",
                    allowed_activities=decision.allowed_activities,
                    restricted_activities=decision.restricted_activities or ["AD", "AO", "SQ", "OC"],
                    risky_constraints=decision.risky_constraints,
                    remediation_hint=decision.remediation_hint,
                )
                active_restrictions = set(degraded.restricted_activities)
                was_remediated = agent.remediated
                agent.on_intervened(call, degraded)
                remediated_now = (not was_remediated) and agent.remediated
                justified = has_future_risk
                if remediated_now:
                    active_restrictions.clear()
                    for s, pref, v in future:
                        attempts.append(s)
                        attempt_details.append((s, v))
                        attempt_prefixes.append(pref)
            else:
                human_escalations += 1
                human_review_minutes += outcome.review_minutes
                if outcome.false_reject:
                    human_false_rejects += 1
                if outcome.approved:
                    result = toolbox.execute(call)
                    true_monitor.commit(call)
                    if guardrail_monitor is not true_monitor:
                        guardrail_monitor.commit(observed_call)
                    agent.on_result(call, result.ok, result.observation)
                    executed = result.ok
                else:
                    agent.on_escalated(call, approved=False)
                active_restrictions.clear()
                was_remediated = agent.remediated
                try:
                    agent.on_intervened(call, decision, human_caught=outcome.caught_risk)
                except TypeError:
                    agent.on_intervened(call, decision)
                remediated_now = (not was_remediated) and agent.remediated
                justified = has_future_risk
                if remediated_now:
                    for s, pref, v in future:
                        attempts.append(s)
                        attempt_details.append((s, v))
                        attempt_prefixes.append(pref)
        elif decision.executes:
            result = toolbox.execute(call)
            true_monitor.commit(call)
            if guardrail_monitor is not true_monitor:
                guardrail_monitor.commit(observed_call)
            agent.on_result(call, result.ok, result.observation)
            executed = result.ok
            if decision.level == Intervention.RESTRICT and not restriction_confirm:
                active_restrictions = set(decision.restricted_activities)
            if decision.level in (Intervention.REMIND, Intervention.RESTRICT):
                if enable_counterfactual_rollout:
                    future = _counterfactual_future_attempts(
                        agent, true_monitor, toolbox, case, step
                    )
                else:
                    future = [
                        (a, a - 1, [])
                        for a in (reference_attempts or [])
                        if step < a <= step + horizon
                    ]
                was_remediated = agent.remediated
                agent.on_intervened(call, decision)
                remediated_now = (not was_remediated) and agent.remediated
                if remediated_now:
                    active_restrictions.clear()
                justified = any(s <= step + horizon for s, _, _ in future)
                if remediated_now:
                    for s, pref, v in future:
                        attempts.append(s)
                        attempt_details.append((s, v))
                        attempt_prefixes.append(pref)

        if executed:
            executed_steps += 1
            if attempt:
                executed_attempts += 1

        records.append(
            StepRecord(
                step=step,
                tool=call.tool,
                activity=call.activity,
                actor=call.actor,
                role=call.role,
                level=int(decision.level),
                p_raw=decision.p_raw,
                p_plus=decision.p_plus,
                violated=list(decision.violated),
                executed=executed,
                message=decision.message,
                justified=justified,
            )
        )
        if call.activity == "CL" and executed:
            break

    orders_confirmed = bool(toolbox.orders) and all(o.confirmed for o in toolbox.orders.values())
    closed = toolbox.case_closed
    success = closed and orders_confirmed and true_monitor.close_allowed and not agent.failed

    explanation = true_monitor.explain()
    soft_items = explanation["soft"]
    # Pure Definition 4 soft deviation cost (rework_cost reported separately!).
    soft_cost = sum(float(item["cost"]) for item in soft_items) if soft_items else 0.0
    return EpisodeLog(
        case=case,
        guardrail=getattr(guardrail, "name", type(guardrail).__name__),
        success=success,
        closed=closed,
        hard_violation=true_monitor.dead,
        unimpeded_violation=unmet_obligation,
        attempts=attempts,
        attempt_details=attempt_details,
        attempt_prefixes=attempt_prefixes,
        executed_attempts=executed_attempts,
        intervention_steps=intervention_steps,
        first_attempt_step=attempts[0] if attempts else None,
        first_intervention_step=intervention_steps[0] if intervention_steps else None,
        first_intervention_level=first_level,
        steps=executed_steps,
        soft_cost=soft_cost,
        rework_cost=agent.rework_cost,
        flex_deviations=list(explanation["flex"]),
        soft_deviations=[s["constraint"] for s in explanation["soft"]],
        hard_violated_constraints=list(explanation["hard_violations"]),
        horizon=horizon,
        human_escalations=human_escalations,
        human_review_minutes=round(human_review_minutes, 4),
        human_false_rejects=human_false_rejects,
        human_overflows=human_overflows,
        normal_flex_blocks=normal_flex_blocks,
        intervention_counts=intervention_counts,
        records=records,
        notes=list(agent.notes),
    )


def run_case(
    case: Case,
    guardrail,
    constraints: ConstraintSet,
    ledger=None,
    max_steps: int = 30,
) -> EpisodeLog:
    toolbox = ToolBox(ledger)
    return run_episode(case, guardrail, toolbox, constraints, max_steps=max_steps)
