"""Runtime monitoring state: deterministic enforcement layer + soft/flex tracking.

Implements Definition 5 (violation attempt) and the graded deviation semantics of
Definition 4.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from .automata import Automaton, ProductAutomaton
from .constraints import FLEX, HARD, SOFT, ConstraintSet
from .events import ACTIVITIES, Event, ToolCall, abstract, is_known_tool


@dataclass
class Proposal:
    """Result of asking the monitor whether a candidate action is admissible."""

    event: Event | None
    violates_hard: bool
    violated_constraints: list[str] = field(default_factory=list)
    allowed_activities: list[str] = field(default_factory=list)


@dataclass
class SoftDeviation:
    constraint_id: str
    weight: float
    activations: int

    @property
    def cost(self) -> float:
        return self.weight * self.activations


@dataclass
class MonitorSnapshot:
    hard_states: dict[str, str]
    hard_status: dict[str, int]
    distances: dict[str, float]
    obligations: dict[str, float]
    soft_deviations: list[SoftDeviation]
    flex_deviations: list[str]

    @property
    def soft_cost(self) -> float:
        return sum(d.cost for d in self.soft_deviations)


class MonitoringState:
    """Tracks the constraint automata for one process case."""

    def __init__(self, constraints: ConstraintSet, strict: bool = False) -> None:
        self.constraints = constraints.with_strict_conformance() if strict else constraints
        hard = [s.automaton() for s in self.constraints.hard]
        self.hard_names = [s.id for s in self.constraints.hard]
        self.product = ProductAutomaton(hard)
        self.soft: dict[str, Automaton] = {s.id: s.automaton() for s in self.constraints.soft}
        self.soft_weights = {s.id: s.weight for s in self.constraints.soft}
        self.flex: dict[str, Automaton] = {s.id: s.automaton() for s in self.constraints.flex}
        self.events: list[Event] = []

    # ------------------------------------------------------------------ queries
    @property
    def dead(self) -> bool:
        return self.product.dead

    @property
    def close_allowed(self) -> bool:
        return self.product.accepts

    def soft_deviations(self) -> list[SoftDeviation]:
        out = []
        for cid, automaton in self.soft.items():
            if automaton.dead:
                out.append(SoftDeviation(cid, self.soft_weights[cid], automaton.violation_count))
        return out

    def soft_cost(self) -> float:
        return sum(d.cost for d in self.soft_deviations())

    def flex_deviations(self) -> list[str]:
        return [cid for cid, a in self.flex.items() if a.dead]

    def snapshot(self) -> MonitorSnapshot:
        return MonitorSnapshot(
            hard_states=self.product.states(),
            hard_status=self.product.statuses(),
            distances=self.product.distances(),
            obligations=self.product.obligations(),
            soft_deviations=self.soft_deviations(),
            flex_deviations=self.flex_deviations(),
        )

    def allowed_activities(self, template: Event | None = None) -> list[str]:
        """Allow(q): activities that do not move A_H into a dead state.

        Predicates are evaluated with the attributes of ``template`` (the action
        currently being reviewed) when available, otherwise with empty
        attributes.  This is exact for the attribute-independent constraints and
        an optimistic approximation for data-dependent ones.
        """

        allowed: list[str] = []
        for activity in ACTIVITIES:
            probe = Event(
                activity=activity,
                actor=template.actor if template else "probe",
                role=template.role if template else "probe",
                attrs=dict(template.attrs) if template else {},
            )
            dead, _ = self.product.would_be_dead(probe)
            if not dead:
                allowed.append(activity)
        return allowed

    # --------------------------------------------------------------- transitions
    def propose(self, call: ToolCall, compute_allowed: bool = False) -> Proposal:
        if not is_known_tool(call.tool):
            return Proposal(
                event=None,
                violates_hard=True,
                violated_constraints=["UNKNOWN_TOOL"],
                allowed_activities=self.allowed_activities(None),
            )
        event = abstract(call)
        if event is None:
            return Proposal(event=None, violates_hard=False)
        dead, names = self.product.would_be_dead(event)
        need_allowed = dead or compute_allowed or (event.activity == "CL" and not self.close_allowed)
        return Proposal(
            event=event,
            violates_hard=dead,
            violated_constraints=names,
            allowed_activities=self.allowed_activities(event) if need_allowed else [],
        )

    def commit(self, call: ToolCall | Event) -> Event | None:
        event = call if isinstance(call, Event) else abstract(call)
        if event is None:
            return None
        self.product.step(event)
        for automaton in self.soft.values():
            automaton.step(event)
        for automaton in self.flex.values():
            automaton.step(event)
        self.events.append(event)
        return event

    def clone(self) -> "MonitoringState":
        other = MonitoringState.__new__(MonitoringState)
        other.constraints = self.constraints
        other.hard_names = list(self.hard_names)
        other.product = self.product.clone()
        other.soft = {k: v.clone() for k, v in self.soft.items()}
        other.soft_weights = dict(self.soft_weights)
        other.flex = {k: v.clone() for k, v in self.flex.items()}
        other.events = list(self.events)
        return other

    def risky_constraints(self, max_dist: float = 1.0) -> list[str]:
        """Return hard constraints currently active (status==2) or within ``max_dist`` of violation,
        plus any already-violated soft repetition constraints (S2/S4) for proactive guidance.
        """

        snap = self.snapshot()
        risky: list[str] = []
        for cid in self.hard_names:
            status = snap.hard_status.get(cid, 1)
            dist = snap.distances.get(cid, float("inf"))
            if status == 2 or dist <= max_dist:
                risky.append(cid)
        for sd in snap.soft_deviations:
            if sd.constraint_id in ("S2", "S4"):
                risky.append(sd.constraint_id)
        return risky

    def recommended_remediation(self, risky: list[str] | None = None) -> list[str]:
        """Automaton-derived shortest compliant next activities to discharge open obligations."""

        targets = risky if risky is not None else self.risky_constraints()
        actions: list[str] = []
        for cid in targets:
            if cid in ("H1", "H2", "H3a", "H5"):
                for act in ("RA", "AD"):
                    if act not in actions:
                        actions.append(act)
            elif cid == "H4":
                if "CC" not in actions:
                    actions.append("CC")
            elif cid in ("H6", "H3b"):
                if "AO" not in actions:
                    actions.append("AO")
        return actions

    # ------------------------------------------------------------------- reports
    def deviation_level(self) -> str:
        """Coarse classification from Definition 4 (for reporting)."""

        if self.product.dead:
            return "hard_violation"
        if self.soft_deviations():
            return "soft_deviation"
        if self.flex_deviations():
            return "acceptable_flexibility"
        return "compliant"

    def explain(self) -> dict[str, object]:
        return {
            "level": self.deviation_level(),
            "hard_violations": [a.name for a in self.product.automata if a.dead],
            "soft": [
                {"constraint": d.constraint_id, "weight": d.weight, "activations": d.activations, "cost": d.cost}
                for d in self.soft_deviations()
            ],
            "flex": self.flex_deviations(),
        }


def total_soft_cost(matters: Iterable[MonitorSnapshot]) -> float:
    return sum(m.soft_cost for m in matters)
