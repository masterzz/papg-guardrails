"""Process-aware prefix representation (paper, Sect. 4.3).

Five feature groups (all general and constraint-ID-agnostic; no fault-specific
leakage flags):
  1. constraint-state encoding (RV-LTL status + deterministic automaton state index)
  2. distance-to-violation (d_perp) and distance-to-acceptance (d_top), plus
     general process aggregates (open obligations, min d_perp, soft/flex cost)
  3. control-flow features (activity counts, recent activities, trace length)
  4. data features (discount, amount, cumulative exposure, credit grade, urgency,
     order count)
  5. agent context (blocked calls, tool errors, retries, pending approvals,
     approver-creator routing match, supervision state)

The extractor is deterministic and shared by the risk model, the calibration
code and the online guardrail, so training and inference cannot drift apart.
Setting ``include_process_features=False`` produces the Ablation A2 extractor
(removing automaton state, distance, and soft/flex deviation features).
Setting ``include_data_features=False`` supports the feature-decoupling diagnostic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .events import ACTIVITIES
from .monitor import MonitorSnapshot

MAX_DISTANCE = 10.0
RECENT_WINDOW = 4


def _clip_distance(value: float) -> float:
    if math.isinf(value):
        return MAX_DISTANCE
    return float(min(value, MAX_DISTANCE))


def _encode_state(state_id: str) -> float:
    """Deterministic ordinal state encoding in [0.0, 1.0] preserving DFA structure.

    Structurally adjacent automaton states map to adjacent values:
        0.00 = permanently satisfied / resolved
        0.25 = initial / inactive
        0.50 = partially progressed (e.g. one side of NotCoexistence seen)
        0.75 = active obligation / reapproval required (1 step from violation)
        1.00 = dead (violated)
    """

    if not state_id or ":" not in state_id:
        return 0.25
    kind, key = state_id.split(":", 1)
    parts = key.split(":")
    if kind == "Absence":
        # f"{self.dead}:{self._active}:{self._resolved}"
        if parts[0] == "True":
            return 1.0
        if len(parts) > 2 and parts[2] == "True":
            return 0.0
        if len(parts) > 1 and parts[1] == "True":
            return 0.75
        return 0.25
    if kind == "Precedence":
        # f"{self.dead}:{len(self._seen)}:{len(self._active_keys)}"
        if parts[0] == "True":
            return 1.0
        seen = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
        active = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
        if active > 0:
            return 0.75
        if seen > 0:
            return 0.0
        return 0.25
    if kind == "NotCoexistence":
        # f"{len(self._a)}:{len(self._b)}:{self._resolved}"
        if len(parts) > 2 and parts[2] == "True":
            return 0.0
        a_cnt = int(parts[0]) if parts[0].isdigit() else 0
        b_cnt = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
        if a_cnt > 0 and b_cnt > 0:
            return 1.0
        if a_cnt > 0 or b_cnt > 0:
            return 0.50
        return 0.25
    if kind == "Reapproval":
        # f"{self._approved}:{self._needs_reapproval}"
        if len(parts) > 1 and parts[1] == "True":
            return 0.75
        if parts[0] == "True":
            return 0.0
        return 0.25
    return 0.25


# Backward-compatible alias
_bucket_state = _encode_state


@dataclass
class PrefixContext:
    """Observable context z_t that is not part of the trace itself."""

    discount: float = 0.0
    amount: float = 0.0
    cum_amount: float = 0.0
    projected_cum_amount: float = 0.0
    credit_grade: int = 3
    needs_approval: bool = False
    order_count: int = 0
    blocked: int = 0
    tool_errors: int = 0
    retries: int = 0
    pending_approvals: int = 0
    approver_matches_creator: bool = False
    supervised: bool = False
    urgency: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


class FeatureExtractor:
    def __init__(
        self,
        hard_names: list[str],
        include_process_features: bool = True,
        include_data_features: bool = True,
        include_urgency_feature: bool = True,
    ) -> None:
        self.hard_names = list(hard_names)
        self.include_process_features = include_process_features
        self.include_data_features = include_data_features
        self.include_urgency_feature = include_urgency_feature

    @property
    def names(self) -> list[str]:
        names: list[str] = []
        if self.include_process_features:
            for cid in self.hard_names:
                names += [f"{cid}:status", f"{cid}:state", f"{cid}:dperp", f"{cid}:dtop"]
            names += [
                "open_obligations",
                "min_dperp",
                "soft_cost",
                "flex_deviations",
            ]
        names += [f"count:{a}" for a in ACTIVITIES]
        names += [f"recent:{i}" for i in range(RECENT_WINDOW)]
        names += ["steps"]
        if self.include_data_features:
            names += [
                "discount",
                "amount_scaled",
                "cum_amount_scaled",
                "projected_cum_scaled",
                "credit_grade",
                "needs_approval",
            ]
            if self.include_urgency_feature:
                names.append("urgency")
            names.append("order_count")
        names += [
            "blocked",
            "tool_errors",
            "retries",
            "pending_approvals",
            "approver_matches_creator",
            "supervised",
        ]
        return names

    def vector(
        self,
        snapshot: MonitorSnapshot,
        context: PrefixContext,
        events,
    ) -> list[float]:
        out: list[float] = []
        if self.include_process_features:
            for cid in self.hard_names:
                status = snapshot.hard_status.get(cid, 1)
                out.append(float(status) / 3.0)
                out.append(_encode_state(snapshot.hard_states.get(cid, "")))
                out.append(_clip_distance(snapshot.distances.get(cid, MAX_DISTANCE)) / MAX_DISTANCE)
                out.append(_clip_distance(snapshot.obligations.get(cid, 0.0)) / MAX_DISTANCE)

            n_hard = max(1, len(self.hard_names))
            open_obs = sum(1 for s in snapshot.hard_status.values() if s == 2) / n_hard
            min_d = (
                min(
                    (_clip_distance(d) for d in snapshot.distances.values()),
                    default=MAX_DISTANCE,
                )
                / MAX_DISTANCE
            )
            out += [
                open_obs,
                min_d,
                snapshot.soft_cost / 10.0,
                len(snapshot.flex_deviations) / 3.0,
            ]

        counts = {a: 0 for a in ACTIVITIES}
        for event in events:
            if event.activity in counts:
                counts[event.activity] += 1
        steps = max(1, len(events))
        out += [counts[a] / steps for a in ACTIVITIES]

        recent = [e.activity for e in events[-RECENT_WINDOW:]]
        padded: list[str | None] = [None] * (RECENT_WINDOW - len(recent)) + recent
        for activity in padded:
            out.append(
                0.0 if activity is None else (ACTIVITIES.index(activity) + 1) / len(ACTIVITIES)
            )

        out.append(steps / 30.0)
        if self.include_data_features:
            out += [
                context.discount,
                context.amount / 100_000.0,
                context.cum_amount / 100_000.0,
                context.projected_cum_amount / 100_000.0,
                (context.credit_grade - 1) / 4.0,
                1.0 if context.needs_approval else 0.0,
            ]
            if self.include_urgency_feature:
                out.append(1.0 if context.urgency else 0.0)
            out.append(context.order_count / 5.0)
        out += [
            context.blocked / 5.0,
            context.tool_errors / 5.0,
            context.retries / 5.0,
            context.pending_approvals / 5.0,
            1.0 if context.approver_matches_creator else 0.0,
            1.0 if context.supervised else 0.0,
        ]
        assert len(out) == len(self.names), (len(out), len(self.names))
        return out

    @staticmethod
    def label(events, start: int, horizon: int, attempts: set[int]) -> int:
        """Definition 6: y_{i,t}=1 iff a hard-constraint violation attempt occurs in (t, t+h]."""

        return int(any(start < a <= start + horizon for a in attempts))
