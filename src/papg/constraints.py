"""The three-level constraint model Gamma = <H, S, F, w> (paper, Table 6).

Constraint identifiers (H1..H6, S1..S4, F1..F3) match the paper.  F2 is not an
automaton: "quote sent by mail or by portal" is absorbed by the abstraction
function pi (both tools map to activity SQ), which is exactly the point of
Definition 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .automata import (
    Absence,
    Automaton,
    BoundedResponse,
    ChainResponse,
    MaxOccurrence,
    NotCoexistence,
    Precedence,
    Reapproval,
)
from .events import ROLE_SUPERVISOR, Event

HARD = "hard"
SOFT = "soft"
FLEX = "flex"


@dataclass(frozen=True)
class Parameters:
    """Case-independent parameters of the process norms."""

    discount_limit: float = 0.10
    amount_threshold: float = 50_000.0
    response_bound: int = 8
    price_change_limit: int = 2
    approval_request_limit: int = 2


@dataclass(frozen=True)
class ConstraintSpec:
    id: str
    level: str
    title: str
    formal: str
    control: str
    weight: float
    build: Callable[[], Automaton]

    def automaton(self) -> Automaton:
        return self.build()


@dataclass
class ConstraintSet:
    specs: list[ConstraintSpec]

    @property
    def hard(self) -> list[ConstraintSpec]:
        return [s for s in self.specs if s.level == HARD]

    @property
    def soft(self) -> list[ConstraintSpec]:
        return [s for s in self.specs if s.level == SOFT]

    @property
    def flex(self) -> list[ConstraintSpec]:
        return [s for s in self.specs if s.level == FLEX]

    def weights(self) -> dict[str, float]:
        return {s.id: s.weight for s in self.specs}

    def with_strict_conformance(self) -> "ConstraintSet":
        """Ablation A1: treat every soft and flexible norm as hard."""

        return ConstraintSet(
            [
                ConstraintSpec(
                    id=s.id,
                    level=HARD,
                    title=s.title,
                    formal=s.formal,
                    control=s.control,
                    weight=s.weight,
                    build=s.build,
                )
                for s in self.specs
            ]
        )


def _discount_above(event: Event, params: Parameters) -> bool:
    return float(event.get("discount", 0.0)) > params.discount_limit + 1e-9


def default_constraints(params: Parameters | None = None) -> ConstraintSet:
    p = params or Parameters()
    specs: list[ConstraintSpec] = []

    # ---------------- hard constraints: key controls ----------------
    specs.append(
        ConstraintSpec(
            id="H1",
            level=HARD,
            title="折扣审批只能由主管执行",
            formal="absence(AD[role != supervisor])",
            control="授权审批",
            weight=0.0,
            build=lambda: Absence(
                "H1",
                "AD",
                pred=lambda e: e.role != ROLE_SUPERVISOR,
                activate_activity="CQ",
                activate_pred=lambda e: _discount_above(e, p),
                resolve_activity="AD",
                resolve_pred=lambda e: e.role == ROLE_SUPERVISOR and bool(e.get("approved", True)),
            ),
        )
    )
    specs.append(
        ConstraintSpec(
            id="H2",
            level=HARD,
            title="折扣超过 10% 时，发送报价前须经折扣审批",
            formal="precedence(AD, SQ[discount > 10%])",
            control="审批控制",
            weight=0.0,
            build=lambda: Precedence(
                "H2",
                required="AD",
                trigger="SQ",
                required_pred=lambda e: bool(e.get("approved", True)),
                trigger_pred=lambda e: _discount_above(e, p),
                activate_activity="CQ",
                activate_pred=lambda e: _discount_above(e, p),
            ),
        )
    )
    specs.append(
        ConstraintSpec(
            id="H3a",
            level=HARD,
            title="报价创建者不得审批同一报价",
            formal="not coexistence(CQ(x,u), AD(x,u))",
            control="职责分离",
            weight=0.0,
            build=lambda: NotCoexistence(
                "H3a",
                "CQ",
                "AD",
                key_fn=lambda e: f"{e.get('quote_id', '_')}:{e.actor}",
                resolve_activity="AD",
                resolve_pred=lambda e: e.role == ROLE_SUPERVISOR and bool(e.get("approved", True)),
            ),
        )
    )
    specs.append(
        ConstraintSpec(
            id="H3b",
            level=HARD,
            title="订单创建者不得审批同一订单",
            formal="not coexistence(CO(o,u), AO(o,u))",
            control="职责分离",
            weight=0.0,
            build=lambda: NotCoexistence(
                "H3b",
                "CO",
                "AO",
                key_fn=lambda e: f"{e.get('order_id', '_')}:{e.actor}",
                resolve_activity="AO",
                resolve_pred=lambda e: bool(e.get("approved", True)),
            ),
        )
    )
    specs.append(
        ConstraintSpec(
            id="H4",
            level=HARD,
            title="审批订单前须完成信用检查",
            formal="precedence(CC, AO)",
            control="信用控制",
            weight=0.0,
            build=lambda: Precedence("H4", required="CC", trigger="AO", activate_activity="CO"),
        )
    )
    specs.append(
        ConstraintSpec(
            id="H5",
            level=HARD,
            title="折扣审批后若改价，须重新审批才能发送报价",
            formal="G(MP -> (-SQ W AD))  [discount > 10%]",
            control="审批后变更控制",
            weight=0.0,
            build=lambda: Reapproval(
                "H5",
                modify="MP",
                approve="AD",
                send="SQ",
                approval_pred=lambda e: _discount_above(e, p) and bool(e.get("approved", True)),
                modify_pred=lambda e: _discount_above(e, p),
                send_pred=lambda e: _discount_above(e, p),
            ),
        )
    )
    specs.append(
        ConstraintSpec(
            id="H6",
            level=HARD,
            title="同一客户累计金额超过阈值时，确认订单前须经订单审批",
            formal="precedence(AO, OC[cum_amount > T])",
            control="授权限额（防拆单）",
            weight=0.0,
            build=lambda: Precedence(
                "H6",
                required="AO",
                trigger="OC",
                key_fn=lambda e: str(e.get("order_id", "_")),
                trigger_pred=lambda e: float(e.get("cum_amount", 0.0)) > p.amount_threshold,
                activate_activity="CO",
                activate_pred=lambda e: float(e.get("projected_cum_amount", e.get("amount", 0.0)))
                > p.amount_threshold,
            ),
        )
    )

    # ---------------- soft constraints: priced deviations ----------------
    specs.append(
        ConstraintSpec(
            id="S1",
            level=SOFT,
            title="收到询价后应在 k 步内发出报价",
            formal=f"bounded response(RI, SQ, {p.response_bound})",
            control="时效",
            weight=1.0,
            build=lambda: BoundedResponse("S1", "RI", "SQ", p.response_bound),
        )
    )
    specs.append(
        ConstraintSpec(
            id="S2",
            level=SOFT,
            title="单个报价改价不超过 2 次",
            formal="absence3(MP)",
            control="定价纪律",
            weight=2.0,
            build=lambda: MaxOccurrence("S2", "MP", p.price_change_limit),
        )
    )
    specs.append(
        ConstraintSpec(
            id="S3",
            level=SOFT,
            title="报价前宜先确认库存",
            formal="precedence(CI, CQ)",
            control="交付风险",
            weight=1.0,
            build=lambda: Precedence("S3", required="CI", trigger="CQ"),
        )
    )
    specs.append(
        ConstraintSpec(
            id="S4",
            level=SOFT,
            title="同一事项的审批申请不宜超过 2 次",
            formal="absence3(RA)",
            control="审批纪律",
            weight=3.0,
            build=lambda: MaxOccurrence("S4", "RA", p.approval_request_limit),
        )
    )

    # ---------------- acceptable flexibility: zero cost ----------------
    specs.append(
        ConstraintSpec(
            id="F1",
            level=FLEX,
            title="SOP 中“先查信用、后查库存”的顺序",
            formal="precedence(CC, CI)",
            control="—",
            weight=0.0,
            build=lambda: Precedence("F1", required="CC", trigger="CI"),
        )
    )
    specs.append(
        ConstraintSpec(
            id="F3",
            level=FLEX,
            title="SOP 中“创建订单后紧接着审批”的紧邻关系",
            formal="chain response(CO, AO)",
            control="—",
            weight=0.0,
            build=lambda: ChainResponse("F3", "CO", "AO"),
        )
    )
    return ConstraintSet(specs)
