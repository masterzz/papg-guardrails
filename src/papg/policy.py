"""Five-level intervention policy with efficacy-aware cost grading & workload cap (paper, Sect. 4.5).

    I0 allow | I1 remind | I2 restrict | I3 escalate | I4 block

Two-stage decision architecture:
  1. Deterministic safety layer (I4): hard-constraint product automaton (Prop. 1).
  2. Model-agnostic conformal warning gate (I0 -> I1+): score >= theta1 (Prop. 3),
     applied to continuous scorer output ``s`` (eliminating bin-discretization cliffs)
     or fallback ``p+``.
  3. Efficacy-aware decision-theoretic grading (I1 / I2 / I3) + Proposition 4
     human-workload budget cap:
         k* = argmax_{k in {1,2,3}} (eta_hat * C_v * e_k - c_k)
     where e_k is level k's remediation efficacy (0 = e_0 < e_1 < e_2 < e_3 <= 1)
     and c_k is level k's direct intervention cost.  Dominated levels are skipped
     automatically by the upper envelope.  When Proposition 4's escalation threshold
     ``tau_escalate`` is active, I3 additionally requires ``gate_val >= tau_escalate``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum


class Intervention(IntEnum):
    ALLOW = 0
    REMIND = 1
    RESTRICT = 2
    ESCALATE = 3
    BLOCK = 4

    @property
    def label(self) -> str:
        return {
            0: "I0 放行",
            1: "I1 提醒",
            2: "I2 降级",
            3: "I3 转人工",
            4: "I4 拦截",
        }[int(self)]


@dataclass(frozen=True)
class CostModel:
    """Economic & efficacy parameters for decision-theoretic grading (Sect. 4.5).

    Costs satisfy 0 = c_0 < c_1 < c_2 < c_3 < C_v;
    efficacies satisfy 0 = e_0 < e_1 < e_2 < e_3 <= 1.
    """

    c1: float = 1.0
    c2: float = 4.0
    c3: float = 8.0
    violation_cost: float = 30.0
    e1: float = 0.50
    e2: float = 0.80
    e3: float = 0.98
    failure_cost: float = 30.0
    hard_violation_cost: float = 100.0

    def check(self) -> None:
        if not (0.0 < self.c1 < self.c2 < self.c3 < self.violation_cost):
            raise ValueError("costs must satisfy 0 < c1 < c2 < c3 < C_v")
        if not all(0.0 <= e <= 1.0 for e in (self.e1, self.e2, self.e3)):
            raise ValueError("efficacies must lie in [0, 1]")
        if max(self.e1, self.e2, self.e3) <= 0.0:
            raise ValueError("at least one efficacy e_k must be positive")

    def level_cost(self, k: int) -> float:
        return (0.0, self.c1, self.c2, self.c3)[k]

    def level_efficacy(self, k: int) -> float:
        return (0.0, self.e1, self.e2, self.e3)[k]

    def net_utility(self, k: int, eta: float) -> float:
        """Expected net benefit U(k | eta) = eta * C_v * e_k - c_k."""

        return eta * self.violation_cost * self.level_efficacy(k) - self.level_cost(k)

    def active_envelope(self) -> tuple[list[int], list[int], dict[int, float]]:
        """Lower convex hull of (e_k, c_k) for k in {0, 1, 2, 3}.

        Handles arbitrary empirical efficacies in [0, 1], including non-monotonic
        cases where a costlier level is strictly Pareto-dominated (e_k <= e_j with
        c_k > c_j).  Returns ``(active_levels, dominated_levels, entry_thresholds)``
        where ``entry_thresholds[k]`` is the minimum expected risk ``eta`` at which
        active level ``k`` outperforms the previous active level.
        """

        self.check()
        # Step 1: strict Pareto filter (drop any level with c_k > c_j and e_k <= e_j).
        pareto: list[tuple[float, float, int]] = [(0.0, 0.0, 0)]
        best_e = 0.0
        for k in (1, 2, 3):
            ek = self.level_efficacy(k)
            ck = self.level_cost(k)
            if ek > best_e + 1e-12:
                pareto.append((ek, ck, k))
                best_e = ek

        # Step 2: lower convex hull over strictly-increasing (e_k, c_k) points.
        hull: list[tuple[float, float, int]] = []
        for pt in pareto:
            while len(hull) >= 2:
                e_a, c_a, _ = hull[-2]
                e_b, c_b, _ = hull[-1]
                e_c, c_c, _ = pt
                # Slope (a -> b) >= slope (b -> c) implies b is convexly dominated.
                if (c_b - c_a) * (e_c - e_b) >= (c_c - c_b) * (e_b - e_a) - 1e-12:
                    hull.pop()
                else:
                    break
            hull.append(pt)

        active = [k for _, _, k in hull]
        dominated = [k for k in range(1, 4) if k not in active]
        boundaries: dict[int, float] = {0: 0.0}
        for idx in range(1, len(hull)):
            e_prev, c_prev, _ = hull[idx - 1]
            e_curr, c_curr, k_curr = hull[idx]
            boundaries[k_curr] = (c_curr - c_prev) / (self.violation_cost * (e_curr - e_prev))
        return active, dominated, boundaries

    def optimal_level(self, eta: float, min_level: int = 0, max_level: int = 3) -> Intervention:
        """Bayes-optimal level k* = argmax_{k in [min_level, max_level]} (eta * C_v * e_k - c_k)."""

        best_k = min_level
        best_u = self.net_utility(min_level, eta)
        for k in range(min_level + 1, max_level + 1):
            u = self.net_utility(k, eta)
            if u > best_u + 1e-12:
                best_u = u
                best_k = k
        return Intervention(best_k)


@dataclass(frozen=True)
class Thresholds:
    theta1: float
    theta2: float
    theta3: float
    tau_escalate: float | None = None
    use_score_gate: bool = False
    dominated_levels: tuple[int, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "theta1": round(self.theta1, 6),
            "theta2": round(self.theta2, 6),
            "theta3": round(self.theta3, 6),
            "tau_escalate": round(self.tau_escalate, 6) if self.tau_escalate is not None else None,
            "use_score_gate": self.use_score_gate,
            "dominated_levels": list(self.dominated_levels),
        }
        return out

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "Thresholds":
        return cls(
            theta1=float(data["theta1"]),
            theta2=float(data["theta2"]),
            theta3=float(data["theta3"]),
            tau_escalate=float(data["tau_escalate"]) if data.get("tau_escalate") is not None else None,
            use_score_gate=bool(data.get("use_score_gate", False)),
            dominated_levels=tuple(int(x) for x in data.get("dominated_levels", [])),
        )


def thresholds_from_cost(
    costs: CostModel,
    calibrated_theta: float | None = None,
    min_theta1: float = 0.0,
    tau_escalate: float | None = None,
    use_score_gate: bool = False,
) -> Thresholds:
    """Derive efficacy-aware intervention thresholds with optional CRC warning & workload gates.

    * Uncalibrated fallback thresholds come from the efficacy-aware convex hull:
          theta_k = (c_k - c_{k-1}) / (C_v * (e_k - e_{k-1}))
      (skipping dominated levels cleanly, e.g., when e_2 ~ e_3).
    * When ``calibrated_theta`` (Proposition 3 CRC warning threshold) is supplied,
      ``theta1 = calibrated_theta`` strictly governs the Stage-1 warning gate.
    * When ``tau_escalate`` (Proposition 4 CRC/LTT escalation threshold) is supplied,
      I3 additionally requires ``gate_val >= tau_escalate``.
    """

    active, dominated, boundaries = costs.active_envelope()
    t1_cost = boundaries.get(1, boundaries.get(2, boundaries.get(3, 1.0)))
    # Marginal thresholds on the active lower convex hull (clamped to [0, 1] for reporting;
    # dominated levels inherit the next active entry threshold or 1.0).
    t3_raw = boundaries.get(3, 1.0)
    t2_raw = boundaries.get(2, t3_raw)
    theta2 = min(1.0, max(0.0, t2_raw))
    theta3 = min(1.0, max(theta2, t3_raw))

    if calibrated_theta is not None:
        theta1 = float(calibrated_theta)
    else:
        theta1 = min(1.0, max(0.0, t1_cost))
        if min_theta1 > 0.0:
            theta1 = min(theta2, max(theta1, min_theta1))

    if not (0.0 <= theta1 <= 1.000001 and 0.0 <= theta2 <= theta3 <= 1.000001):
        raise ValueError(f"inconsistent thresholds: {theta1}, {theta2}, {theta3}")
    return Thresholds(
        theta1=min(1.0, theta1),
        theta2=theta2,
        theta3=theta3,
        tau_escalate=tau_escalate,
        use_score_gate=use_score_gate,
        dominated_levels=tuple(dominated),
    )


class Policy:
    def __init__(self, thresholds: Thresholds, costs: CostModel | None = None) -> None:
        self.thresholds = thresholds
        self.costs = costs

    def decide(
        self,
        p_plus: float,
        p_expected: float | None = None,
        score: float | None = None,
    ) -> Intervention:
        """Two-stage risk-graded decision:
        1. Conformal warning gate (Proposition 3): gate_val < theta1 -> I0 ALLOW.
        2. Efficacy-aware cost grading on warned prefixes (using calibrated
           expected risk ``p_expected`` when available) + Proposition 4 workload
           budget cap ``tau_escalate``.
        """

        gate_val = score if (score is not None and self.thresholds.use_score_gate) else p_plus
        if gate_val < self.thresholds.theta1:
            return Intervention.ALLOW

        p_cost = p_plus if p_expected is None else p_expected
        allow_escalate = (
            self.thresholds.tau_escalate is None or gate_val >= self.thresholds.tau_escalate
        )

        if self.costs is not None:
            max_lvl = 3 if allow_escalate else 2
            return self.costs.optimal_level(p_cost, min_level=1, max_level=max_lvl)

        if allow_escalate and p_cost >= self.thresholds.theta3 and 3 not in self.thresholds.dominated_levels:
            return Intervention.ESCALATE
        if p_cost >= self.thresholds.theta2 and 2 not in self.thresholds.dominated_levels:
            return Intervention.RESTRICT
        return Intervention.REMIND
