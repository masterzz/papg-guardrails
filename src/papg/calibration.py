"""Model-agnostic finite-sample risk bounds, CRC, LTT joint control, and ACI (paper, Sect. 4.4).

Implements Propositions 2, 3, and 4:
  * Proposition 2: binned Clopper-Pearson upper bounds p+_b with Bonferroni
    delta_conf / B + isotonic upper envelope + PAVA isotonic expected risk eta_b.
  * Proposition 3: split-conformal risk control (CRC) warning threshold tau_1
    applied directly to continuous scorer outputs (eliminating bin-discretization
    cliffs) so E[L_{m+1}(tau_1)] <= alpha tightly.
  * Proposition 4: joint timeliness (<= alpha) and human-escalation workload
    budget (<= beta) control via:
      (a) decoupled CRC escalation threshold tau_3 (zero extra split, marginal
          guarantee E[W_{n+1}] <= beta), and
      (b) Learn-then-Test (LTT, Angelopoulos et al. 2025) exact binomial IUT +
          Holm-Bonferroni FWER control at level delta_ltt (high-probability
          simultaneous guarantee).
  * Online drift adaptation: Adaptive Conformal Inference (ACI, Gibbs & Candes
    2021) for distribution-shift stress testing.

Zero external dependencies: incomplete beta, quantiles, and exact binomial CDFs
are computed directly via Lentz's continued fraction and bisection.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from typing import Sequence

from .policy import CostModel, Thresholds, thresholds_from_cost


# --------------------------------------------------------------------- beta funcs
def _betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 3e-12) -> float:
    """Continued fraction for the incomplete beta function (Lentz's method)."""

    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""

    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_beta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(ln_beta + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - math.exp(
        ln_beta + b * math.log1p(-x) + a * math.log(x)
    ) * _betacf(b, a, 1.0 - x) / b


def beta_ppf(q: float, a: float, b: float, tol: float = 1e-10) -> float:
    """Inverse regularized incomplete beta by bisection."""

    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if betainc(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return (lo + hi) / 2.0


def clopper_pearson_upper(k: int, n: int, delta: float) -> float:
    """Exact one-sided (1 - delta) upper confidence bound for a binomial rate."""

    if n <= 0 or k >= n:
        return 1.0
    return beta_ppf(1.0 - delta, k + 1, n - k)


def binomial_cdf(k: int, n: int, p: float) -> float:
    """Exact lower-tail probability P(Bin(n, p) <= k) = I_{1-p}(n-k, k+1)."""

    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    return betainc(float(n - k), float(k + 1), 1.0 - p)


def _pava_isotonic(values: Sequence[float], weights: Sequence[int]) -> list[float]:
    """Pool-Adjacent-Violators Algorithm (weighted non-decreasing isotonic regression)."""

    blocks: list[list[float]] = []  # [weighted_sum, total_weight, start_idx, end_idx]
    for idx, (v, w) in enumerate(zip(values, weights)):
        wt = float(max(1, w))
        blocks.append([v * wt, wt, idx, idx])
        while len(blocks) >= 2:
            prev_mean = blocks[-2][0] / blocks[-2][1]
            curr_mean = blocks[-1][0] / blocks[-1][1]
            if prev_mean > curr_mean:
                last = blocks.pop()
                blocks[-1][0] += last[0]
                blocks[-1][1] += last[1]
                blocks[-1][3] = last[3]
            else:
                break
    out = [0.0] * len(values)
    for wsum, wt, start, end in blocks:
        m = wsum / wt
        for i in range(int(start), int(end) + 1):
            out[i] = m
    return out


# --------------------------------------------------------------------- binning
@dataclass
class BinnedUpperBounds:
    """Proposition 2: per-bin conservative risk upper bounds p+ and isotonic expected risk eta."""

    num_bins: int = 10
    delta: float = 0.05
    min_bin_size: int = 20
    edges: list[float] = field(default_factory=list)
    upper: list[float] = field(default_factory=list)
    expected: list[float] = field(default_factory=list)
    counts: list[int] = field(default_factory=list)
    positives: list[int] = field(default_factory=list)

    def fit(
        self,
        scores: Sequence[float],
        labels: Sequence[int],
        edge_scores: Sequence[float] | None = None,
    ) -> "BinnedUpperBounds":
        if len(scores) != len(labels):
            raise ValueError("scores and labels must have equal length")
        source = sorted(edge_scores if edge_scores is not None else scores)
        n = len(source)
        self.edges = [0.0]
        for b in range(1, self.num_bins):
            idx = min(n - 1, int(round(b * n / self.num_bins)))
            self.edges.append(source[idx])
        self.edges.append(1.0)
        refined: list[float] = [self.edges[0]]
        for i in range(len(self.edges) - 1):
            lo, hi = self.edges[i], self.edges[i + 1]
            if hi - lo > 0.20 and n > 2:
                in_interval = [v for v in source if lo < v < hi]
                if len(in_interval) >= 4:
                    mid_val = in_interval[len(in_interval) // 2]
                    if mid_val - lo > 0.03 and hi - mid_val > 0.03:
                        refined.append(mid_val)
            refined.append(hi)
        self.edges = sorted(set(refined))
        if len(self.edges) < 2:
            self.edges = [0.0, 1.0]

        if edge_scores is not None and len(edge_scores) > 0:
            # Strict Proposition 2 measurability: determine bin merging and final B'
            # solely from D_train (edge_scores) density scaled to fixed n_cal = len(scores),
            # strictly BEFORE inspecting any score or label in D_bin.
            self._merge_edges_from_reference(source, n_cal=len(scores))
            bins = len(self.edges) - 1
            self.counts = [0] * bins
            self.positives = [0] * bins
            for score, label in zip(scores, labels):
                b = self._bin_index(score)
                self.counts[b] += 1
                self.positives[b] += int(label)
        else:
            bins = len(self.edges) - 1
            self.counts = [0] * bins
            self.positives = [0] * bins
            for score, label in zip(scores, labels):
                b = self._bin_index(score)
                self.counts[b] += 1
                self.positives[b] += int(label)
            self._merge_small_bins()

        # Bonferroni over the (pre-determined) bins: delta/B' per bin, followed by
        # isotonic upper-envelope (cumulative maximum) so p+ is non-decreasing.
        # Raising upper bounds monotonically preserves simultaneous coverage >= 1 - delta.
        bins = len(self.counts)
        raw_upper = [
            clopper_pearson_upper(self.positives[b], self.counts[b], self.delta / bins)
            for b in range(bins)
        ]
        self.upper = []
        running_max = 0.0
        for u in raw_upper:
            running_max = max(running_max, u)
            self.upper.append(running_max)

        # PAVA isotonic calibrated expected risk eta_b (for efficacy-aware cost grading C3).
        nonempty_idx = [b for b in range(bins) if self.counts[b] > 0]
        if nonempty_idx:
            ne_emp = [self.positives[b] / self.counts[b] for b in nonempty_idx]
            ne_wt = [self.counts[b] for b in nonempty_idx]
            ne_pava = _pava_isotonic(ne_emp, ne_wt)
            self.expected = [0.0] * bins
            for pos, b in enumerate(nonempty_idx):
                self.expected[b] = ne_pava[pos]
            # Fill any empty bin (only possible under extreme small-n) monotonically from neighbors.
            last_val = ne_pava[0]
            for b in range(bins):
                if self.counts[b] > 0:
                    last_val = self.expected[b]
                else:
                    self.expected[b] = last_val
        else:
            self.expected = list(self.upper)
        return self

    def _merge_edges_from_reference(self, ref_scores: Sequence[float], n_cal: int) -> None:
        """Pool adjacent bins whose expected D_bin count (from D_train density) < min_bin_size."""

        nb = len(self.edges) - 1
        if nb <= 1:
            return
        ref_counts = [0] * nb
        for s in ref_scores:
            ref_counts[self._bin_index(s)] += 1
        scale = float(n_cal) / max(1, len(ref_scores))
        exp_counts = [c * scale for c in ref_counts]

        groups: list[tuple[int, int, float, float]] = []
        start = 0
        acc = 0.0
        for b, ec in enumerate(exp_counts):
            acc += ec
            last = b == nb - 1
            wide_step = (b + 1 < nb) and (self.edges[b + 2] - self.edges[b + 1] > 0.20)
            if acc >= self.min_bin_size or last:
                groups.append((start, b, acc, self.edges[b + 1]))
                start = b + 1
                acc = 0.0
            elif wide_step and groups:
                prev = groups[-1]
                groups[-1] = (prev[0], b, prev[2] + acc, self.edges[b + 1])
                start = b + 1
                acc = 0.0
        if len(groups) > 1 and groups[0][2] < self.min_bin_size:
            first = groups.pop(0)
            second = groups[0]
            groups[0] = (first[0], second[1], first[2] + second[2], second[3])
        if len(groups) > 1 and groups[-1][2] < self.min_bin_size:
            tail = groups.pop()
            prev = groups[-1]
            groups[-1] = (prev[0], tail[1], prev[2] + tail[2], tail[3])
        self.edges = [self.edges[0]] + [g[3] for g in groups]

    def noise_floor(self, max_empirical_rate: float = 0.05) -> float:
        """Statistical resolution floor: upper bound of near-zero-rate bins."""

        if not self.upper:
            return 0.0
        floor = self.upper[0]
        for u, n, k in zip(self.upper, self.counts, self.positives):
            if n > 0 and (k / n) <= max_empirical_rate:
                floor = max(floor, u)
            else:
                break
        return floor

    def _merge_small_bins(self) -> None:
        """Pool adjacent bins with fewer than ``min_bin_size`` calibration cases."""

        if not self.counts:
            return
        groups: list[tuple[int, int, int, int, float]] = []
        start = 0
        acc_n = 0
        acc_k = 0
        for b, (count, positive) in enumerate(zip(self.counts, self.positives)):
            acc_n += count
            acc_k += positive
            last = b == len(self.counts) - 1
            wide_step = (b + 1 < len(self.counts)) and (self.edges[b + 2] - self.edges[b + 1] > 0.20)
            if acc_n >= self.min_bin_size or last:
                groups.append((start, b, acc_n, acc_k, self.edges[b + 1]))
                start = b + 1
                acc_n = 0
                acc_k = 0
            elif wide_step and groups:
                prev = groups[-1]
                groups[-1] = (prev[0], b, prev[2] + acc_n, prev[3] + acc_k, self.edges[b + 1])
                start = b + 1
                acc_n = 0
                acc_k = 0
        if len(groups) > 1 and groups[0][2] < self.min_bin_size:
            first = groups.pop(0)
            second = groups[0]
            groups[0] = (first[0], second[1], first[2] + second[2], first[3] + second[3], second[4])
        if len(groups) > 1 and groups[-1][2] < self.min_bin_size:
            tail = groups.pop()
            prev = groups[-1]
            groups[-1] = (prev[0], tail[1], prev[2] + tail[2], prev[3] + tail[3], tail[4])
        new_edges = [self.edges[0]]
        new_counts: list[int] = []
        new_positives: list[int] = []
        for _, end, count, positive, edge in groups:
            new_edges.append(edge)
            new_counts.append(count)
            new_positives.append(positive)
        self.edges = new_edges
        self.counts = new_counts
        self.positives = new_positives

    def _bin_index(self, score: float) -> int:
        for b in range(len(self.edges) - 1):
            if score <= self.edges[b + 1]:
                return b
        return len(self.edges) - 2

    def upper_for(self, score: float) -> float:
        if not self.upper:
            return 1.0
        return self.upper[self._bin_index(score)]

    def expected_for(self, score: float) -> float:
        if not self.expected:
            return self.upper_for(score)
        return self.expected[self._bin_index(score)]

    @property
    def bin_count(self) -> int:
        return len(self.upper)

    def to_dict(self) -> dict[str, object]:
        return {
            "num_bins": self.num_bins,
            "delta": self.delta,
            "edges": self.edges,
            "upper": self.upper,
            "expected": self.expected,
            "counts": self.counts,
            "positives": self.positives,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "BinnedUpperBounds":
        b = cls(num_bins=int(data.get("num_bins", 10)), delta=float(data.get("delta", 0.05)))
        b.edges = [float(x) for x in data["edges"]]
        b.upper = [float(x) for x in data["upper"]]
        b.expected = [float(x) for x in data.get("expected", data["upper"])]
        b.counts = [int(x) for x in data["counts"]]
        b.positives = [int(x) for x in data["positives"]]
        return b


# ------------------------------------------------------- conformal risk control
def conformal_warning_threshold(
    case_scores: Sequence[Sequence[float]],
    first_attempt: Sequence[int | None],
    alpha: float,
    ell: int = 1,
) -> float:
    """Proposition 3: largest threshold tau_1 whose split-CRC untimely-warning rate <= alpha.

    Works on either continuous scorer outputs s_{i,t} (recommended: avoids discrete
    bin-jump conservatism) or binned bounds p+_{i,t}.
    """

    eligible = [
        scores[: max(0, t - ell)]
        for scores, t in zip(case_scores, first_attempt)
        if t is not None and t > ell
    ]
    m = len(eligible)
    if m == 0:
        return 1.0
    if alpha < 1.0 / (m + 1):
        raise ValueError(
            f"alpha={alpha} is below 1/(m+1)={1.0 / (m + 1):.4f}; collect more cases or raise alpha"
        )
    sorted_max = sorted(max(scores, default=0.0) for scores in eligible)
    candidates = sorted(set(sorted_max) | {0.0, 1.0})
    best = 0.0
    for theta in candidates:
        loss = float(bisect.bisect_left(sorted_max, theta))
        if (loss + 1.0) / (m + 1.0) <= alpha + 1e-12:
            best = theta
    return best


def conformal_escalation_threshold(
    all_case_scores: Sequence[Sequence[float]],
    beta: float,
) -> float:
    """Proposition 4 (Decoupled CRC): smallest tau_3 guaranteeing E[W_{n+1}] <= beta.

    Defines upper-bound workload indicator W~_i(tau_3) = 1[max_t s_{i,t} >= tau_3],
    which is independent of tau_1 and dominates actual case-level escalation
    W_i(tau_1, tau_3) <= W~_i(tau_3).  By split-CRC (Angelopoulos et al. ICLR 2024),
    choosing the smallest tau_3 with (sum W~_i(tau_3) + 1) / (n + 1) <= beta
    guarantees E[W_{n+1}(tau_1, tau_3)] <= beta without an extra split.
    """

    n = len(all_case_scores)
    if n == 0 or beta >= 1.0:
        return 0.0
    if beta < 1.0 / (n + 1):
        return 1.0 + 1e-6
    sorted_max = sorted(max(scores, default=0.0) for scores in all_case_scores)
    # Include m + 1e-9 right above every observed maximum for exact right-continuity.
    candidates = sorted({0.0, 1.0 + 1e-6} | {min(1.0 + 1e-6, mx + 1e-9) for mx in sorted_max})
    for tau3 in candidates:
        esc = float(n - bisect.bisect_left(sorted_max, tau3))
        if (esc + 1.0) / (n + 1.0) <= beta + 1e-12:
            return min(1.0 + 1e-6, tau3)
    return 1.0 + 1e-6


def ltt_joint_thresholds(
    all_case_scores: Sequence[Sequence[float]],
    first_attempts: Sequence[int | None],
    alpha: float,
    beta: float,
    delta_ltt: float = 0.05,
    ell: int = 1,
    n_grid_t1: int = 10,
    n_grid_t3: int = 8,
) -> dict[str, object]:
    """Proposition 4B: Learn-then-Test (Angelopoulos et al., AOAS 2025) joint risk control.

    Simultaneously tests:
        H_{lambda,1}: R_1(tau_1) > alpha  (untimely warning rate on violation cases)
        H_{lambda,2}: R_2(tau_1, tau_3) > beta  (case-level escalation rate on all cases)
    via exact binomial p-values + Intersection-Union Test (p_lambda = max(p1, p2)) +
    Holm-Bonferroni FWER control at level delta_ltt over a finite candidate grid Lambda.
    Among certified valid pairs, selects the pair minimizing false-alert burden on
    non-violation cases (highest tau_1, then lowest tau_3).
    """

    n_all = len(all_case_scores)
    if n_all == 0:
        return {"feasible": False, "valid_count": 0, "grid_size": 0, "tau1": None, "tau3": None}

    all_max = [max(s, default=0.0) for s in all_case_scores]
    elig_max = [
        max(s[: max(0, t - ell)], default=0.0)
        for s, t in zip(all_case_scores, first_attempts)
        if t is not None and t > ell
    ]
    non_viol_max = [
        max(s, default=0.0)
        for s, t in zip(all_case_scores, first_attempts)
        if t is None
    ]
    m_elig = len(elig_max)
    if m_elig == 0:
        return {"feasible": False, "valid_count": 0, "grid_size": 0, "tau1": None, "tau3": None}

    def _quantiles(vals: Sequence[float], k: int) -> list[float]:
        sv = sorted(vals)
        if not sv:
            return [0.0, 1.0]
        pts = {0.0}
        for i in range(k):
            idx = min(len(sv) - 1, int(round(i * (len(sv) - 1) / max(1, k - 1))))
            pts.add(sv[idx])
        return sorted(pts)

    grid_t1 = _quantiles(elig_max, n_grid_t1)
    grid_t3 = sorted(set(_quantiles(all_max, n_grid_t3)) | {1.0 + 1e-6})

    candidates: list[tuple[float, float]] = [
        (t1, t3) for t1 in grid_t1 for t3 in grid_t3 if t3 >= t1 - 1e-12
    ]
    if not candidates:
        candidates = [(0.0, 1.0 + 1e-6)]

    p_vals: list[float] = []
    emp_stats: list[tuple[float, float, float]] = []
    for t1, t3 in candidates:
        k1 = sum(1 for mx in elig_max if mx < t1)
        p1 = binomial_cdf(k1, m_elig, alpha)
        k2 = sum(1 for mx in all_max if mx >= t1 and mx >= t3)
        p2 = binomial_cdf(k2, n_all, beta)
        p_vals.append(max(p1, p2))
        fp_rate = (
            sum(1 for mx in non_viol_max if mx >= t1) / len(non_viol_max)
            if non_viol_max
            else 0.0
        )
        emp_stats.append((k1 / m_elig, k2 / n_all, fp_rate))

    # Holm-Bonferroni step-down rejection at level delta_ltt.
    order = sorted(range(len(candidates)), key=lambda idx: p_vals[idx])
    num_c = len(candidates)
    valid_indices: list[int] = []
    for rank, idx in enumerate(order):
        if p_vals[idx] <= delta_ltt / (num_c - rank):
            valid_indices.append(idx)
        else:
            break

    if not valid_indices:
        return {
            "feasible": False,
            "valid_count": 0,
            "grid_size": num_c,
            "min_p": round(min(p_vals), 6),
            "tau1": None,
            "tau3": None,
        }

    # Select valid pair with lowest false-alert rate on non-violation cases (ties: highest tau1, lowest tau3).
    best_idx = min(
        valid_indices,
        key=lambda idx: (emp_stats[idx][2], -candidates[idx][0], candidates[idx][1]),
    )
    best_t1, best_t3 = candidates[best_idx]
    return {
        "feasible": True,
        "valid_count": len(valid_indices),
        "grid_size": num_c,
        "tau1": float(best_t1),
        "tau3": float(min(1.0 + 1e-6, best_t3)),
        "cal_miss_rate": round(emp_stats[best_idx][0], 4),
        "cal_esc_rate": round(emp_stats[best_idx][1], 4),
        "cal_nonviol_alert_rate": round(emp_stats[best_idx][2], 4),
        "p_value": round(p_vals[best_idx], 6),
    }


# ------------------------------------------- Adaptive Conformal Inference (ACI)
class AdaptiveConformalTracker:
    """Online Adaptive Conformal Inference (Gibbs & Candes, NeurIPS 2021).

    Maintains a running effective risk level alpha_t updated after each violation
    case:
        alpha_{t+1} = clip(alpha_t + gamma * (alpha - err_t), 0.005, 0.995)
    and recomputes the empirical quantile threshold over a sliding window of
    recent violation case maxima so long-run untimely warning rate tracks alpha
    even under distribution shift.
    """

    def __init__(
        self,
        alpha: float = 0.10,
        gamma: float = 0.05,
        window: int = 80,
        init_scores: Sequence[float] | None = None,
    ) -> None:
        self.alpha = alpha
        self.alpha_t = alpha
        self.gamma = gamma
        self.window = window
        self.history: list[float] = list(init_scores[-window:]) if init_scores else []

    def current_threshold(self) -> float:
        if not self.history:
            return 0.0
        sv = sorted(self.history)
        m = len(sv)
        q_idx = max(0, min(m - 1, int(math.floor((m + 1) * self.alpha_t)) - 1))
        if self.alpha_t <= 1.0 / (m + 1):
            return 0.0
        return sv[q_idx]

    def update(self, case_pre_max: float) -> tuple[bool, float]:
        """Evaluate current threshold on one observed violation case, then update alpha_t."""

        tau = self.current_threshold()
        missed = case_pre_max < tau
        err = 1.0 if missed else 0.0
        self.alpha_t = min(0.995, max(0.005, self.alpha_t + self.gamma * (self.alpha - err)))
        self.history.append(case_pre_max)
        if len(self.history) > self.window:
            self.history.pop(0)
        return missed, tau


# -------------------------------------------- Model-Agnostic Guarantee Layer
@dataclass
class GuaranteeLayer:
    """Model-agnostic calibration & risk-control layer wrapping ANY scalar risk scorer.

    Combines:
      * Proposition 2: simultaneous binned Clopper-Pearson upper bounds p+ and PAVA eta
      * Proposition 3: continuous-score CRC warning gate tau_1 (E[miss] <= alpha)
      * Proposition 4: decoupled CRC workload cap tau_3 (E[escalation] <= beta)
        + optional Learn-then-Test high-probability joint certificate
      * Section 4.5: efficacy-aware decision-theoretic cost grading
    """

    bounds: BinnedUpperBounds
    theta_hat: float
    tau_escalate: float | None
    thresholds: Thresholds
    ltt_info: dict[str, object] = field(default_factory=dict)
    alpha: float = 0.10
    beta: float = 0.15
    delta: float = 0.05
    ell: int = 1

    def to_dict(self) -> dict[str, object]:
        return {
            "bounds": self.bounds.to_dict(),
            "theta_hat": round(self.theta_hat, 6),
            "tau_escalate": round(self.tau_escalate, 6) if self.tau_escalate is not None else None,
            "thresholds": self.thresholds.as_dict(),
            "ltt_info": self.ltt_info,
            "alpha": self.alpha,
            "beta": self.beta,
            "delta": self.delta,
            "ell": self.ell,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "GuaranteeLayer":
        return cls(
            bounds=BinnedUpperBounds.from_dict(data["bounds"]),
            theta_hat=float(data["theta_hat"]),
            tau_escalate=float(data["tau_escalate"]) if data.get("tau_escalate") is not None else None,
            thresholds=Thresholds.from_dict(data["thresholds"]),
            ltt_info=dict(data.get("ltt_info", {})),
            alpha=float(data.get("alpha", 0.10)),
            beta=float(data.get("beta", 0.15)),
            delta=float(data.get("delta", 0.05)),
            ell=int(data.get("ell", 1)),
        )


def fit_guarantee_layer(
    train_scores: Sequence[float],
    bin_scores: Sequence[float],
    bin_labels: Sequence[int],
    crc_case_scores: Sequence[Sequence[float]],
    crc_first_attempts: Sequence[int | None],
    costs: CostModel,
    alpha: float = 0.10,
    beta: float = 0.15,
    delta: float = 0.05,
    ell: int = 1,
    num_bins: int = 10,
    min_bin_size: int = 20,
    use_workload_cap: bool = True,
) -> GuaranteeLayer:
    """Fit the model-agnostic GuaranteeLayer for any scalar risk scorer s in [0, 1]."""

    bounds = BinnedUpperBounds(num_bins=num_bins, delta=delta, min_bin_size=min_bin_size).fit(
        bin_scores, bin_labels, edge_scores=train_scores
    )
    try:
        theta_hat = conformal_warning_threshold(crc_case_scores, crc_first_attempts, alpha=alpha, ell=ell)
    except ValueError:
        theta_hat = 0.0

    tau_esc = (
        conformal_escalation_threshold(crc_case_scores, beta=beta)
        if use_workload_cap
        else None
    )
    ltt_info = ltt_joint_thresholds(
        crc_case_scores,
        crc_first_attempts,
        alpha=alpha,
        beta=beta,
        delta_ltt=delta,
        ell=ell,
    )
    thresholds = thresholds_from_cost(
        costs,
        calibrated_theta=theta_hat,
        tau_escalate=tau_esc,
        use_score_gate=True,
    )
    return GuaranteeLayer(
        bounds=bounds,
        theta_hat=theta_hat,
        tau_escalate=tau_esc,
        thresholds=thresholds,
        ltt_info=ltt_info,
        alpha=alpha,
        beta=beta,
        delta=delta,
        ell=ell,
    )
