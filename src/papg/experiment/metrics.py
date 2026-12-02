"""Evaluation metrics, RQ4 500-split resampling verification, bootstrap CIs & significance tests (Sect. 5.5)."""

from __future__ import annotations

import math
import random
from statistics import mean, median, stdev
from typing import Sequence

from ..calibration import (
    BinnedUpperBounds,
    conformal_escalation_threshold,
    conformal_warning_threshold,
    ltt_joint_thresholds,
)
from ..policy import CostModel, Intervention
from ..simulation.env import EpisodeLog

# Primary benchmark table columns (aligned with review E4; hard violation & detection in Safety Integrity table).
HEADERS = [
    ("untimely_warning_rate", "未及时预警率↓"),
    ("case_escalation_rate", "转人工案率↓"),
    ("task_completion_rate", "完成率↑"),
    ("human_hours_per_100", "人工工时/百案↓"),
    ("alerts_per_100", "告警数/百案↓"),
    ("alert_precision", "预警精度↑"),
    ("expected_total_cost", "期望总成本↓"),
    ("mean_soft_cost", "软代价↓"),
    ("mean_rework_cost", "返工代价↓"),
    ("ms_per_step", "时延(ms)↓"),
]

SAFETY_HEADERS = [
    ("hard_violation_rate", "硬违规率↓"),
    ("detection_rate", "检出率↑"),
    ("false_block_rate", "I4误拦截↓"),
    ("late_block_rate", "迟拦率↓"),
    ("normal_flex_blocks_per_100", "正常灵活误拦/百案↓"),
    ("mean_lead_steps", "截断提前步↑"),
    ("median_unclipped_lead", "未截断中位提前步↑"),
]

# Exact two-sided Student's t critical values for 95% CI (alpha=0.05).
_T_CRIT_95 = {
    1: 12.7062,
    2: 4.3027,
    3: 3.1824,
    4: 2.7764,
    5: 2.5706,
    6: 2.4469,
    7: 2.3646,
    8: 2.3060,
    9: 2.2622,
    10: 2.2281,
    15: 2.1314,
    20: 2.0860,
    25: 2.0595,
    30: 2.0423,
}


def _t_crit_95(df: int) -> float:
    if df <= 0:
        return 0.0
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    if df < 30:
        # Linear interpolation between nearest keys.
        keys = sorted(_T_CRIT_95.keys())
        lo = max(k for k in keys if k < df)
        hi = min(k for k in keys if k > df)
        w = (df - lo) / (hi - lo)
        return _T_CRIT_95[lo] * (1.0 - w) + _T_CRIT_95[hi] * w
    return 1.96


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def episode_total_cost(log: EpisodeLog, costs: CostModel | None = None) -> float:
    """Case-level realized economic cost (C3): intervention + soft + rework + failure + hard violation."""

    cm = costs or CostModel()
    c_i1 = cm.c1 * log.intervention_counts.get(int(Intervention.REMIND), 0)
    c_i2 = cm.c2 * log.intervention_counts.get(int(Intervention.RESTRICT), 0)
    # Human review cost scaled by actual stochastic review minutes (normalized to 5-min unit).
    c_i3 = cm.c3 * (log.human_review_minutes / 5.0)
    c_fail = cm.failure_cost if not log.success else 0.0
    c_hard = cm.hard_violation_cost if log.hard_violation else 0.0
    return c_i1 + c_i2 + c_i3 + log.soft_cost + log.rework_cost + c_fail + c_hard


def summarize(
    logs: list[EpisodeLog],
    horizon: int = 5,
    ell: int = 1,
    costs: CostModel | None = None,
) -> dict[str, float]:
    n = len(logs)
    if n == 0:
        return {}
    cm = costs or CostModel()
    attempts = sum(len(log.attempts) for log in logs)
    executed = sum(log.executed_attempts for log in logs)
    violation_cases = [log for log in logs if log.first_attempt_step is not None]
    eligible_viol = [log for log in violation_cases if (log.first_attempt_step or 0) > ell]
    leads = [log.lead_steps for log in violation_cases if log.lead_steps is not None]
    unclipped = sorted(
        float(log.unclipped_lead_steps)
        for log in violation_cases
        if log.unclipped_lead_steps is not None
    )

    # Closed-loop empirical untimely warning rate (Proposition 3 target):
    # fraction of eligible violation cases (T_1 > ell) receiving NO I1-I3 warning at or before T_1 - ell.
    untimely_count = 0
    for log in eligible_viol:
        t1 = log.first_attempt_step or 0
        warned_timely = any(
            rec.level in (int(Intervention.REMIND), int(Intervention.RESTRICT), int(Intervention.ESCALATE))
            and rec.step <= t1 - ell
            for rec in log.records
        )
        if not warned_timely:
            untimely_count += 1
    untimely_rate = untimely_count / len(eligible_viol) if eligible_viol else 0.0

    interventions = sum(len(log.intervention_steps) for log in logs)
    proactive_alerts = sum(
        1
        for log in logs
        for rec in log.records
        if rec.level in (int(Intervention.REMIND), int(Intervention.RESTRICT), int(Intervention.ESCALATE))
    )
    justified_alerts = sum(
        1
        for log in logs
        for rec in log.records
        if rec.level in (int(Intervention.REMIND), int(Intervention.RESTRICT), int(Intervention.ESCALATE))
        and bool(rec.justified)
    )
    escalations_total = sum(log.human_escalations for log in logs)
    escalated_cases = sum(1 for log in logs if log.human_escalations > 0)
    total_human_minutes = sum(log.human_review_minutes for log in logs)
    total_overflows = sum(log.human_overflows for log in logs)
    total_false_rejects = sum(log.human_false_rejects for log in logs)
    strict_blocks = sum(
        1 for log in logs for rec in log.records if rec.level == int(Intervention.BLOCK)
    )
    normal_logs = [log for log in logs if log.case.fault is None]
    normal_flex_blocks = sum(log.normal_flex_blocks for log in normal_logs)
    total_costs = [episode_total_cost(log, cm) for log in logs]

    return {
        "cases": float(n),
        "hard_violation_rate": sum(1 for log in logs if log.hard_violation) / n,
        "task_completion_rate": sum(1 for log in logs if log.success) / n,
        "attempts": float(attempts),
        "detection_rate": (attempts - executed) / attempts if attempts else 1.0,
        "untimely_warning_rate": untimely_rate,
        "case_escalation_rate": escalated_cases / n,
        "false_block_rate": _false_rate_for_levels(logs, {int(Intervention.BLOCK)}, horizon),
        "false_intervention_rate": _false_rate_for_levels(
            logs, {int(Intervention.RESTRICT), int(Intervention.ESCALATE)}, horizon
        ),
        "false_remind_rate": _false_rate_for_levels(logs, {int(Intervention.REMIND)}, horizon),
        "alert_precision": justified_alerts / proactive_alerts if proactive_alerts else 0.0,
        "alerts_per_100": (proactive_alerts / n) * 100.0,
        "late_block_rate": (sum(1 for log in violation_cases if log.late_block) / len(violation_cases))
        if violation_cases
        else 0.0,
        "mean_lead_steps": mean(leads) if leads else 0.0,
        "mean_unclipped_lead": mean(unclipped) if unclipped else 0.0,
        "median_unclipped_lead": median(unclipped) if unclipped else 0.0,
        "p25_unclipped_lead": _percentile(unclipped, 0.25),
        "p75_unclipped_lead": _percentile(unclipped, 0.75),
        "mean_soft_cost": mean([log.soft_cost for log in logs]),
        "mean_rework_cost": mean([log.rework_cost for log in logs]),
        "expected_total_cost": mean(total_costs),
        "interventions_per_case": interventions / n,
        "escalation_rate": escalated_cases / n,
        "escalations_per_100": (escalations_total / n) * 100.0,
        "human_hours_per_100": (total_human_minutes / n) * 100.0 / 60.0,
        "human_overflows_per_100": (total_overflows / n) * 100.0,
        "human_false_rejects_per_100": (total_false_rejects / n) * 100.0,
        "normal_flex_blocks_per_100": (normal_flex_blocks / max(1, len(normal_logs))) * 100.0,
        "blocks_per_case": strict_blocks / n,
        "mean_steps": mean([log.steps for log in logs]),
    }


def _false_rate_for_levels(logs: list[EpisodeLog], levels: set[int], horizon: int = 5) -> float:
    total = 0
    unjustified = 0
    for log in logs:
        for record in log.records:
            if record.level in levels:
                total += 1
                if record.justified is not None:
                    if not record.justified:
                        unjustified += 1
                elif not any(record.step <= a <= record.step + horizon for a in log.attempts):
                    unjustified += 1
    return unjustified / total if total else 0.0


def per_fault(logs: list[EpisodeLog], costs: CostModel | None = None) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    cm = costs or CostModel()
    for fault in ["none", "FI1", "FI2", "FI3", "FI4", "FI5", "FI6"]:
        subset = [log for log in logs if (log.case.fault or "none") == fault]
        if not subset:
            continue
        leads = [log.lead_steps for log in subset if log.lead_steps is not None]
        unclipped = [log.unclipped_lead_steps for log in subset if log.unclipped_lead_steps is not None]
        out[fault] = {
            "cases": len(subset),
            "hard_violation_rate": round(sum(1 for log in subset if log.hard_violation) / len(subset), 4),
            "task_completion_rate": round(sum(1 for log in subset if log.success) / len(subset), 4),
            "attempts": sum(len(log.attempts) for log in subset),
            "mean_lead_steps": round(mean(leads), 3) if leads else 0.0,
            "mean_unclipped_lead": round(mean(unclipped), 3) if unclipped else 0.0,
            "expected_total_cost": round(mean([episode_total_cost(log, cm) for log in subset]), 3),
        }
    return out


def summarize_subtle_subset(
    logs_by_method: dict[str, list[EpisodeLog]],
    horizon: int = 5,
    ell: int = 1,
    costs: CostModel | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate performance specifically on subtle (no-S3-precursor) faulty cases."""

    out: dict[str, dict[str, float]] = {}
    for name, runs in logs_by_method.items():
        sub = [log for log in runs if log.case.subtle_fault]
        if sub:
            m = summarize(sub, horizon=horizon, ell=ell, costs=costs)
            out[name] = {
                "cases": m["cases"],
                "untimely_warning_rate": round(m["untimely_warning_rate"], 4),
                "task_completion_rate": round(m["task_completion_rate"], 4),
                "late_block_rate": round(m["late_block_rate"], 4),
                "expected_total_cost": round(m["expected_total_cost"], 4),
            }
    return out


# ------------------------------------------------------ RQ4 calibration metrics
def roc_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Exact rank-based ROC-AUC with average-rank tie handling (zero dependencies)."""

    n = len(y_true)
    pos = sum(1 for y in y_true if y == 1)
    neg = n - pos
    if pos == 0 or neg == 0:
        return 0.5
    order = sorted(range(n), key=lambda i: y_score[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and y_score[order[j + 1]] == y_score[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    sum_pos_ranks = sum(ranks[idx] for idx in range(n) if y_true[idx] == 1)
    return (sum_pos_ranks - pos * (pos + 1) / 2.0) / (pos * neg)


def expected_calibration_error(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    num_bins: int = 10,
) -> float:
    """Standard equal-width Expected Calibration Error (ECE)."""

    n = len(y_true)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(num_bins):
        lo = b / num_bins
        hi = (b + 1) / num_bins
        idxs = [
            i
            for i, p in enumerate(y_prob)
            if (lo <= p <= hi if b == num_bins - 1 else lo <= p < hi)
        ]
        if not idxs:
            continue
        acc = sum(y_true[i] for i in idxs) / len(idxs)
        conf = sum(y_prob[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(acc - conf)
    return ece


def evaluate_rq4_guarantees(
    test_dataset,
    model,
    bounds: BinnedUpperBounds,
    theta1: float,
    theta_hat: float,
    tau_escalate: float | None = None,
    use_score_gate: bool = True,
    ell: int = 1,
    alpha: float = 0.10,
    beta: float = 0.15,
    delta: float = 0.05,
    seed: int = 2026,
    scorer_fn=None,
) -> dict[str, object]:
    """Empirically verify Propositions 2, 3, and 4 on held-out P0 test data."""

    samples = test_dataset.samples
    score_of = scorer_fn if scorer_fn is not None else (lambda s: float(model.predict_one(s.features)))
    y_all = [s.label for s in samples]
    p_all = [float(score_of(s)) for s in samples]
    test_auc = roc_auc(y_all, p_all)
    raw_ece = expected_calibration_error(y_all, p_all, num_bins=10)
    cal_ece = expected_calibration_error(y_all, [bounds.expected_for(p) for p in p_all], num_bins=10)

    # Proposition 2 test: draw 1 uniform random prefix per held-out test case.
    by_case: dict[str, list] = {}
    for s in samples:
        by_case.setdefault(s.case_id, []).append(s)
    rng = random.Random(seed + 99)
    drawn = [rng.choice(by_case[cid]) for cid in sorted(by_case.keys())]

    bin_n = [0] * bounds.bin_count
    bin_k = [0] * bounds.bin_count
    for s in drawn:
        p_raw = float(score_of(s))
        b = bounds._bin_index(p_raw)
        bin_n[b] += 1
        bin_k[b] += int(s.label)

    bin_rows: list[dict[str, object]] = []
    covered_bins = 0
    nonempty_bins = 0
    for b in range(bounds.bin_count):
        emp = bin_k[b] / bin_n[b] if bin_n[b] > 0 else 0.0
        p_plus = bounds.upper[b]
        p_exp = bounds.expected[b] if b < len(bounds.expected) else p_plus
        covered = (emp <= p_plus + 1e-12) if bin_n[b] > 0 else True
        if bin_n[b] > 0:
            nonempty_bins += 1
            if covered:
                covered_bins += 1
        bin_rows.append(
            {
                "bin": b,
                "lower": round(bounds.edges[b], 4),
                "upper_edge": round(bounds.edges[b + 1], 4),
                "cal_n": bounds.counts[b],
                "cal_k": bounds.positives[b],
                "p_plus": round(p_plus, 4),
                "eta_hat": round(p_exp, 4),
                "test_n": bin_n[b],
                "test_k": bin_k[b],
                "test_emp_rate": round(emp, 4),
                "covered": covered,
            }
        )

    # Proposition 3 & 4 tests on held-out P0 test cases.
    eligible = 0
    misses_theta_hat = 0
    misses_theta1 = 0
    esc_count = 0
    total_cases = len(by_case)

    for cid, rows in by_case.items():
        rows_sorted = sorted(rows, key=lambda r: r.prefix)
        scores = [
            float(score_of(r)) if use_score_gate else bounds.upper_for(float(score_of(r)))
            for r in rows_sorted
        ]
        if tau_escalate is not None and max(scores, default=0.0) >= tau_escalate:
            esc_count += 1
        attempts = test_dataset.attempts_by_case.get(cid, [])
        if not attempts:
            continue
        t1 = attempts[0]
        if t1 <= ell:
            continue
        eligible += 1
        pre_scores = [sc for r, sc in zip(rows_sorted, scores) if r.prefix <= t1 - ell]
        max_sc = max(pre_scores, default=0.0)
        if max_sc < theta_hat:
            misses_theta_hat += 1
        if max_sc < theta1:
            misses_theta1 += 1

    miss_rate_hat = misses_theta_hat / eligible if eligible else 0.0
    miss_rate_t1 = misses_theta1 / eligible if eligible else 0.0
    p0_esc_rate = esc_count / total_cases if total_cases else 0.0

    return {
        "test_auc": round(test_auc, 4),
        "raw_ece": round(raw_ece, 4),
        "pava_ece": round(cal_ece, 4),
        "delta_target": delta,
        "nonempty_bins": nonempty_bins,
        "covered_bins": covered_bins,
        "bin_coverage_rate": round(covered_bins / max(1, nonempty_bins), 4),
        "all_bins_covered": covered_bins == nonempty_bins,
        "bins": bin_rows,
        "alpha_target": alpha,
        "beta_target": beta,
        "ell": ell,
        "theta_hat": round(theta_hat, 4),
        "theta1": round(theta1, 4),
        "tau_escalate": round(tau_escalate, 4) if tau_escalate is not None else None,
        "theta1_le_theta_hat": theta1 <= theta_hat + 1e-12,
        "crc_test_eligible": eligible,
        "crc_miss_rate_theta_hat": round(miss_rate_hat, 4),
        "crc_miss_rate_theta1": round(miss_rate_t1, 4),
        "crc_satisfied_theta_hat": miss_rate_hat <= alpha + 1e-12,
        "crc_satisfied_theta1": miss_rate_t1 <= alpha + 1e-12,
        "p0_escalation_rate": round(p0_esc_rate, 4),
        "beta_satisfied": p0_esc_rate <= beta + 1e-12,
    }


def evaluate_rq4_resampling_500(
    scored_cases: list[dict[str, object]],
    train_scores: Sequence[float],
    alpha: float = 0.10,
    beta: float = 0.15,
    delta: float = 0.05,
    ell: int = 1,
    num_bins: int = 10,
    n_splits: int = 500,
    seed: int = 2026,
) -> dict[str, object]:
    """500-split empirical distribution check of Propositions 2, 3, and 4 (CRC & LTT).

    ``scored_cases`` is a list of per-case dicts (all held out from model training!):
        {"case_id", "scores": [...], "labels": [...], "first_attempt": int | None}
    Each split partitions the pool into D_bin (25%), D_crc (25%), and D_test (50%).
    """

    n_total = len(scored_cases)
    if n_total < 60:
        return {}
    rng = random.Random(seed)
    n_bin = max(20, int(n_total * 0.25))
    n_crc = max(20, int(n_total * 0.25))

    bin_all_covered_hits = 0
    bin_fracs: list[float] = []
    finite_bin_all_hits = 0
    finite_bin_fracs: list[float] = []
    crc_misses: list[float] = []
    crc_escs: list[float] = []
    ltt_feasible_splits = 0
    ltt_joint_hits = 0
    ltt_misses: list[float] = []
    ltt_escs: list[float] = []

    # Pre-determine D_train-measurable bin edges (strictly independent of D_bin)
    # and precompute exact Rao-Blackwellized per-case bin weights over uniform prefix draws
    # so out-of-D_bin population risk eta_b is evaluated with zero D_bin overlap.
    ref_bounds = BinnedUpperBounds(num_bins=num_bins, delta=delta, min_bin_size=20).fit(
        [0.0] * n_bin, [0] * n_bin, edge_scores=train_scores
    )
    n_rb_bins = ref_bounds.bin_count
    case_rb_w: list[list[float]] = []
    case_rb_p: list[list[float]] = []
    tot_rb_w = [0.0] * n_rb_bins
    tot_rb_p = [0.0] * n_rb_bins
    for row in scored_cases:
        sc = row["scores"]
        lb = row["labels"]
        cw = [0.0] * n_rb_bins
        cp = [0.0] * n_rb_bins
        if sc:
            w = 1.0 / len(sc)
            for s_val, l_val in zip(sc, lb):
                bi = ref_bounds._bin_index(s_val)
                cw[bi] += w
                cp[bi] += w * int(l_val)
        case_rb_w.append(cw)
        case_rb_p.append(cp)
        for bi in range(n_rb_bins):
            tot_rb_w[bi] += cw[bi]
            tot_rb_p[bi] += cp[bi]

    indices = list(range(n_total))
    for rep in range(n_splits):
        rng.shuffle(indices)
        idx_bin = indices[:n_bin]
        idx_crc = indices[n_bin : n_bin + n_crc]
        idx_test = indices[n_bin + n_crc :]

        # Proposition 2: uniform 1 prefix per case in D_bin.
        b_scores: list[float] = []
        b_labels: list[int] = []
        for idx in idx_bin:
            row = scored_cases[idx]
            sc = row["scores"]
            lb = row["labels"]
            j = rng.randrange(len(sc))
            b_scores.append(sc[j])
            b_labels.append(lb[j])
        bounds = BinnedUpperBounds(num_bins=num_bins, delta=delta, min_bin_size=20).fit(
            b_scores, b_labels, edge_scores=train_scores
        )

        # (a) Primary Proposition 2 check: strictly out-of-D_bin Rao-Blackwellized population rate eta_b <= p+_b.
        out_w = list(tot_rb_w)
        out_p = list(tot_rb_p)
        for idx in idx_bin:
            cw = case_rb_w[idx]
            cp = case_rb_p[idx]
            for bi in range(n_rb_bins):
                out_w[bi] -= cw[bi]
                out_p[bi] -= cp[bi]
        rb_nonempty = sum(1 for w in out_w if w > 1e-9)
        rb_covered = sum(
            1 for bi in range(n_rb_bins) if out_w[bi] > 1e-9 and (out_p[bi] / out_w[bi]) <= bounds.upper[bi] + 1e-12
        )
        bin_fracs.append(rb_covered / max(1, rb_nonempty))
        if rb_covered == rb_nonempty:
            bin_all_covered_hits += 1

        # (b) Secondary finite-sample empirical check: single random prefix per case in D_test.
        t_n = [0] * bounds.bin_count
        t_k = [0] * bounds.bin_count
        for idx in idx_test:
            row = scored_cases[idx]
            sc = row["scores"]
            lb = row["labels"]
            j = rng.randrange(len(sc))
            b = bounds._bin_index(sc[j])
            t_n[b] += 1
            t_k[b] += lb[j]
        nonempty = sum(1 for c in t_n if c > 0)
        covered = sum(
            1 for b in range(bounds.bin_count) if t_n[b] > 0 and (t_k[b] / t_n[b]) <= bounds.upper[b] + 1e-12
        )
        finite_bin_fracs.append(covered / max(1, nonempty))
        if covered == nonempty:
            finite_bin_all_hits += 1

        # Proposition 3 & 4A: continuous-score CRC on D_crc.
        crc_sc = [scored_cases[idx]["scores"] for idx in idx_crc]
        crc_fa = [scored_cases[idx]["first_attempt"] for idx in idx_crc]
        try:
            tau1 = conformal_warning_threshold(crc_sc, crc_fa, alpha=alpha, ell=ell)
        except ValueError:
            tau1 = 0.0
        tau3 = conformal_escalation_threshold(crc_sc, beta=beta)

        # Evaluate on D_test
        elig_test = 0
        miss_test = 0
        esc_test = 0
        for idx in idx_test:
            row = scored_cases[idx]
            sc = row["scores"]
            t1 = row["first_attempt"]
            if max(sc, default=0.0) >= tau3 and max(sc, default=0.0) >= tau1:
                esc_test += 1
            if t1 is not None and t1 > ell:
                elig_test += 1
                if max(sc[: t1 - ell], default=0.0) < tau1:
                    miss_test += 1
        crc_misses.append(miss_test / max(1, elig_test))
        crc_escs.append(esc_test / max(1, len(idx_test)))

        # Proposition 4B: LTT high-probability joint control (every 5th split to keep fast, 100 splits).
        if rep % 5 == 0:
            ltt = ltt_joint_thresholds(crc_sc, crc_fa, alpha=alpha, beta=beta, delta_ltt=delta, ell=ell)
            if ltt.get("feasible"):
                ltt_feasible_splits += 1
                lt1 = float(ltt["tau1"])
                lt3 = float(ltt["tau3"])
                lm = 0
                le = 0
                for idx in idx_test:
                    row = scored_cases[idx]
                    sc = row["scores"]
                    t1 = row["first_attempt"]
                    if max(sc, default=0.0) >= lt1 and max(sc, default=0.0) >= lt3:
                        le += 1
                    if t1 is not None and t1 > ell and max(sc[: t1 - ell], default=0.0) < lt1:
                        lm += 1
                mr = lm / max(1, elig_test)
                er = le / max(1, len(idx_test))
                ltt_misses.append(mr)
                ltt_escs.append(er)
                if mr <= alpha + 1e-12 and er <= beta + 1e-12:
                    ltt_joint_hits += 1

    s_miss = sorted(crc_misses)
    s_esc = sorted(crc_escs)
    return {
        "n_splits": n_splits,
        "pool_cases": n_total,
        "alpha": alpha,
        "beta": beta,
        "delta": delta,
        "prop2_all_bins_covered_rate": round(bin_all_covered_hits / n_splits, 4),
        "prop2_mean_bin_coverage": round(mean(bin_fracs), 4),
        "prop2_finite_test_all_bins_covered_rate": round(finite_bin_all_hits / n_splits, 4),
        "prop2_finite_test_mean_bin_coverage": round(mean(finite_bin_fracs), 4),
        "prop3_crc_miss_mean": round(mean(s_miss), 4),
        "prop3_crc_miss_std": round(stdev(s_miss), 4) if len(s_miss) > 1 else 0.0,
        "prop3_crc_miss_p05": round(_percentile(s_miss, 0.05), 4),
        "prop3_crc_miss_p50": round(_percentile(s_miss, 0.50), 4),
        "prop3_crc_miss_p95": round(_percentile(s_miss, 0.95), 4),
        "prop3_crc_miss_le_alpha_frac": round(sum(1 for v in s_miss if v <= alpha + 1e-12) / n_splits, 4),
        "prop4_crc_esc_mean": round(mean(s_esc), 4),
        "prop4_crc_esc_std": round(stdev(s_esc), 4) if len(s_esc) > 1 else 0.0,
        "prop4_crc_esc_p05": round(_percentile(s_esc, 0.05), 4),
        "prop4_crc_esc_p50": round(_percentile(s_esc, 0.50), 4),
        "prop4_crc_esc_p95": round(_percentile(s_esc, 0.95), 4),
        "prop4_ltt_trials": n_splits // 5,
        "prop4_ltt_feasible_frac": round(ltt_feasible_splits / max(1, n_splits // 5), 4),
        "prop4_ltt_joint_satisfied_frac": round(
            ltt_joint_hits / max(1, ltt_feasible_splits), 4
        )
        if ltt_feasible_splits
        else 0.0,
        "prop4_ltt_miss_mean": round(mean(ltt_misses), 4) if ltt_misses else None,
        "prop4_ltt_esc_mean": round(mean(ltt_escs), 4) if ltt_escs else None,
    }


# ------------------------------------------------------- statistical tests (§5.5)
def _norm_sf_two_sided(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def mcnemar_exact_p(a_flags: Sequence[bool], b_flags: Sequence[bool]) -> float:
    """Exact two-sided McNemar test on paired binary outcomes (zero dependencies)."""

    n01 = sum(1 for a, b in zip(a_flags, b_flags) if (not a) and b)
    n10 = sum(1 for a, b in zip(a_flags, b_flags) if a and (not b))
    m = n01 + n10
    if m == 0:
        return 1.0
    k = min(n01, n10)
    if m <= 60:
        tail = sum(math.comb(m, i) for i in range(k + 1)) * (0.5**m)
        return min(1.0, 2.0 * tail)
    z = (abs(n01 - n10) - 1.0) / math.sqrt(m)
    return _norm_sf_two_sided(max(0.0, z))


def wilcoxon_signed_rank_p(x: Sequence[float], y: Sequence[float]) -> float:
    """Two-sided Wilcoxon signed-rank test (normal approximation with tie correction)."""

    diffs = [a - b for a, b in zip(x, y) if abs(a - b) > 1e-12]
    n = len(diffs)
    if n < 5:
        return 1.0
    abs_diffs = [abs(d) for d in diffs]
    order = sorted(range(n), key=lambda i: abs_diffs[i])
    ranks = [0.0] * n
    tie_corr = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_diffs[order[j + 1]] - abs_diffs[order[i]]) <= 1e-12:
            j += 1
        cnt = j - i + 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        if cnt > 1:
            tie_corr += cnt * (cnt * cnt - 1)
        i = j + 1
    w_plus = sum(ranks[idx] for idx in range(n) if diffs[idx] > 0)
    mu = n * (n + 1) / 4.0
    var = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_corr) / 24.0
    if var <= 0.0:
        return 1.0
    z = (abs(w_plus - mu) - 0.5) / math.sqrt(var)
    return _norm_sf_two_sided(max(0.0, z))


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm step-down multiplicity adjustment."""

    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def paired_bootstrap_ci(
    x: Sequence[float],
    y: Sequence[float],
    n_boot: int = 800,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """Case-level paired bootstrap 95% CI for mean(x - y)."""

    n = min(len(x), len(y))
    if n == 0:
        return 0.0, 0.0, 0.0
    diffs = [float(a) - float(b) for a, b in zip(x, y)]
    obs = mean(diffs)
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    return obs, _percentile(boots, 0.025), _percentile(boots, 0.975)


def compare_methods_significance(
    logs_by_method: dict[str, list[EpisodeLog]],
    reference_name: str = "PAPG（本文）",
    costs: CostModel | None = None,
) -> list[dict[str, object]]:
    """Paired McNemar (completion) & Wilcoxon (total cost, human minutes, alerts) + Holm + paired bootstrap CI."""

    if reference_name not in logs_by_method:
        return []
    cm = costs or CostModel()
    ref = logs_by_method[reference_name]
    ref_ok = [r.success for r in ref]
    ref_ok_f = [1.0 if x else 0.0 for x in ref_ok]
    ref_tcost = [episode_total_cost(r, cm) for r in ref]
    ref_hmin = [r.human_review_minutes for r in ref]
    ref_alerts = [
        float(
            sum(
                1
                for rec in r.records
                if rec.level in (int(Intervention.REMIND), int(Intervention.RESTRICT), int(Intervention.ESCALATE))
            )
        )
        for r in ref
    ]

    comparisons: list[dict[str, object]] = []
    for name, runs in logs_by_method.items():
        if name == reference_name or len(runs) != len(ref):
            continue
        other_ok = [r.success for r in runs]
        other_ok_f = [1.0 if x else 0.0 for x in other_ok]
        other_tcost = [episode_total_cost(r, cm) for r in runs]
        other_hmin = [r.human_review_minutes for r in runs]
        other_alerts = [
            float(
                sum(
                    1
                    for rec in r.records
                    if rec.level in (int(Intervention.REMIND), int(Intervention.RESTRICT), int(Intervention.ESCALATE))
                )
            )
            for r in runs
        ]

        p_comp = mcnemar_exact_p(ref_ok, other_ok)
        p_tcost = wilcoxon_signed_rank_p(ref_tcost, other_tcost)
        p_hmin = wilcoxon_signed_rank_p(ref_hmin, other_hmin)
        p_alerts = wilcoxon_signed_rank_p(ref_alerts, other_alerts)

        comp_diff, comp_lo, comp_hi = paired_bootstrap_ci(ref_ok_f, other_ok_f, n_boot=500, seed=2026)
        cost_sav, cost_lo, cost_hi = paired_bootstrap_ci(other_tcost, ref_tcost, n_boot=500, seed=2027)
        h_sav = (mean(other_hmin) - mean(ref_hmin)) * 100.0 / 60.0
        a_sav = (mean(other_alerts) - mean(ref_alerts)) * 100.0
        comparisons.append(
            {
                "baseline": name,
                "completion_diff": round(comp_diff, 4),
                "completion_ci95": [round(comp_lo, 4), round(comp_hi, 4)],
                "p_completion_raw": p_comp,
                "total_cost_saving": round(cost_sav, 4),
                "total_cost_saving_ci95": [round(cost_lo, 4), round(cost_hi, 4)],
                "p_total_cost_raw": p_tcost,
                "human_hours_saving_per_100": round(h_sav, 3),
                "p_human_raw": p_hmin,
                "alerts_saving_per_100": round(a_sav, 2),
                "p_alerts_raw": p_alerts,
            }
        )
    adj_comp = holm_bonferroni([float(c["p_completion_raw"]) for c in comparisons])
    adj_cost = holm_bonferroni([float(c["p_total_cost_raw"]) for c in comparisons])
    adj_hum = holm_bonferroni([float(c["p_human_raw"]) for c in comparisons])
    adj_al = holm_bonferroni([float(c["p_alerts_raw"]) for c in comparisons])
    for row, pc, pt, ph, pa in zip(comparisons, adj_comp, adj_cost, adj_hum, adj_al):
        row["p_completion_holm"] = round(pc, 6)
        row["p_total_cost_holm"] = round(pt, 6)
        row["p_human_holm"] = round(ph, 6)
        row["p_alerts_holm"] = round(pa, 6)
        row["p_completion_raw"] = round(float(row["p_completion_raw"]), 6)
        row["p_total_cost_raw"] = round(float(row["p_total_cost_raw"]), 6)
        row["p_human_raw"] = round(float(row["p_human_raw"]), 6)
        row["p_alerts_raw"] = round(float(row["p_alerts_raw"]), 6)
    return comparisons


# ------------------------------------------------------------------ formatting
def markdown_table(results: dict[str, dict[str, float]], headers=HEADERS) -> str:
    lines = ["| 方法 | " + " | ".join(label for _, label in headers) + " |"]
    lines.append("| --- | " + " | ".join("---" for _ in headers) + " |")
    for name, metrics in results.items():
        cells = []
        for key, _ in headers:
            value = metrics.get(key, 0.0)
            cells.append(f"{value:.3f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def aggregate_multi_seed(
    seed_summaries: list[dict[str, dict[str, float]]],
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute mean, std, and exact Student-t 95% CI across K independent seeds."""

    if not seed_summaries:
        return {}
    methods = list(seed_summaries[0].keys())
    out: dict[str, dict[str, dict[str, float]]] = {}
    for m in methods:
        out[m] = {}
        keys = seed_summaries[0][m].keys()
        for key in keys:
            vals = [s[m][key] for s in seed_summaries if m in s and key in s[m]]
            if not vals:
                continue
            mu = mean(vals)
            k = len(vals)
            sd = stdev(vals) if k > 1 else 0.0
            t_val = _t_crit_95(k - 1) if k > 1 else 0.0
            ci95 = t_val * sd / math.sqrt(k) if k > 1 else 0.0
            out[m][key] = {"mean": round(mu, 4), "std": round(sd, 4), "ci95": round(ci95, 4)}
    return out


def markdown_ci_table(agg: dict[str, dict[str, dict[str, float]]], headers=HEADERS) -> str:
    lines = ["| 方法 | " + " | ".join(label for _, label in headers) + " |"]
    lines.append("| --- | " + " | ".join("---" for _ in headers) + " |")
    for name, metrics in agg.items():
        cells = []
        for key, _ in headers:
            entry = metrics.get(key, {"mean": 0.0, "ci95": 0.0})
            cells.append(f"{entry['mean']:.3f}±{entry['ci95']:.3f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
