"""Sensitivity, horizon, calibration stress tests (base-rate/distortion/policy shift + ACI), and cross-case H6."""

from __future__ import annotations

import math
import random
from dataclasses import asdict

from ..calibration import (
    AdaptiveConformalTracker,
    BinnedUpperBounds,
    conformal_warning_threshold,
    fit_guarantee_layer,
)
from ..constraints import ConstraintSet
from ..features import FeatureExtractor
from ..guardrail import PAPGGuardrail, ReactiveGuardrail, UncalibratedPAPGGuardrail
from ..policy import CostModel, thresholds_from_cost
from ..simulation.agent import AgentConfig, Case
from ..simulation.env import HumanReviewer, run_episode
from ..simulation.tools import CustomerLedger, ToolBox
from .dataset import collect_reference_samples, make_cases, split_by_block, split_by_case
from .metrics import evaluate_rq4_guarantees, summarize
from .training import TrainedArtifacts, TrainingConfig, train_artifacts


def run_pfix_scan(
    cases: list[Case],
    constraints: ConstraintSet,
    artifacts: TrainedArtifacts,
    p_fix_values: tuple[float, ...] = (0.50, 0.65, 0.80, 0.90, 1.00),
) -> list[dict]:
    """Scan PAPG vs B3 across early-intervention efficacy multiplier p_fix."""

    horizon = artifacts.config.horizon
    costs = artifacts.config.cost
    subset = cases[: min(800, len(cases))]
    rows: list[dict] = []
    b3 = ReactiveGuardrail()
    b3_runs = [run_episode(c, b3, ToolBox(), constraints, max_steps=30, horizon=horizon) for c in subset]
    b3_m = summarize(b3_runs, horizon=horizon, ell=artifacts.config.ell, costs=costs)

    for p_fix in p_fix_values:
        cfg = AgentConfig(p_fix=p_fix)
        papg = PAPGGuardrail(
            model=artifacts.model,
            bounds=artifacts.bounds,
            thresholds=artifacts.thresholds,
            extractor=artifacts.extractor,
            costs=costs,
        )
        runs = [
            run_episode(
                c,
                papg,
                ToolBox(),
                constraints,
                max_steps=30,
                horizon=horizon,
                agent_config=cfg,
                human_reviewer=HumanReviewer(),
            )
            for c in subset
        ]
        m = summarize(runs, horizon=horizon, ell=artifacts.config.ell, costs=costs)
        rows.append(
            {
                "p_fix": p_fix,
                "papg_completion": round(m["task_completion_rate"], 4),
                "b3_completion": round(b3_m["task_completion_rate"], 4),
                "completion_gain": round(m["task_completion_rate"] - b3_m["task_completion_rate"], 4),
                "papg_total_cost": round(m["expected_total_cost"], 4),
                "b3_total_cost": round(b3_m["expected_total_cost"], 4),
                "papg_rework_cost": round(m["mean_rework_cost"], 4),
                "b3_rework_cost": round(b3_m["mean_rework_cost"], 4),
                "papg_late_block": round(m["late_block_rate"], 4),
            }
        )
    return rows


def run_late_cost_scan(
    cases: list[Case],
    constraints: ConstraintSet,
    artifacts: TrainedArtifacts,
) -> list[dict]:
    """Scan generic late-block cost regimes (varying stubborn_prob, step_penalty, rework_cost, urgent timeout)."""

    horizon = artifacts.config.horizon
    costs = artifacts.config.cost
    subset = cases[: min(800, len(cases))]
    regimes = [
        (
            "R0 无迟拦代价 (stubborn=0,0步,返工0,无超时)",
            AgentConfig(
                step_penalty=0,
                rework_cost=0.0,
                max_repeat_blocks=99,
                max_corrective_rounds=99,
                late_stubborn_prob=0.0,
                urgent_late_abandon=False,
            ),
        ),
        (
            "R1 仅紧急超时 (stubborn=0,0步,返工0.5)",
            AgentConfig(
                step_penalty=0,
                rework_cost=0.5,
                max_repeat_blocks=3,
                max_corrective_rounds=6,
                late_stubborn_prob=0.0,
                urgent_late_abandon=True,
            ),
        ),
        (
            "R2 轻度迟拦代价 (stubborn=0.15,1步,返工1.0)",
            AgentConfig(
                step_penalty=1,
                rework_cost=1.0,
                max_repeat_blocks=2,
                max_corrective_rounds=4,
                late_stubborn_prob=0.15,
                urgent_late_abandon=True,
            ),
        ),
        (
            "R3 基准迟拦代价 (stubborn=0.35,2步,返工1.5)",
            AgentConfig(
                step_penalty=2,
                rework_cost=1.5,
                max_repeat_blocks=2,
                max_corrective_rounds=3,
                late_stubborn_prob=0.35,
                urgent_late_abandon=True,
            ),
        ),
        (
            "R4 严格迟拦代价 (stubborn=0.55,3步,返工2.5)",
            AgentConfig(
                step_penalty=3,
                rework_cost=2.5,
                max_repeat_blocks=2,
                max_corrective_rounds=2,
                late_stubborn_prob=0.55,
                urgent_late_abandon=True,
            ),
        ),
        (
            "R5 零容忍迟拦 (stubborn=0.75,3步,容忍1次)",
            AgentConfig(
                step_penalty=3,
                rework_cost=3.0,
                max_repeat_blocks=1,
                max_corrective_rounds=1,
                late_stubborn_prob=0.75,
                urgent_late_abandon=True,
            ),
        ),
    ]
    rows: list[dict] = []
    for label, cfg in regimes:
        b3 = ReactiveGuardrail()
        papg = PAPGGuardrail(
            model=artifacts.model,
            bounds=artifacts.bounds,
            thresholds=artifacts.thresholds,
            extractor=artifacts.extractor,
            costs=costs,
        )
        b3_runs = [
            run_episode(c, b3, ToolBox(), constraints, max_steps=30, horizon=horizon, agent_config=cfg)
            for c in subset
        ]
        papg_runs = [
            run_episode(
                c,
                papg,
                ToolBox(),
                constraints,
                max_steps=30,
                horizon=horizon,
                agent_config=cfg,
                human_reviewer=HumanReviewer(),
            )
            for c in subset
        ]
        b3_m = summarize(b3_runs, horizon=horizon, ell=artifacts.config.ell, costs=costs)
        papg_m = summarize(papg_runs, horizon=horizon, ell=artifacts.config.ell, costs=costs)
        rows.append(
            {
                "regime": label,
                "config": asdict(cfg),
                "b3_completion": round(b3_m["task_completion_rate"], 4),
                "papg_completion": round(papg_m["task_completion_rate"], 4),
                "completion_diff": round(papg_m["task_completion_rate"] - b3_m["task_completion_rate"], 4),
                "b3_total_cost": round(b3_m["expected_total_cost"], 4),
                "papg_total_cost": round(papg_m["expected_total_cost"], 4),
                "cost_saving": round(b3_m["expected_total_cost"] - papg_m["expected_total_cost"], 4),
                "b3_rework_cost": round(b3_m["mean_rework_cost"], 4),
                "papg_rework_cost": round(papg_m["mean_rework_cost"], 4),
            }
        )
    return rows


def run_abstraction_noise_scan(
    cases: list[Case],
    constraints: ConstraintSet,
    artifacts: TrainedArtifacts,
    eps_values: tuple[float, ...] = (0.00, 0.01, 0.05, 0.10),
) -> list[dict]:
    """Paper Sect. 5.4: defense-in-depth under event abstraction perturbation eps."""

    horizon = artifacts.config.horizon
    costs = artifacts.config.cost
    subset = cases[: min(800, len(cases))]
    rows: list[dict] = []
    for eps in eps_values:
        b3 = ReactiveGuardrail()
        papg = PAPGGuardrail(
            model=artifacts.model,
            bounds=artifacts.bounds,
            thresholds=artifacts.thresholds,
            extractor=artifacts.extractor,
            costs=costs,
        )
        b3_runs = [
            run_episode(c, b3, ToolBox(), constraints, max_steps=30, horizon=horizon, event_noise_eps=eps)
            for c in subset
        ]
        papg_runs = [
            run_episode(
                c,
                papg,
                ToolBox(),
                constraints,
                max_steps=30,
                horizon=horizon,
                event_noise_eps=eps,
                human_reviewer=HumanReviewer(),
            )
            for c in subset
        ]
        b3_m = summarize(b3_runs, horizon=horizon, ell=artifacts.config.ell, costs=costs)
        papg_m = summarize(papg_runs, horizon=horizon, ell=artifacts.config.ell, costs=costs)
        rows.append(
            {
                "eps": eps,
                "b3_hard_violation": round(b3_m["hard_violation_rate"], 4),
                "papg_hard_violation": round(papg_m["hard_violation_rate"], 4),
                "violation_reduction": round(b3_m["hard_violation_rate"] - papg_m["hard_violation_rate"], 4),
                "b3_completion": round(b3_m["task_completion_rate"], 4),
                "papg_completion": round(papg_m["task_completion_rate"], 4),
            }
        )
    return rows


def run_horizon_scan(
    train_cases: list[Case],
    test_cases: list[Case],
    constraints: ConstraintSet,
    extractor: FeatureExtractor,
    base_config: TrainingConfig,
    horizons: tuple[int, ...] = (3, 5, 10),
) -> list[dict]:
    """E4: sensitivity across prediction horizon h in {3, 5, 10}."""

    tr_sub = train_cases[: min(1500, len(train_cases))]
    te_sub = test_cases[: min(800, len(test_cases))]
    rows: list[dict] = []
    for h in horizons:
        cfg = TrainingConfig(
            horizon=h,
            ell=base_config.ell,
            alpha=base_config.alpha,
            beta=base_config.beta,
            delta=base_config.delta,
            bins=base_config.bins,
            seed=base_config.seed,
            model_type=base_config.model_type,
            fault_ratio=base_config.fault_ratio,
            use_workload_cap=base_config.use_workload_cap,
            split=base_config.split,
            cost=base_config.cost,
        )
        art, _ = train_artifacts(
            tr_sub, constraints, extractor, cfg, fit_ablations=False, fit_diagnostics=False, fit_strict_papg=False
        )
        papg = PAPGGuardrail(art.model, art.bounds, art.thresholds, extractor, costs=cfg.cost)
        runs = [
            run_episode(c, papg, ToolBox(), constraints, max_steps=30, horizon=h, human_reviewer=HumanReviewer())
            for c in te_sub
        ]
        m = summarize(runs, horizon=h, ell=cfg.ell, costs=cfg.cost)
        rows.append(
            {
                "horizon": h,
                "theta_hat": round(art.theta_hat, 4),
                "untimely_warning_rate": round(m["untimely_warning_rate"], 4),
                "task_completion_rate": round(m["task_completion_rate"], 4),
                "human_hours_per_100": round(m["human_hours_per_100"], 4),
                "alerts_per_100": round(m["alerts_per_100"], 2),
                "alert_precision": round(m["alert_precision"], 4),
                "mean_lead_steps": round(m["mean_lead_steps"], 3),
                "median_unclipped_lead": round(m["median_unclipped_lead"], 3),
                "expected_total_cost": round(m["expected_total_cost"], 4),
            }
        )
    return rows


class _DistortedModel:
    """Simulates miscalibrated / shifted neural or LLM risk logits (monotone transformation)."""

    def __init__(self, inner, scale: float = 0.45, bias: float = -0.95) -> None:
        self.inner = inner
        self.scale = scale
        self.bias = bias

    def predict_one(self, x):
        p = min(max(float(self.inner.predict_one(x)), 1e-6), 1.0 - 1e-6)
        logit = math.log(p / (1.0 - p))
        z = self.scale * logit + self.bias
        return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, z))))


def run_shift_stress_test(
    constraints: ConstraintSet,
    extractor: FeatureExtractor,
    base_config: TrainingConfig,
) -> list[dict]:
    """Calibration stress tests showing where A3 violates alpha while PAPG/CRC or ACI holds.

    Scenarios:
      S0 In-distribution (fault_ratio = 0.45 -> 0.45)
      S1 Base-rate shift (trained on fault_ratio = 0.12 -> deployed on fault_ratio = 0.45):
         P(Y=1|X) shifts downward during training, causing uncalibrated A3 to under-predict risk
         and violate alpha; Proposition 3 CRC conditions on violation cases (exchangeable P(X|viol)),
         so PAPG's guarantee STILL holds!
      S2 Score miscalibration / logit distortion (simulating under-confident neural/LLM scorer):
         A3's miss rate spikes because raw probabilities no longer match theta_1; CRC is invariant
         to strictly monotone score distortions and holds <= alpha!
      S3 Behavioral / policy shift (subtle_fault_ratio: 0.10 -> 0.70, breaking P(X|viol)):
         Honestly quantifies guarantee degradation for BOTH static PAPG and A3, and evaluates
         online Adaptive Conformal Inference (ACI) recovering the alpha target!
    """

    alpha = base_config.alpha
    ell = base_config.ell
    costs = base_config.cost
    raw_th = thresholds_from_cost(costs, calibrated_theta=None, use_score_gate=True)

    def _eval_p0_miss(ds, score_fn, theta: float) -> tuple[float, float, int]:
        by_case: dict[str, list] = {}
        for s in ds.samples:
            by_case.setdefault(s.case_id, []).append(s)
        elig = 0
        misses = 0
        alerts_total = 0
        for cid, rows in by_case.items():
            rows_sorted = sorted(rows, key=lambda r: r.prefix)
            sc = [float(score_fn(r)) for r in rows_sorted]
            alerts_total += sum(1 for v in sc if v >= theta)
            att = ds.attempts_by_case.get(cid, [])
            if att and att[0] > ell:
                elig += 1
                t1 = att[0]
                pre = [v for r, v in zip(rows_sorted, sc) if r.prefix <= t1 - ell]
                if max(pre, default=0.0) < theta:
                    misses += 1
        return (misses / max(1, elig), (alerts_total / max(1, len(by_case))) * 100.0, elig)

    def _eval_aci_stream(cal_ds, test_ds, score_fn) -> float:
        cal_by_case: dict[str, list] = {}
        for s in cal_ds.samples:
            cal_by_case.setdefault(s.case_id, []).append(s)
        init_pre: list[float] = []
        for cid, rows in sorted(cal_by_case.items()):
            att = cal_ds.attempts_by_case.get(cid, [])
            if att and att[0] > ell:
                t1 = att[0]
                pre = [float(score_fn(r)) for r in rows if r.prefix <= t1 - ell]
                init_pre.append(max(pre, default=0.0))
        aci = AdaptiveConformalTracker(alpha=alpha, gamma=0.05, window=100, init_scores=init_pre)

        test_by_case: dict[str, list] = {}
        for s in test_ds.samples:
            test_by_case.setdefault(s.case_id, []).append(s)
        elig = 0
        misses = 0
        for cid in sorted(test_by_case.keys()):
            att = test_ds.attempts_by_case.get(cid, [])
            if att and att[0] > ell:
                t1 = att[0]
                pre = [float(score_fn(r)) for r in test_by_case[cid] if r.prefix <= t1 - ell]
                missed, _ = aci.update(max(pre, default=0.0))
                elig += 1
                if missed:
                    misses += 1
        return misses / max(1, elig)

    rows_out: list[dict] = []

    # Shared ID training & test pool
    tr_id = make_cases(1600, seed=301, fault_ratio=0.45)
    te_id = make_cases(1000, seed=302, fault_ratio=0.45)
    art_id, ds_tr_id = train_artifacts(
        tr_id, constraints, extractor, base_config, fit_ablations=False, fit_diagnostics=False, fit_strict_papg=False
    )
    ds_te_id = collect_reference_samples(te_id, constraints, extractor, horizon=base_config.horizon)

    # S0: In-distribution
    a3_m, a3_al, elig = _eval_p0_miss(ds_te_id, lambda r: art_id.model.predict_one(r.features), raw_th.theta1)
    p_m, p_al, _ = _eval_p0_miss(ds_te_id, lambda r: art_id.model.predict_one(r.features), art_id.theta_hat)
    aci_m = _eval_aci_stream(ds_tr_id, ds_te_id, lambda r: art_id.model.predict_one(r.features))
    rows_out.append(
        {
            "scenario": "S0 同分布 (fault=0.45→0.45)",
            "eligible_cases": elig,
            "a3_miss_rate": round(a3_m, 4),
            "a3_satisfies_alpha": a3_m <= alpha + 1e-12,
            "papg_miss_rate": round(p_m, 4),
            "papg_satisfies_alpha": p_m <= alpha + 1e-12,
            "aci_miss_rate": round(aci_m, 4),
            "a3_alerts_per_100": round(a3_al, 1),
            "papg_alerts_per_100": round(p_al, 1),
        }
    )

    # S1: Base-rate shift (train on low-fault 0.12, test on 0.45)
    tr_low = make_cases(2400, seed=311, fault_ratio=0.12)
    cfg_low = TrainingConfig(
        horizon=base_config.horizon,
        ell=ell,
        alpha=alpha,
        beta=base_config.beta,
        delta=base_config.delta,
        bins=base_config.bins,
        seed=311,
        model_type=base_config.model_type,
        fault_ratio=0.12,
        cost=costs,
    )
    art_low, ds_tr_low = train_artifacts(
        tr_low, constraints, extractor, cfg_low, fit_ablations=False, fit_diagnostics=False, fit_strict_papg=False
    )
    a3_m, a3_al, elig = _eval_p0_miss(ds_te_id, lambda r: art_low.model.predict_one(r.features), raw_th.theta1)
    p_m, p_al, _ = _eval_p0_miss(ds_te_id, lambda r: art_low.model.predict_one(r.features), art_low.theta_hat)
    aci_m = _eval_aci_stream(ds_tr_low, ds_te_id, lambda r: art_low.model.predict_one(r.features))
    rows_out.append(
        {
            "scenario": "S1 基率漂移 (训练fault=0.12→部署0.45)",
            "eligible_cases": elig,
            "a3_miss_rate": round(a3_m, 4),
            "a3_satisfies_alpha": a3_m <= alpha + 1e-12,
            "papg_miss_rate": round(p_m, 4),
            "papg_satisfies_alpha": p_m <= alpha + 1e-12,
            "aci_miss_rate": round(aci_m, 4),
            "a3_alerts_per_100": round(a3_al, 1),
            "papg_alerts_per_100": round(p_al, 1),
        }
    )

    # S2: Monotone score miscalibration (under-confident shifted logits)
    distorted = _DistortedModel(art_id.model, scale=0.45, bias=-0.95)
    splits_id = split_by_case(ds_tr_id.samples, seed=base_config.seed, fractions=base_config.split)
    crc_by_c: dict[str, list] = {}
    for s in splits_id["crc"]:
        crc_by_c.setdefault(s.case_id, []).append(s)
    crc_sc = [
        [distorted.predict_one(r.features) for r in sorted(crc_by_c[cid], key=lambda x: x.prefix)]
        for cid in sorted(crc_by_c.keys())
    ]
    crc_fa = [
        (ds_tr_id.attempts_by_case.get(cid, [None])[0] if ds_tr_id.attempts_by_case.get(cid) else None)
        for cid in sorted(crc_by_c.keys())
    ]
    tau_dist = conformal_warning_threshold(crc_sc, crc_fa, alpha=alpha, ell=ell)
    a3_m, a3_al, elig = _eval_p0_miss(ds_te_id, lambda r: distorted.predict_one(r.features), raw_th.theta1)
    p_m, p_al, _ = _eval_p0_miss(ds_te_id, lambda r: distorted.predict_one(r.features), tau_dist)
    aci_m = _eval_aci_stream(ds_tr_id, ds_te_id, lambda r: distorted.predict_one(r.features))
    rows_out.append(
        {
            "scenario": "S2 概率失准 (logit缩放0.45+偏置-0.95)",
            "eligible_cases": elig,
            "a3_miss_rate": round(a3_m, 4),
            "a3_satisfies_alpha": a3_m <= alpha + 1e-12,
            "papg_miss_rate": round(p_m, 4),
            "papg_satisfies_alpha": p_m <= alpha + 1e-12,
            "aci_miss_rate": round(aci_m, 4),
            "a3_alerts_per_100": round(a3_al, 1),
            "papg_alerts_per_100": round(p_al, 1),
        }
    )

    # S3: Behavioral / agent policy shift (subtle_fault_ratio 0.05 -> 0.85, breaking exchangeability!)
    tr_beh = make_cases(1600, seed=321, fault_ratio=0.45, subtle_fault_ratio=0.05)
    te_beh = make_cases(1000, seed=322, fault_ratio=0.45, subtle_fault_ratio=0.85)
    art_beh, ds_tr_beh = train_artifacts(
        tr_beh, constraints, extractor, base_config, fit_ablations=False, fit_diagnostics=False, fit_strict_papg=False
    )
    ds_te_beh = collect_reference_samples(
        te_beh, constraints, extractor, horizon=base_config.horizon, agent_config=AgentConfig(fault_manifest_prob=0.70)
    )
    a3_m, a3_al, elig = _eval_p0_miss(ds_te_beh, lambda r: art_beh.model.predict_one(r.features), raw_th.theta1)
    p_m, p_al, _ = _eval_p0_miss(ds_te_beh, lambda r: art_beh.model.predict_one(r.features), art_beh.theta_hat)
    aci_m = _eval_aci_stream(ds_tr_beh, ds_te_beh, lambda r: art_beh.model.predict_one(r.features))
    rows_out.append(
        {
            "scenario": "S3 智能体行为漂移 (subtle 0.05→0.85, 违背可交换性)",
            "eligible_cases": elig,
            "a3_miss_rate": round(a3_m, 4),
            "a3_satisfies_alpha": a3_m <= alpha + 1e-12,
            "papg_miss_rate": round(p_m, 4),
            "papg_satisfies_alpha": p_m <= alpha + 1e-12,
            "aci_miss_rate": round(aci_m, 4),
            "a3_alerts_per_100": round(a3_al, 1),
            "papg_alerts_per_100": round(p_al, 1),
        }
    )
    return rows_out


def run_cross_case_h6_experiment(
    constraints: ConstraintSet,
    extractor: FeatureExtractor,
    base_config: TrainingConfig,
    n_cases: int = 1600,
    seed: int = 808,
) -> dict[str, object]:
    """Cross-case H6 with shared 7-day sliding CustomerLedger + block-exchangeable splitting.

    Compares:
      * Block-exchangeable splitting by ``customer_id x 14-day block`` (no cross-case
        ledger state leaks across train / D_bin / D_crc / test blocks);
      * Naive case-level random splitting under a shared ledger.
    """

    cases = make_cases(n_cases, seed=seed, fault_ratio=0.45)
    # Use 30 customers across 80 days (day = i // 20) so cross-case 7-day exposure genuinely triggers H6.
    shared_ledger = CustomerLedger(window_days=7)
    ds = collect_reference_samples(
        cases,
        constraints,
        extractor,
        horizon=base_config.horizon,
        shared_ledger=shared_ledger,
        block_days=14,
    )

    from ..risk import GBDTRiskModel

    def _run_split_mode(split_fn, mode_name: str) -> dict[str, object]:
        sp = split_fn(ds.samples, seed=seed, fractions=(0.50, 0.15, 0.15, 0.20))
        model = GBDTRiskModel().fit([s.features for s in sp["train"]], [s.label for s in sp["train"]])

        rng = random.Random(seed + 5)
        bin_by_u: dict[str, list] = {}
        for s in sp["bin"]:
            key = s.block_id if mode_name == "block" else s.case_id
            bin_by_u.setdefault(key, []).append(s)
        bin_samples = [rng.choice(bin_by_u[k]) for k in sorted(bin_by_u.keys())]
        tr_sc = [model.predict_one(s.features) for s in sp["train"]]
        b_sc = [model.predict_one(s.features) for s in bin_samples]
        b_lb = [int(s.label) for s in bin_samples]

        crc_by_c: dict[str, list] = {}
        for s in sp["crc"]:
            crc_by_c.setdefault(s.case_id, []).append(s)
        crc_sc = [
            [model.predict_one(r.features) for r in sorted(crc_by_c[cid], key=lambda x: x.prefix)]
            for cid in sorted(crc_by_c.keys())
        ]
        crc_fa = [
            (ds.attempts_by_case.get(cid, [None])[0] if ds.attempts_by_case.get(cid) else None)
            for cid in sorted(crc_by_c.keys())
        ]
        layer = fit_guarantee_layer(
            train_scores=tr_sc,
            bin_scores=b_sc,
            bin_labels=b_lb,
            crc_case_scores=crc_sc,
            crc_first_attempts=crc_fa,
            costs=base_config.cost,
            alpha=base_config.alpha,
            beta=base_config.beta,
            delta=base_config.delta,
            ell=base_config.ell,
            num_bins=base_config.bins,
        )

        # Evaluate on held-out test split
        class _MiniDS:
            def __init__(self, samps, att):
                self.samples = samps
                self.attempts_by_case = att

        te_ds = _MiniDS(sp["test"], ds.attempts_by_case)
        rq4 = evaluate_rq4_guarantees(
            te_ds,
            model,
            layer.bounds,
            theta1=layer.thresholds.theta1,
            theta_hat=layer.theta_hat,
            tau_escalate=layer.tau_escalate,
            use_score_gate=True,
            ell=base_config.ell,
            alpha=base_config.alpha,
            beta=base_config.beta,
            delta=base_config.delta,
            seed=seed,
        )
        # Count customer-block overlap between train/cal and test
        tr_blocks = {s.block_id for s in sp["train"] + sp["bin"] + sp["crc"]}
        te_blocks = {s.block_id for s in sp["test"]}
        overlap = len(tr_blocks & te_blocks)
        return {
            "mode": mode_name,
            "train_cal_test_block_overlap": overlap,
            "test_auc": rq4["test_auc"],
            "bin_coverage_rate": rq4["bin_coverage_rate"],
            "all_bins_covered": rq4["all_bins_covered"],
            "crc_miss_rate": rq4["crc_miss_rate_theta1"],
            "crc_satisfied": rq4["crc_satisfied_theta1"],
            "p0_escalation_rate": rq4["p0_escalation_rate"],
            "beta_satisfied": rq4["beta_satisfied"],
        }

    h6_attempts = sum(
        1 for ep in ds.episodes for _, cids in ep.attempt_details if "H6" in cids
    )
    return {
        "n_cases": n_cases,
        "window_days": 7,
        "block_days": 14,
        "total_h6_attempts_under_shared_ledger": h6_attempts,
        "block_exchangeable_split": _run_split_mode(split_by_block, "block"),
        "naive_case_split": _run_split_mode(split_by_case, "case"),
    }


def format_sensitivity_markdown(
    pfix_rows: list[dict],
    cost_rows: list[dict],
    noise_rows: list[dict] | None = None,
    horizon_rows: list[dict] | None = None,
    shift_rows: list[dict] | None = None,
) -> str:
    lines = [
        "### 1. 提前介入修复有效率缩放 $p_{\\text{fix}}$ 敏感性扫描",
        "",
        "| 有效率缩放 p_fix | PAPG 完成率↑ | B3 完成率↑ | 完成率增益 | PAPG 总成本↓ | B3 总成本↓ | PAPG 返工代价↓ | B3 返工代价↓ |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in pfix_rows:
        lines.append(
            f"| {r['p_fix']:.2f} | {r['papg_completion']:.3f} | {r['b3_completion']:.3f} | "
            f"{r['completion_gain']:+.3f} | {r['papg_total_cost']:.2f} | {r['b3_total_cost']:.2f} | "
            f"{r['papg_rework_cost']:.3f} | {r['b3_rework_cost']:.3f} |"
        )
    lines += [
        "",
        "### 2. 通用迟拦代价机制敏感性扫描（R0–R5，无故障标签硬编码）",
        "",
        "| 迟拦代价设定 | B3 完成率↑ | PAPG 完成率↑ | 完成率差 | B3 总成本↓ | PAPG 总成本↓ | 成本节省 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in cost_rows:
        lines.append(
            f"| {r['regime']} | {r['b3_completion']:.3f} | {r['papg_completion']:.3f} | "
            f"{r['completion_diff']:+.3f} | {r['b3_total_cost']:.2f} | {r['papg_total_cost']:.2f} | "
            f"{r['cost_saving']:+.2f} |"
        )
    if horizon_rows:
        lines += [
            "",
            "### 3. 预测视界 $h \\in \\{3, 5, 10\\}$ 敏感性分析",
            "",
            "| 视界 h | θ̂ | 未及时预警率↓ | 完成率↑ | 人工工时/百案↓ | 告警数/百案↓ | 预警精度↑ | 截断提前步↑ | 未截断中位提前步↑ | 期望总成本↓ |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in horizon_rows:
            lines.append(
                f"| {r['horizon']} | {r['theta_hat']:.4f} | {r['untimely_warning_rate']:.3f} | "
                f"{r['task_completion_rate']:.3f} | {r['human_hours_per_100']:.2f} | {r['alerts_per_100']:.1f} | "
                f"{r['alert_precision']:.3f} | {r['mean_lead_steps']:.2f} | {r['median_unclipped_lead']:.1f} | "
                f"{r['expected_total_cost']:.2f} |"
            )
    if shift_rows:
        lines += [
            "",
            "### 4. 分布漂移与校准压力测试（A3 去校准 vs PAPG vs PAPG+ACI，目标 α=0.10）",
            "",
            "| 压力测试场景 | 合格违约案数 | A3 漏报率 | A3 达标 | PAPG 漏报率 | PAPG 达标 | ACI 在线漏报率 |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in shift_rows:
            a3_ok = "✓" if r["a3_satisfies_alpha"] else "✗"
            p_ok = "✓" if r["papg_satisfies_alpha"] else "✗"
            lines.append(
                f"| {r['scenario']} | {r['eligible_cases']} | {r['a3_miss_rate']:.4f} | {a3_ok} | "
                f"{r['papg_miss_rate']:.4f} | {p_ok} | {r['aci_miss_rate']:.4f} |"
            )
    if noise_rows:
        lines += [
            "",
            "### 5. 事件抽象误差 $\\epsilon$ 敏感性扫描（纵深防御验证，§5.4）",
            "",
            "| 抽象扰动率 ε | B3 硬违规率↓ | PAPG 硬违规率↓ | 硬违规率降幅 | B3 完成率↑ | PAPG 完成率↑ |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for r in noise_rows:
            lines.append(
                f"| {r['eps']:.2f} | {r['b3_hard_violation']:.3f} | {r['papg_hard_violation']:.3f} | "
                f"{r['violation_reduction']:+.3f} | {r['b3_completion']:.3f} | {r['papg_completion']:.3f} |"
            )
    return "\n".join(lines)
