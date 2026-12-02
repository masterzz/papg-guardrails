"""Evaluation suite: model-agnostic GuaranteeLayer instantiations, baselines, 2x2 ablations, Pareto sweep & independent multi-seed runs."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..calibration import fit_guarantee_layer
from ..constraints import ConstraintSet
from ..features import FeatureExtractor
from ..guardrail import (
    DistanceHeuristicGuardrail,
    DistanceRiskScorer,
    GuaranteedScorerGuardrail,
    MarkovChainGuardrail,
    MarkovRiskScorer,
    NoGuardrail,
    PAPGGuardrail,
    PredictiveOnlyGuardrail,
    ReactiveGuardrail,
    SingleLevelGuardrail,
    UncalibratedPAPGGuardrail,
)
from ..simulation.agent import AgentConfig, Case
from ..simulation.env import (
    EpisodeLog,
    HumanCapacityTracker,
    HumanConfig,
    HumanReviewer,
    run_episode,
)
from ..simulation.tools import ToolBox
from .dataset import Dataset, split_by_case
from .metrics import (
    SAFETY_HEADERS,
    aggregate_multi_seed,
    compare_methods_significance,
    markdown_table,
    per_fault,
    summarize,
    summarize_subtle_subset,
)
from .training import (
    TrainedArtifacts,
    TrainingConfig,
    _column_indices,
    build_cases,
    train_artifacts,
)


@dataclass
class SuiteResult:
    logs: dict[str, list[EpisodeLog]]
    summary: dict[str, dict[str, float]]
    by_fault: dict[str, dict[str, dict[str, float]]]
    subtle_summary: dict[str, dict[str, float]] = field(default_factory=dict)
    runtime_stats: dict[str, float] = field(default_factory=dict)
    significance: list[dict[str, object]] = field(default_factory=list)

    def table(self) -> str:
        return markdown_table(self.summary)

    def safety_table(self) -> str:
        return markdown_table(self.summary, headers=SAFETY_HEADERS)


def build_guardrails(artifacts: TrainedArtifacts) -> dict[str, object]:
    b6_cfg = artifacts.tuned_b6_params or {}
    costs = artifacts.config.cost
    guardrails: dict[str, object] = {
        "B0 无护栏": NoGuardrail(),
        "B3 反应式执行": ReactiveGuardrail(),
        "B4 原版（马尔可夫）": MarkovChainGuardrail(
            hard_names=artifacts.extractor.hard_names,
            state_risks=artifacts.markov_state_risks,
            thresholds=artifacts.raw_thresholds,
            costs=costs,
        ),
    }
    if artifacts.markov_layer is not None:
        mc_scorer = MarkovRiskScorer(
            hard_names=artifacts.extractor.hard_names,
            state_probs=artifacts.markov_state_probs or artifacts.markov_state_risks,
        )
        guardrails["B4 + 保证层"] = GuaranteedScorerGuardrail.from_layer(
            scorer_fn=mc_scorer.score_probe,
            layer=artifacts.markov_layer,
            costs=costs,
            name="B4 + 保证层",
        )
    guardrails["B6 原版（距离启发式）"] = DistanceHeuristicGuardrail(horizon=artifacts.config.horizon)
    guardrails["B6* 调优距离启发式"] = DistanceHeuristicGuardrail(
        horizon=artifacts.config.horizon,
        d_i3=float(b6_cfg.get("d_i3", 0.0)),
        d_i2=float(b6_cfg.get("d_i2", 1.0)),
        d_i1=float(b6_cfg.get("d_i1", 2.0)),
        require_open_obligation=bool(b6_cfg.get("require_open_obligation", True)),
        name="B6* 调优距离启发式",
    )
    if artifacts.distance_layer is not None:
        guardrails["B6 + 保证层"] = GuaranteedScorerGuardrail.from_layer(
            scorer_fn=DistanceRiskScorer().score_probe,
            layer=artifacts.distance_layer,
            costs=costs,
            name="B6 + 保证层",
        )
    if (
        artifacts.no_process_model is not None
        and artifacts.no_process_bounds is not None
        and artifacts.no_process_thresholds is not None
    ):
        guardrails["PAPG−流程特征 (A2)"] = PAPGGuardrail(
            model=artifacts.no_process_model,
            bounds=artifacts.no_process_bounds,
            thresholds=artifacts.no_process_thresholds,
            extractor=artifacts.no_process_extractor
            or FeatureExtractor(artifacts.extractor.hard_names, include_process_features=False),
            costs=costs,
            name="PAPG−流程特征 (A2)",
        )
    guardrails["PAPG（本文）"] = PAPGGuardrail(
        model=artifacts.model,
        bounds=artifacts.bounds,
        thresholds=artifacts.thresholds,
        extractor=artifacts.extractor,
        costs=costs,
        name="PAPG（本文）",
    )
    guardrails["A1a 严格依从(B3)"] = ReactiveGuardrail()
    if (
        artifacts.strict_model is not None
        and artifacts.strict_layer is not None
        and artifacts.strict_extractor is not None
    ):
        guardrails["A1b 严格依从(PAPG)"] = PAPGGuardrail(
            model=artifacts.strict_model,
            bounds=artifacts.strict_layer.bounds,
            thresholds=artifacts.strict_layer.thresholds,
            extractor=artifacts.strict_extractor,
            costs=costs,
            name="A1b 严格依从(PAPG)",
        )
    guardrails["A3 去校准"] = UncalibratedPAPGGuardrail(
        model=artifacts.model,
        thresholds=artifacts.raw_thresholds,
        extractor=artifacts.extractor,
        costs=costs,
    )
    guardrails["A4 单级干预"] = SingleLevelGuardrail(
        model=artifacts.model,
        bounds=artifacts.bounds,
        thresholds=artifacts.thresholds,
        extractor=artifacts.extractor,
    )
    guardrails["A5 去确定性层"] = PredictiveOnlyGuardrail(
        model=artifacts.model,
        bounds=artifacts.bounds,
        thresholds=artifacts.thresholds,
        extractor=artifacts.extractor,
        costs=costs,
    )
    return guardrails


def run_suite(
    cases: list[Case],
    constraints: ConstraintSet,
    artifacts: TrainedArtifacts,
    max_steps: int = 30,
    include_ablation: bool = True,
    agent_config: AgentConfig | None = None,
    human_config: HumanConfig | None = None,
) -> SuiteResult:
    guardrails = build_guardrails(artifacts)
    if not include_ablation:
        for k in list(guardrails.keys()):
            if k.startswith("A") or "(A2)" in k:
                guardrails.pop(k, None)

    strict_constraints = constraints.with_strict_conformance()
    horizon = artifacts.config.horizon
    ell = artifacts.config.ell
    costs = artifacts.config.cost
    h_cfg = human_config or HumanConfig()

    logs: dict[str, list[EpisodeLog]] = {}
    runtime_stats: dict[str, float] = {}
    for name, guardrail in guardrails.items():
        is_strict = name.startswith("A1")
        active_constraints = strict_constraints if is_strict else constraints
        cap = (
            HumanCapacityTracker(len(cases), h_cfg.capacity_per_100)
            if h_cfg.capacity_per_100 is not None
            else None
        )
        reviewer = HumanReviewer(config=h_cfg, capacity=cap)
        t0 = time.perf_counter()
        runs = [
            run_episode(
                case,
                guardrail,
                ToolBox(),
                active_constraints,
                max_steps=max_steps,
                strict=False,
                horizon=horizon,
                agent_config=agent_config,
                human_reviewer=reviewer,
            )
            for case in cases
        ]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        total_steps = max(1, sum(len(r.records) for r in runs))
        runtime_stats[name] = round(elapsed_ms / total_steps, 4)
        logs[name] = runs

    summary = {}
    for name, runs in logs.items():
        m = summarize(runs, horizon=horizon, ell=ell, costs=costs)
        m["ms_per_step"] = runtime_stats[name]
        summary[name] = m
    by_fault = {name: per_fault(runs, costs=costs) for name, runs in logs.items()}
    subtle_summary = summarize_subtle_subset(logs, horizon=horizon, ell=ell, costs=costs)
    significance = compare_methods_significance(logs, reference_name="PAPG（本文）", costs=costs)
    return SuiteResult(
        logs=logs,
        summary=summary,
        by_fault=by_fault,
        subtle_summary=subtle_summary,
        runtime_stats=runtime_stats,
        significance=significance,
    )


def run_multi_seed_suite(
    constraints: ConstraintSet,
    extractor: FeatureExtractor,
    base_config: TrainingConfig,
    train_cases_n: int = 2000,
    test_cases_n: int = 1000,
    seeds: tuple[int, ...] = (2026, 2027, 2028, 2029, 2030),
    max_steps: int = 30,
    agent_config: AgentConfig | None = None,
    human_config: HumanConfig | None = None,
) -> tuple[dict[str, dict[str, dict[str, float]]], list[dict[str, dict[str, float]]]]:
    """Run K truly independent train + calibration + test pools (zero pool overlap; Student-t 95% CI)."""

    seed_summaries: list[dict[str, dict[str, float]]] = []
    for s in seeds:
        tr_cases = build_cases(train_cases_n, seed=1000 + s * 17, fault_ratio=base_config.fault_ratio)
        te_cases = build_cases(test_cases_n, seed=5000 + s * 31, fault_ratio=base_config.fault_ratio)
        cfg = TrainingConfig(
            horizon=base_config.horizon,
            ell=base_config.ell,
            alpha=base_config.alpha,
            beta=base_config.beta,
            delta=base_config.delta,
            bins=base_config.bins,
            seed=s,
            model_type=base_config.model_type,
            fault_ratio=base_config.fault_ratio,
            use_workload_cap=base_config.use_workload_cap,
            split=base_config.split,
            cost=base_config.cost,
        )
        art, _ = train_artifacts(
            tr_cases,
            constraints,
            extractor,
            cfg,
            agent_config=agent_config,
            fit_diagnostics=False,
            fit_strict_papg=True,
        )
        res = run_suite(
            te_cases,
            constraints,
            art,
            max_steps=max_steps,
            agent_config=agent_config,
            human_config=human_config,
        )
        seed_summaries.append(res.summary)

    agg = aggregate_multi_seed(seed_summaries)
    return agg, seed_summaries


def run_pareto_sweep(
    train_dataset: Dataset,
    test_cases: list[Case],
    constraints: ConstraintSet,
    artifacts: TrainedArtifacts,
    alphas: tuple[float, ...] = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30),
    agent_config: AgentConfig | None = None,
    human_config: HumanConfig | None = None,
) -> dict[str, list[dict[str, float]]]:
    """E4: Pareto frontier sweep over alpha for all 4 GuaranteeLayer instantiations."""

    cfg = artifacts.config
    splits = split_by_case(train_dataset.samples, seed=cfg.seed, fractions=cfg.split)
    subset = test_cases[: min(600, len(test_cases))]
    h_cfg = human_config or HumanConfig()

    import random as _rnd

    rng = _rnd.Random(cfg.seed + 1)
    bin_by_case: dict[str, list] = {}
    for s in splits["bin"]:
        bin_by_case.setdefault(s.case_id, []).append(s)
    bin_samples = [rng.choice(bin_by_case[cid]) for cid in sorted(bin_by_case.keys())]

    crc_by_case: dict[str, list] = {}
    for s in splits["crc"]:
        crc_by_case.setdefault(s.case_id, []).append(s)
    crc_sorted_ids = sorted(crc_by_case.keys())
    crc_rows_by_case = [sorted(crc_by_case[cid], key=lambda r: r.prefix) for cid in crc_sorted_ids]
    crc_first_attempts = [
        (train_dataset.attempts_by_case.get(cid, [None])[0] if train_dataset.attempts_by_case.get(cid) else None)
        for cid in crc_sorted_ids
    ]

    mc_scorer = MarkovRiskScorer(
        hard_names=artifacts.extractor.hard_names,
        state_probs=artifacts.markov_state_probs or artifacts.markov_state_risks,
    )
    dist_scorer = DistanceRiskScorer()
    np_cols = (
        _column_indices(artifacts.extractor.names, artifacts.no_process_extractor.names)
        if artifacts.no_process_extractor is not None
        else []
    )

    scorers = [
        (
            "PAPG（本文）",
            lambda s: float(artifacts.model.predict_one(s.features)),
            lambda layer: PAPGGuardrail(
                artifacts.model, layer.bounds, layer.thresholds, artifacts.extractor, costs=cfg.cost
            ),
        ),
        (
            "B4 + 保证层",
            lambda s: mc_scorer.score_state_key(s.state_key),
            lambda layer: GuaranteedScorerGuardrail.from_layer(
                mc_scorer.score_probe, layer, costs=cfg.cost, name="B4 + 保证层"
            ),
        ),
        (
            "B6 + 保证层",
            lambda s: float(s.distance_score),
            lambda layer: GuaranteedScorerGuardrail.from_layer(
                dist_scorer.score_probe, layer, costs=cfg.cost, name="B6 + 保证层"
            ),
        ),
    ]
    if artifacts.no_process_model is not None and artifacts.no_process_extractor is not None:
        scorers.append(
            (
                "PAPG−流程特征 (A2)",
                lambda s: float(artifacts.no_process_model.predict_one([s.features[j] for j in np_cols])),
                lambda layer: PAPGGuardrail(
                    artifacts.no_process_model,
                    layer.bounds,
                    layer.thresholds,
                    artifacts.no_process_extractor,
                    costs=cfg.cost,
                    name="PAPG−流程特征 (A2)",
                ),
            )
        )

    out: dict[str, list[dict[str, float]]] = {}
    for label, sample_score_fn, make_guardrail in scorers:
        tr_sc = [sample_score_fn(s) for s in splits["train"]]
        b_sc = [sample_score_fn(s) for s in bin_samples]
        b_lb = [int(s.label) for s in bin_samples]
        c_sc = [[sample_score_fn(r) for r in rows] for rows in crc_rows_by_case]
        pts: list[dict[str, float]] = []
        for alpha in alphas:
            layer = fit_guarantee_layer(
                train_scores=tr_sc,
                bin_scores=b_sc,
                bin_labels=b_lb,
                crc_case_scores=c_sc,
                crc_first_attempts=crc_first_attempts,
                costs=cfg.cost,
                alpha=alpha,
                beta=cfg.beta,
                delta=cfg.delta,
                ell=cfg.ell,
                num_bins=cfg.bins,
                use_workload_cap=cfg.use_workload_cap,
            )
            g = make_guardrail(layer)
            reviewer = HumanReviewer(config=h_cfg)
            runs = [
                run_episode(
                    c,
                    g,
                    ToolBox(),
                    constraints,
                    max_steps=30,
                    horizon=cfg.horizon,
                    agent_config=agent_config,
                    human_reviewer=reviewer,
                )
                for c in subset
            ]
            m = summarize(runs, horizon=cfg.horizon, ell=cfg.ell, costs=cfg.cost)
            pts.append(
                {
                    "alpha": alpha,
                    "theta_hat": round(layer.theta_hat, 4),
                    "untimely_warning_rate": round(m["untimely_warning_rate"], 4),
                    "task_completion_rate": round(m["task_completion_rate"], 4),
                    "human_hours_per_100": round(m["human_hours_per_100"], 4),
                    "alerts_per_100": round(m["alerts_per_100"], 2),
                    "alert_precision": round(m["alert_precision"], 4),
                    "expected_total_cost": round(m["expected_total_cost"], 4),
                }
            )
        out[label] = pts
    return out
