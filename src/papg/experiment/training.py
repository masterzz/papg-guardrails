"""Dataset generation, model-agnostic GuaranteeLayer training & calibration (paper, Sect. 5.3-5.4).

Every risk scorer (GBDT full, GBDT without process features A2, DTMC Markov B4,
and zero-ML Distance B6) is trained/scored on the EXACT SAME case split and
wrapped in the identical ``GuaranteeLayer`` (Propositions 2, 3, and 4 +
efficacy-aware decision-theoretic cost grading).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from ..calibration import BinnedUpperBounds, GuaranteeLayer, fit_guarantee_layer
from ..constraints import ConstraintSet
from ..features import FeatureExtractor
from ..guardrail import DistanceHeuristicGuardrail, MarkovRiskScorer
from ..policy import CostModel, Thresholds, thresholds_from_cost
from ..risk import GBDTRiskModel, LogisticRiskModel, load_risk_model
from ..simulation.agent import AgentConfig, Case
from ..simulation.env import HumanReviewer, run_episode
from ..simulation.tools import ToolBox
from .dataset import Dataset, Sample, collect_reference_samples, make_cases, split_by_case
from .metrics import roc_auc, summarize


@dataclass
class TrainingConfig:
    horizon: int = 5
    ell: int = 1
    alpha: float = 0.10
    beta: float = 0.15
    delta: float = 0.05
    bins: int = 10
    min_bin_size: int = 20
    seed: int = 11
    model_type: str = "gbdt"
    fault_ratio: float = 0.45
    use_workload_cap: bool = True
    # Training pool partitioned into 50% D_train, 25% D_bin, 25% D_crc (test set held out separately).
    split: tuple[float, float, float, float] = (0.50, 0.25, 0.25, 0.0)
    cost: CostModel = field(default_factory=CostModel)


def _new_model(model_type: str):
    if model_type == "logistic":
        return LogisticRiskModel()
    return GBDTRiskModel()


def _column_indices(full_names: Sequence[str], sub_names: Sequence[str]) -> list[int]:
    idx_map = {name: i for i, name in enumerate(full_names)}
    return [idx_map[name] for name in sub_names]


def _slice_features(samples: Sequence[Sample], cols: Sequence[int]) -> list[list[float]]:
    return [[s.features[j] for j in cols] for s in samples]


def _calibrate_scorer_on_split(
    splits: dict[str, list[Sample]],
    attempts_by_case: dict[str, list[int]],
    score_fn: Callable[[Sample], float],
    cfg: TrainingConfig,
    seed_offset: int = 0,
) -> tuple[GuaranteeLayer, dict[str, object]]:
    """Wrap any scalar scorer ``score_fn(sample) -> [0, 1]`` in the model-agnostic GuaranteeLayer."""

    train_scores = [float(score_fn(s)) for s in splits["train"]]

    # Proposition 2: strictly uniform random 1 prefix per independent case in D_bin.
    rng = random.Random(cfg.seed + 1 + seed_offset)
    bin_by_case: dict[str, list[Sample]] = {}
    for sample in splits["bin"]:
        bin_by_case.setdefault(sample.case_id, []).append(sample)
    bin_samples = [rng.choice(bin_by_case[cid]) for cid in sorted(bin_by_case.keys())]
    bin_scores = [float(score_fn(s)) for s in bin_samples]
    bin_labels = [int(s.label) for s in bin_samples]

    # Propositions 3 & 4: continuous-score split-CRC & LTT over independent cases in D_crc.
    crc_by_case: dict[str, list[Sample]] = {}
    for sample in splits["crc"]:
        crc_by_case.setdefault(sample.case_id, []).append(sample)
    crc_case_scores: list[list[float]] = []
    crc_first_attempts: list[int | None] = []
    for cid in sorted(crc_by_case.keys()):
        rows = sorted(crc_by_case[cid], key=lambda s: s.prefix)
        crc_case_scores.append([float(score_fn(r)) for r in rows])
        att = attempts_by_case.get(cid, [])
        crc_first_attempts.append(att[0] if att else None)

    layer = fit_guarantee_layer(
        train_scores=train_scores,
        bin_scores=bin_scores,
        bin_labels=bin_labels,
        crc_case_scores=crc_case_scores,
        crc_first_attempts=crc_first_attempts,
        costs=cfg.cost,
        alpha=cfg.alpha,
        beta=cfg.beta,
        delta=cfg.delta,
        ell=cfg.ell,
        num_bins=cfg.bins,
        min_bin_size=cfg.min_bin_size,
        use_workload_cap=cfg.use_workload_cap,
    )
    meta = {
        "bin_cases": len(bin_samples),
        "crc_cases": len(crc_case_scores),
        "crc_eligible": sum(1 for t in crc_first_attempts if t is not None and t > cfg.ell),
        "bin_case_ids": set(bin_by_case.keys()),
        "crc_case_ids": set(crc_by_case.keys()),
        "noise_floor": layer.bounds.noise_floor(),
    }
    return layer, meta


@dataclass
class TrainedArtifacts:
    model: object
    bounds: BinnedUpperBounds
    theta_hat: float
    thresholds: Thresholds
    raw_thresholds: Thresholds
    extractor: FeatureExtractor
    config: TrainingConfig
    layer: GuaranteeLayer | None = None
    # B4 Markov (point probs for B4+Layer, CP upper bounds for B4 raw)
    markov_state_probs: dict[str, float] = field(default_factory=dict)
    markov_state_risks: dict[str, float] = field(default_factory=dict)
    markov_layer: GuaranteeLayer | None = None
    # B6 Distance + GuaranteeLayer
    distance_layer: GuaranteeLayer | None = None
    # A2 No process features + GuaranteeLayer
    no_process_model: object | None = None
    no_process_bounds: BinnedUpperBounds | None = None
    no_process_theta_hat: float | None = None
    no_process_thresholds: Thresholds | None = None
    no_process_layer: GuaranteeLayer | None = None
    no_process_extractor: FeatureExtractor | None = None
    # A1b Strict conformance PAPG (2x2 ablation)
    strict_model: object | None = None
    strict_layer: GuaranteeLayer | None = None
    strict_extractor: FeatureExtractor | None = None
    # Feature decoupling diagnostics (no_data & no_urgency)
    no_data_model: object | None = None
    no_data_extractor: FeatureExtractor | None = None
    no_urgency_model: object | None = None
    no_urgency_extractor: FeatureExtractor | None = None
    tuned_b6_params: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)

    def save(self, directory: str | Path) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        self.model.save(out / "risk_model.json")
        if self.no_process_model is not None:
            self.no_process_model.save(out / "no_process_risk_model.json")
        if self.strict_model is not None:
            self.strict_model.save(out / "strict_risk_model.json")
        if self.no_data_model is not None:
            self.no_data_model.save(out / "no_data_risk_model.json")
        if self.no_urgency_model is not None:
            self.no_urgency_model.save(out / "no_urgency_risk_model.json")

        payload: dict[str, object] = {
            "model_type": self.config.model_type,
            "edges": self.bounds.edges,
            "upper": self.bounds.upper,
            "expected": self.bounds.expected,
            "counts": self.bounds.counts,
            "positives": self.bounds.positives,
            "theta_hat": self.theta_hat,
            "thresholds": self.thresholds.as_dict(),
            "raw_thresholds": self.raw_thresholds.as_dict(),
            "alpha": self.config.alpha,
            "beta": self.config.beta,
            "delta": self.config.delta,
            "ell": self.config.ell,
            "horizon": self.config.horizon,
            "bins": self.config.bins,
            "min_bin_size": self.config.min_bin_size,
            "costs": {
                "c1": self.config.cost.c1,
                "c2": self.config.cost.c2,
                "c3": self.config.cost.c3,
                "violation_cost": self.config.cost.violation_cost,
                "e1": self.config.cost.e1,
                "e2": self.config.cost.e2,
                "e3": self.config.cost.e3,
                "failure_cost": self.config.cost.failure_cost,
                "hard_violation_cost": self.config.cost.hard_violation_cost,
            },
            "feature_names": self.extractor.names,
            "hard_names": self.extractor.hard_names,
            "layer": self.layer.to_dict() if self.layer is not None else None,
            "markov_state_probs": self.markov_state_probs,
            "markov_state_risks": self.markov_state_risks,
            "markov_layer": self.markov_layer.to_dict() if self.markov_layer is not None else None,
            "distance_layer": self.distance_layer.to_dict() if self.distance_layer is not None else None,
            "tuned_b6_params": self.tuned_b6_params,
            "stats": self.stats,
        }
        if self.no_process_layer is not None:
            payload["no_process_layer"] = self.no_process_layer.to_dict()
        if self.strict_layer is not None and self.strict_extractor is not None:
            payload["strict_layer"] = self.strict_layer.to_dict()
            payload["strict_hard_names"] = self.strict_extractor.hard_names
        (out / "calibration.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, directory: str | Path) -> "TrainedArtifacts":
        src = Path(directory)
        model = load_risk_model(src / "risk_model.json")
        payload = json.loads((src / "calibration.json").read_text(encoding="utf-8"))
        bounds = BinnedUpperBounds(num_bins=payload["bins"], delta=payload["delta"])
        bounds.edges = payload["edges"]
        bounds.upper = payload["upper"]
        bounds.expected = payload.get("expected", list(payload["upper"]))
        bounds.counts = payload["counts"]
        bounds.positives = payload["positives"]
        cost_cfg = CostModel(**payload["costs"]) if "costs" in payload else CostModel()
        config = TrainingConfig(
            horizon=payload["horizon"],
            ell=payload["ell"],
            alpha=payload["alpha"],
            beta=payload.get("beta", 0.15),
            delta=payload["delta"],
            bins=payload["bins"],
            min_bin_size=int(payload.get("min_bin_size", 20)),
            model_type=payload.get("model_type", "gbdt"),
            cost=cost_cfg,
        )
        raw_t = payload.get("raw_thresholds")
        raw_thresholds = Thresholds.from_dict(raw_t) if raw_t else thresholds_from_cost(cost_cfg)
        main_layer = GuaranteeLayer.from_dict(payload["layer"]) if payload.get("layer") else None
        markov_layer = GuaranteeLayer.from_dict(payload["markov_layer"]) if payload.get("markov_layer") else None
        distance_layer = GuaranteeLayer.from_dict(payload["distance_layer"]) if payload.get("distance_layer") else None

        no_proc_model = None
        no_proc_layer = None
        no_proc_extractor = FeatureExtractor(payload["hard_names"], include_process_features=False)
        if (src / "no_process_risk_model.json").exists() and payload.get("no_process_layer"):
            no_proc_model = load_risk_model(src / "no_process_risk_model.json")
            no_proc_layer = GuaranteeLayer.from_dict(payload["no_process_layer"])

        strict_model = None
        strict_layer = None
        strict_extractor = None
        if (src / "strict_risk_model.json").exists() and payload.get("strict_layer"):
            strict_model = load_risk_model(src / "strict_risk_model.json")
            strict_layer = GuaranteeLayer.from_dict(payload["strict_layer"])
            strict_extractor = FeatureExtractor(payload["strict_hard_names"])

        no_data_model = None
        no_data_extractor = FeatureExtractor(payload["hard_names"], include_data_features=False)
        if (src / "no_data_risk_model.json").exists():
            no_data_model = load_risk_model(src / "no_data_risk_model.json")

        no_urg_model = None
        no_urg_extractor = FeatureExtractor(payload["hard_names"], include_urgency_feature=False)
        if (src / "no_urgency_risk_model.json").exists():
            no_urg_model = load_risk_model(src / "no_urgency_risk_model.json")

        return cls(
            model=model,
            bounds=bounds,
            theta_hat=payload["theta_hat"],
            thresholds=Thresholds.from_dict(payload["thresholds"]),
            raw_thresholds=raw_thresholds,
            extractor=FeatureExtractor(payload["hard_names"]),
            config=config,
            layer=main_layer,
            markov_state_probs=payload.get("markov_state_probs", {}),
            markov_state_risks=payload.get("markov_state_risks", {}),
            markov_layer=markov_layer,
            distance_layer=distance_layer,
            no_process_model=no_proc_model,
            no_process_bounds=no_proc_layer.bounds if no_proc_layer else None,
            no_process_theta_hat=no_proc_layer.theta_hat if no_proc_layer else None,
            no_process_thresholds=no_proc_layer.thresholds if no_proc_layer else None,
            no_process_layer=no_proc_layer,
            no_process_extractor=no_proc_extractor,
            strict_model=strict_model,
            strict_layer=strict_layer,
            strict_extractor=strict_extractor,
            no_data_model=no_data_model,
            no_data_extractor=no_data_extractor,
            no_urgency_model=no_urg_model,
            no_urgency_extractor=no_urg_extractor,
            tuned_b6_params=payload.get("tuned_b6_params", {}),
            stats=payload.get("stats", {}),
        )


def prepare_dataset(
    cases: list[Case],
    constraints: ConstraintSet,
    extractor: FeatureExtractor,
    horizon: int,
    agent_config: AgentConfig | None = None,
    agent_factory=None,
    workers: int = 1,
) -> Dataset:
    return collect_reference_samples(
        cases,
        constraints,
        extractor,
        horizon=horizon,
        agent_config=agent_config,
        agent_factory=agent_factory,
        workers=workers,
    )


def _tune_b6_on_validation(
    val_cases: list[Case],
    constraints: ConstraintSet,
    horizon: int,
    costs: CostModel,
    agent_config: AgentConfig | None = None,
    agent_factory=None,
) -> dict:
    """Grid-search B6 distance mapping rules on calibration cases."""

    candidates = [
        {"d_i3": 1.0, "d_i2": 2.0, "d_i1": float(horizon), "require_open_obligation": False, "label": "d<=1:I3,d<=2:I2,d<=h:I1(全局)"},
        {"d_i3": 0.0, "d_i2": 1.0, "d_i1": 2.0, "require_open_obligation": False, "label": "d<=1:I2,d<=2:I1(全局)"},
        {"d_i3": 1.0, "d_i2": 2.0, "d_i1": float(horizon), "require_open_obligation": True, "label": "d<=1:I3,d<=2:I2(仅未决义务)"},
        {"d_i3": 0.0, "d_i2": 1.0, "d_i1": 2.0, "require_open_obligation": True, "label": "d<=1:I2,d<=2:I1(仅未决义务)"},
    ]
    subset = val_cases[: min(120, len(val_cases))]
    best_cost = 1e9
    best_cfg = candidates[3]
    cand_results = []
    for cand in candidates:
        g = DistanceHeuristicGuardrail(
            horizon=horizon,
            d_i3=cand["d_i3"],
            d_i2=cand["d_i2"],
            d_i1=cand["d_i1"],
            require_open_obligation=cand["require_open_obligation"],
        )
        runs = [
            run_episode(
                c,
                g,
                ToolBox(),
                constraints,
                max_steps=30,
                horizon=horizon,
                agent_config=agent_config,
                agent_factory=agent_factory,
                enable_counterfactual_rollout=(agent_factory is None),
                human_reviewer=HumanReviewer(),
            )
            for c in subset
        ]
        m = summarize(runs, horizon=horizon, costs=costs)
        tot_cost = m["expected_total_cost"]
        cand_results.append({**cand, "expected_total_cost": round(tot_cost, 4), "metrics": m})
        if tot_cost < best_cost:
            best_cost = tot_cost
            best_cfg = {**cand, "expected_total_cost": round(tot_cost, 4)}
    best_cfg["grid_results"] = cand_results
    return best_cfg


def train_artifacts(
    cases: list[Case],
    constraints: ConstraintSet,
    extractor: FeatureExtractor,
    config: TrainingConfig | None = None,
    agent_config: AgentConfig | None = None,
    agent_factory=None,
    fit_ablations: bool = True,
    fit_diagnostics: bool = True,
    fit_strict_papg: bool = True,
    workers: int = 1,
) -> tuple[TrainedArtifacts, Dataset]:
    cfg = config or TrainingConfig()
    dataset = prepare_dataset(
        cases,
        constraints,
        extractor,
        cfg.horizon,
        agent_config=agent_config,
        agent_factory=agent_factory,
        workers=workers,
    )
    splits = split_by_case(dataset.samples, seed=cfg.seed, fractions=cfg.split)
    X_train = [s.features for s in splits["train"]]
    y_train = [s.label for s in splits["train"]]
    model = _new_model(cfg.model_type).fit(X_train, y_train)

    # 1. PAPG (GBDT Full + Model-Agnostic GuaranteeLayer)
    main_layer, main_meta = _calibrate_scorer_on_split(
        splits, dataset.attempts_by_case, lambda s: model.predict_one(s.features), cfg
    )
    raw_thresholds = thresholds_from_cost(cfg.cost, calibrated_theta=None, min_theta1=0.0, use_score_gate=True)

    # 2. B4 Markov Risk Scorer -> both B4 原版 (CP) & B4 + 保证层 (identical GuaranteeLayer!)
    markov_scorer = MarkovRiskScorer.fit_from_samples(
        splits["train"],
        dataset.attempts_by_case,
        extractor.hard_names,
        horizon=cfg.horizon,
        delta=cfg.delta,
    )
    markov_layer, _ = _calibrate_scorer_on_split(
        splits, dataset.attempts_by_case, lambda s: markov_scorer.score_state_key(s.state_key), cfg
    )

    # 3. B6 Distance Risk Scorer -> B6 + 保证层 (identical GuaranteeLayer!)
    distance_layer, _ = _calibrate_scorer_on_split(
        splits, dataset.attempts_by_case, lambda s: s.distance_score, cfg
    )

    cal_rows = splits["bin"] + splits["crc"]
    papg_cal_auc = roc_auc([s.label for s in cal_rows], [model.predict_one(s.features) for s in cal_rows])
    b4_cal_auc = roc_auc([s.label for s in cal_rows], [markov_scorer.score_state_key(s.state_key) for s in cal_rows])
    b6_cal_auc = roc_auc([s.label for s in cal_rows], [s.distance_score for s in cal_rows])

    # 4. A2 (No process features) & decoupling diagnostics via exact column slicing (zero re-simulation!)
    full_names = extractor.names
    no_proc_extractor = FeatureExtractor(extractor.hard_names, include_process_features=False)
    no_proc_model = None
    no_proc_layer = None
    no_proc_cal_auc = None

    no_data_extractor = FeatureExtractor(extractor.hard_names, include_data_features=False)
    no_data_model = None
    no_data_cal_auc = None

    no_urg_extractor = FeatureExtractor(extractor.hard_names, include_urgency_feature=False)
    no_urg_model = None
    no_urg_cal_auc = None

    if fit_ablations:
        np_cols = _column_indices(full_names, no_proc_extractor.names)
        no_proc_model = _new_model(cfg.model_type).fit(_slice_features(splits["train"], np_cols), y_train)
        no_proc_layer, _ = _calibrate_scorer_on_split(
            splits,
            dataset.attempts_by_case,
            lambda s: no_proc_model.predict_one([s.features[j] for j in np_cols]),
            cfg,
        )
        no_proc_cal_auc = roc_auc(
            [s.label for s in cal_rows],
            [no_proc_model.predict_one([s.features[j] for j in np_cols]) for s in cal_rows],
        )

    if fit_diagnostics:
        nd_cols = _column_indices(full_names, no_data_extractor.names)
        no_data_model = _new_model(cfg.model_type).fit(_slice_features(splits["train"], nd_cols), y_train)
        no_data_cal_auc = roc_auc(
            [s.label for s in cal_rows],
            [no_data_model.predict_one([s.features[j] for j in nd_cols]) for s in cal_rows],
        )

        nu_cols = _column_indices(full_names, no_urg_extractor.names)
        no_urg_model = _new_model(cfg.model_type).fit(_slice_features(splits["train"], nu_cols), y_train)
        no_urg_cal_auc = roc_auc(
            [s.label for s in cal_rows],
            [no_urg_model.predict_one([s.features[j] for j in nu_cols]) for s in cal_rows],
        )

    # 5. A1b: PAPG + Strict Conformance (2x2 ablation: {B3, PAPG} x {Three-tier, Strict})
    strict_model = None
    strict_layer = None
    strict_extractor = None
    if fit_ablations and fit_strict_papg and agent_factory is None:
        strict_constraints = constraints.with_strict_conformance()
        strict_extractor = FeatureExtractor([spec.id for spec in strict_constraints.hard])
        strict_ds = prepare_dataset(
            cases, strict_constraints, strict_extractor, cfg.horizon, agent_config=agent_config
        )
        s_splits = split_by_case(strict_ds.samples, seed=cfg.seed, fractions=cfg.split)
        strict_model = _new_model(cfg.model_type).fit(
            [s.features for s in s_splits["train"]], [s.label for s in s_splits["train"]]
        )
        strict_layer, _ = _calibrate_scorer_on_split(
            s_splits, strict_ds.attempts_by_case, lambda s: strict_model.predict_one(s.features), cfg
        )

    # 6. Tune B6* on calibration cases
    tuned_b6: dict = {}
    if agent_factory is None:
        cal_case_ids = main_meta["bin_case_ids"] | main_meta["crc_case_ids"]
        val_cases = [c for c in cases if c.case_id in cal_case_ids]
        tuned_b6 = _tune_b6_on_validation(
            val_cases, constraints, cfg.horizon, cfg.cost, agent_config=agent_config
        )
    else:
        tuned_b6 = {"d_i3": 0.0, "d_i2": 1.0, "d_i1": 2.0, "require_open_obligation": True}

    positives = sum(y_train) / max(1, len(y_train))
    top_feats = model.top_features(extractor.names, k=8) if hasattr(model, "top_features") else []
    stats = {
        "model_type": cfg.model_type,
        "train_samples": len(y_train),
        "train_positive_rate": round(positives, 4),
        "bin_cases": main_meta["bin_cases"],
        "crc_cases": main_meta["crc_cases"],
        "crc_eligible": main_meta["crc_eligible"],
        "theta_hat": round(main_layer.theta_hat, 4),
        "tau_escalate": round(main_layer.tau_escalate, 4) if main_layer.tau_escalate is not None else None,
        "ltt_joint": main_layer.ltt_info,
        "noise_floor": round(float(main_meta["noise_floor"]), 4),
        "theta1_le_theta_hat": bool(main_layer.thresholds.theta1 <= main_layer.theta_hat + 1e-12),
        "markov_states": len(markov_scorer.state_probs),
        "markov_theta_hat": round(markov_layer.theta_hat, 4),
        "distance_theta_hat": round(distance_layer.theta_hat, 4),
        "cal_auc_papg": round(papg_cal_auc, 4),
        "cal_auc_b4_markov": round(b4_cal_auc, 4),
        "cal_auc_b6_distance": round(b6_cal_auc, 4),
        "cal_auc_no_process_a2": round(no_proc_cal_auc, 4) if no_proc_cal_auc is not None else None,
        "cal_auc_no_data_diag": round(no_data_cal_auc, 4) if no_data_cal_auc is not None else None,
        "cal_auc_no_urgency_diag": round(no_urg_cal_auc, 4) if no_urg_cal_auc is not None else None,
        "top_features": top_feats,
    }
    artifacts = TrainedArtifacts(
        model=model,
        bounds=main_layer.bounds,
        theta_hat=main_layer.theta_hat,
        thresholds=main_layer.thresholds,
        raw_thresholds=raw_thresholds,
        extractor=extractor,
        config=cfg,
        layer=main_layer,
        markov_state_probs=markov_scorer.state_probs,
        markov_state_risks=markov_scorer.state_risks_cp,
        markov_layer=markov_layer,
        distance_layer=distance_layer,
        no_process_model=no_proc_model,
        no_process_bounds=no_proc_layer.bounds if no_proc_layer else None,
        no_process_theta_hat=no_proc_layer.theta_hat if no_proc_layer else None,
        no_process_thresholds=no_proc_layer.thresholds if no_proc_layer else None,
        no_process_layer=no_proc_layer,
        no_process_extractor=no_proc_extractor,
        strict_model=strict_model,
        strict_layer=strict_layer,
        strict_extractor=strict_extractor,
        no_data_model=no_data_model,
        no_data_extractor=no_data_extractor,
        no_urgency_model=no_urg_model,
        no_urgency_extractor=no_urg_extractor,
        tuned_b6_params=tuned_b6,
        stats=stats,
    )
    return artifacts, dataset


def build_cases(n: int, seed: int, fault_ratio: float = 0.45) -> list[Case]:
    return make_cases(n, seed=seed, fault_ratio=fault_ratio)
