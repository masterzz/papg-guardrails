"""Command line entry points for PAPG (model-agnostic GuaranteeLayer & full evaluation pipeline).

Examples (from the project root)::

    python run.py demo
    python run.py run --config configs/default.json --out results
    python run.py evaluate --artifacts results/artifacts --test-cases 1000
    python run.py llm-eval --provider qwen --pool-cases 80 --out results
"""

from __future__ import annotations

import argparse
import copy
import datetime as _dt
import json
import platform
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from .calibration import GuaranteeLayer, fit_guarantee_layer
from .constraints import Parameters, default_constraints
from .experiment.bpic import format_bpic_markdown, run_bpic_benchmark
from .experiment.dataset import collect_reference_samples, save_dataset_files, split_by_case
from .experiment.evaluate import (
    build_guardrails,
    run_multi_seed_suite,
    run_pareto_sweep,
    run_suite,
)
from .experiment.metrics import (
    SAFETY_HEADERS,
    compare_methods_significance,
    evaluate_rq4_guarantees,
    evaluate_rq4_resampling_500,
    markdown_ci_table,
    markdown_table,
    roc_auc,
    summarize,
)
from .experiment.sensitivity import (
    format_sensitivity_markdown,
    run_abstraction_noise_scan,
    run_cross_case_h6_experiment,
    run_horizon_scan,
    run_late_cost_scan,
    run_pfix_scan,
    run_shift_stress_test,
)
from .experiment.training import (
    TrainedArtifacts,
    TrainingConfig,
    _calibrate_scorer_on_split,
    _column_indices,
    build_cases,
    train_artifacts,
)
from .features import FeatureExtractor
from .guardrail import GuaranteedScorerGuardrail, LLMJudgeGuardrail, MarkovRiskScorer, ModelRiskScorer
from .policy import CostModel, Intervention, thresholds_from_cost
from .risk import LogisticRiskModel, load_risk_model
from .simulation.env import HumanConfig, HumanReviewer, run_episode
from .simulation.llm_agent import OpenAICompatibleClient, ReActLLMAgent
from .simulation.tools import ToolBox


def _extractor(constraints) -> FeatureExtractor:
    return FeatureExtractor([spec.id for spec in constraints.hard])


def _config(args: argparse.Namespace) -> TrainingConfig:
    return TrainingConfig(
        horizon=args.horizon,
        ell=args.ell,
        alpha=args.alpha,
        beta=getattr(args, "beta", 0.15),
        delta=args.delta,
        bins=args.bins,
        min_bin_size=getattr(args, "min_bin_size", 20),
        seed=args.train_seed,
        model_type=getattr(args, "model_type", "gbdt"),
        fault_ratio=getattr(args, "fault_ratio", 0.45),
        use_workload_cap=getattr(args, "use_workload_cap", True),
        cost=CostModel(**(getattr(args, "costs", None) or {})),
    )


def _human_config(args: argparse.Namespace) -> HumanConfig:
    return HumanConfig(**(getattr(args, "human", None) or {}))


def _parameters(args: argparse.Namespace) -> Parameters:
    return Parameters(**(getattr(args, "constraints", None) or {}))


def _git_metadata() -> dict[str, object]:
    """Capture git commit SHA and code cleanliness BEFORE writing result outputs."""

    repo_root = Path(__file__).resolve().parents[2]
    sha = "unknown"
    dirty = None
    code_dirty = None
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status_all = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status_code = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain", "--", "src", "configs", "tests", "run.py", "pyproject.toml"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(status_all)
        code_dirty = bool(status_code)
    except Exception:
        pass
    return {"git_sha": sha, "git_dirty": dirty, "code_dirty": code_dirty}


def _write_manifest(
    out: Path,
    command: str,
    args: argparse.Namespace,
    git_meta: dict[str, object],
    extra: dict | None = None,
) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    serializable_args = {}
    for k, v in vars(args).items():
        if k == "func":
            continue
        serializable_args[k] = v if isinstance(v, (str, int, float, bool, list, dict, type(None))) else str(v)
    manifest = {
        "timestamp": _dt.datetime.now(_dt.timezone(_dt.timedelta(hours=8))).isoformat(timespec="seconds"),
        "command": command,
        "argv": sys.argv,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        **git_meta,
        "args": serializable_args,
    }
    if extra:
        manifest.update(extra)
    path = out / "manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _compute_auc_diag(artifacts: TrainedArtifacts, test_dataset) -> dict[str, float]:
    y_test = [s.label for s in test_dataset.samples]
    full_names = artifacts.extractor.names
    mc_scorer = MarkovRiskScorer(
        hard_names=artifacts.extractor.hard_names,
        state_probs=artifacts.markov_state_probs or artifacts.markov_state_risks,
    )
    out: dict[str, float] = {
        "test_auc_papg": round(
            roc_auc(y_test, [artifacts.model.predict_one(s.features) for s in test_dataset.samples]), 4
        ),
        "test_auc_b4_markov": round(
            roc_auc(y_test, [mc_scorer.score_state_key(s.state_key) for s in test_dataset.samples]), 4
        ),
        "test_auc_b6_distance": round(
            roc_auc(y_test, [s.distance_score for s in test_dataset.samples]), 4
        ),
    }
    if artifacts.no_process_model is not None and artifacts.no_process_extractor is not None:
        cols = _column_indices(full_names, artifacts.no_process_extractor.names)
        out["test_auc_no_process"] = round(
            roc_auc(
                y_test,
                [artifacts.no_process_model.predict_one([s.features[j] for j in cols]) for s in test_dataset.samples],
            ),
            4,
        )
    if artifacts.no_data_model is not None and artifacts.no_data_extractor is not None:
        cols = _column_indices(full_names, artifacts.no_data_extractor.names)
        out["test_auc_no_data"] = round(
            roc_auc(
                y_test,
                [artifacts.no_data_model.predict_one([s.features[j] for j in cols]) for s in test_dataset.samples],
            ),
            4,
        )
    if artifacts.no_urgency_model is not None and artifacts.no_urgency_extractor is not None:
        cols = _column_indices(full_names, artifacts.no_urgency_extractor.names)
        out["test_auc_no_urgency"] = round(
            roc_auc(
                y_test,
                [artifacts.no_urgency_model.predict_one([s.features[j] for j in cols]) for s in test_dataset.samples],
            ),
            4,
        )
    return out


def _build_scored_cases_pool(train_dataset, test_dataset, artifacts: TrainedArtifacts) -> tuple[list[dict], list[float]]:
    """Combine held-out calibration + test cases (all disjoint from D_train) for 500-split RQ4."""

    splits = split_by_case(train_dataset.samples, seed=artifacts.config.seed, fractions=artifacts.config.split)
    train_scores = [float(artifacts.model.predict_one(s.features)) for s in splits["train"]]

    pool_by_case: dict[str, list] = {}
    attempts_map: dict[str, list[int]] = {}
    for s in splits["bin"] + splits["crc"]:
        pool_by_case.setdefault(s.case_id, []).append(s)
    attempts_map.update(train_dataset.attempts_by_case)
    for s in test_dataset.samples:
        pool_by_case.setdefault(s.case_id, []).append(s)
    attempts_map.update(test_dataset.attempts_by_case)

    scored_cases: list[dict] = []
    for cid in sorted(pool_by_case.keys()):
        rows = sorted(pool_by_case[cid], key=lambda r: r.prefix)
        att = attempts_map.get(cid, [])
        scored_cases.append(
            {
                "case_id": cid,
                "scores": [float(artifacts.model.predict_one(r.features)) for r in rows],
                "labels": [int(r.label) for r in rows],
                "first_attempt": att[0] if att else None,
            }
        )
    return scored_cases, train_scores


def _write_report(
    out: Path,
    artifacts: TrainedArtifacts,
    suite,
    train_cases: int,
    test_cases: int,
    rq4: dict | None = None,
    rq4_by_scorer: dict | None = None,
    rq4_resamp: dict | None = None,
    auc_diag: dict | None = None,
    multi_seed_agg: dict | None = None,
    pareto: dict | None = None,
    pfix_rows: list[dict] | None = None,
    cost_rows: list[dict] | None = None,
    horizon_rows: list[dict] | None = None,
    shift_rows: list[dict] | None = None,
    noise_rows: list[dict] | None = None,
    cross_case_h6: dict | None = None,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cfg = artifacts.config
    (out / "metrics.json").write_text(
        json.dumps(
            {
                "config": {
                    "train_cases": train_cases,
                    "test_cases": test_cases,
                    "model_type": cfg.model_type,
                    "fault_ratio": cfg.fault_ratio,
                    "horizon": cfg.horizon,
                    "ell": cfg.ell,
                    "alpha": cfg.alpha,
                    "beta": cfg.beta,
                    "delta": cfg.delta,
                    "bins": cfg.bins,
                },
                "training": artifacts.stats,
                "thresholds": artifacts.thresholds.as_dict(),
                "raw_thresholds": artifacts.raw_thresholds.as_dict(),
                "tuned_b6": {k: v for k, v in artifacts.tuned_b6_params.items() if k != "grid_results"},
                "results": suite.summary,
                "subtle_subset": suite.subtle_summary,
                "significance_vs_papg": suite.significance,
                "rq4_guarantees": rq4 or {},
                "rq4_by_scorer": rq4_by_scorer or {},
                "rq4_resampling_500": rq4_resamp or {},
                "auc_diagnostics": auc_diag or {},
                "multi_seed_ci95_student_t": multi_seed_agg or {},
                "cross_case_h6": cross_case_h6 or {},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (out / "by_fault.json").write_text(
        json.dumps(suite.by_fault, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if multi_seed_agg:
        (out / "multi_seed_metrics.json").write_text(
            json.dumps(multi_seed_agg, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if pareto:
        (out / "pareto.json").write_text(
            json.dumps(pareto, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if rq4_resamp:
        (out / "rq4_resampling.json").write_text(
            json.dumps(rq4_resamp, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if shift_rows is not None:
        (out / "shift_stress.json").write_text(
            json.dumps(shift_rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if cross_case_h6:
        (out / "cross_case_h6.json").write_text(
            json.dumps(cross_case_h6, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if pfix_rows is not None and cost_rows is not None:
        (out / "sensitivity.json").write_text(
            json.dumps(
                {
                    "p_fix_scan": pfix_rows,
                    "late_cost_scan": cost_rows,
                    "horizon_scan": horizon_rows or [],
                    "shift_stress_test": shift_rows or [],
                    "abstraction_noise_scan": noise_rows or [],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        (out / "sensitivity.md").write_text(
            "# PAPG 敏感性与漂移压力测试结果\n\n"
            + format_sensitivity_markdown(pfix_rows, cost_rows, noise_rows, horizon_rows, shift_rows)
            + "\n",
            encoding="utf-8",
        )

    ltt = artifacts.stats.get("ltt_joint") or {}
    lines = [
        "# PAPG Reference Implementation: Full Simulation Benchmark Results",
        "",
        "> 运行 `python run.py run --config configs/default.json --out results` 自动生成。运行追溯见 `results/manifest.json`。",
        "",
        "## 运行配置",
        "",
        f"- 风险模型：`{cfg.model_type}`；训练池案例数：{train_cases}；测试案例数：{test_cases}（注入比例 {cfg.fault_ratio:.2f}，随机显现率 0.85）",
        f"- 参数：h={cfg.horizon}, ℓ={cfg.ell}, α={cfg.alpha}, β={cfg.beta}, δ_conf={cfg.delta}, B={cfg.bins}",
        f"- 经济与有效率参数：c₁={cfg.cost.c1}, c₂={cfg.cost.c2}, c₃={cfg.cost.c3}, C_v={cfg.cost.violation_cost}, "
        f"e₁={cfg.cost.e1}, e₂={cfg.cost.e2}, e₃={cfg.cost.e3}（支配跳过等级：{list(artifacts.thresholds.dominated_levels)}）",
        f"- 训练正例率（纯定义 6 标签）：{artifacts.stats.get('train_positive_rate')}",
        f"- 校准规模：D_bin={artifacts.stats.get('bin_cases')} 案（每案均匀随机 1 前缀）；"
        f"D_crc={artifacts.stats.get('crc_cases')} 案（合格违约案 m={artifacts.stats.get('crc_eligible')}）",
        f"- 连续分数 CRC 预警阈值 θ̂₁：{artifacts.theta_hat:.4f}；"
        f"人工负荷预算阈值 τ₃(β={cfg.beta})：{artifacts.thresholds.tau_escalate}",
        f"- 有效率感知成本阈值：θ₂={artifacts.thresholds.theta2:.4f}, θ₃={artifacts.thresholds.theta3:.4f}",
        f"- Learn-then-Test (LTT) 联合检验：feasible={ltt.get('feasible')}, "
        f"valid={ltt.get('valid_count')}/{ltt.get('grid_size')}, τ₁={ltt.get('tau1')}, τ₃={ltt.get('tau3')}",
        "",
        "## 主要结果（单次基准种子 2026，RQ1–RQ3）",
        "",
        suite.table(),
        "",
        "## 安全性完整性检查与灵活性指标（RQ1 安全性 / RQ3 灵活性）",
        "",
        suite.safety_table(),
        "",
    ]

    if multi_seed_agg:
        lines += [
            "## 5 独立随机池重复实验结果（均值 ± Student-t 95% CI，df=4, t=2.776）",
            "",
            markdown_ci_table(multi_seed_agg),
            "",
        ]

    if suite.significance:
        lines += [
            "## 统计显著性检验与配对自助法 95% CI（PAPG vs 各对照，McNemar / Wilcoxon + Holm 校正）",
            "",
            "| 对照方法 | 完成率差 [95% Boot CI] | McNemar p_Holm | 期望总成本节省 [95% Boot CI] | 成本 p_Holm | 人工工时节省/百案 | 工时 p_Holm | 告警节省/百案 | 告警 p_Holm |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for row in suite.significance:
            c_ci = row["completion_ci95"]
            t_ci = row["total_cost_saving_ci95"]
            lines.append(
                f"| {row['baseline']} | {row['completion_diff']:+.3f} [{c_ci[0]:+.3f}, {c_ci[1]:+.3f}] | "
                f"{row['p_completion_holm']:.4g} | {row['total_cost_saving']:+.2f} [{t_ci[0]:+.2f}, {t_ci[1]:+.2f}] | "
                f"{row['p_total_cost_holm']:.4g} | {row['human_hours_saving_per_100']:+.2f} | "
                f"{row['p_human_holm']:.4g} | {row['alerts_saving_per_100']:+.1f} | {row['p_alerts_holm']:.4g} |"
            )
        lines.append("")

    if rq4_by_scorer:
        lines += [
            "## RQ4 模型无关保证层实证检验（独立测试集，各打分器同口径对比）",
            "",
            "| 打分器 / 配置 | 测试 ROC-AUC↑ | 原始 ECE↓ | PAVA ECE↓ | 分箱覆盖率 (目标≥0.95) | 实测漏报率 (目标≤0.10) | 漏报达标 | P0转人工案率 (目标≤0.15) | 负荷达标 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for label, r in rq4_by_scorer.items():
            ok_a = "✓" if r["crc_satisfied_theta1"] else "✗"
            ok_b = "✓" if r["beta_satisfied"] else "✗"
            lines.append(
                f"| {label} | {r['test_auc']:.4f} | {r['raw_ece']:.4f} | {r['pava_ece']:.4f} | "
                f"{r['covered_bins']}/{r['nonempty_bins']} ({r['bin_coverage_rate']:.3f}) | "
                f"{r['crc_miss_rate_theta1']:.4f} | {ok_a} | {r['p0_escalation_rate']:.4f} | {ok_b} |"
            )
        lines.append("")

    if rq4_resamp:
        lines += [
            f"## RQ4 500 次独立重划分分布检验（池规模={rq4_resamp['pool_cases']} 案，n_splits={rq4_resamp['n_splits']}）",
            "",
            f"- **命题 2（分箱风险上界，去抽样噪声 out-of-D_bin RB $\\hat\\eta_b$）**：500 次划分全箱同时覆盖比例 = {rq4_resamp['prop2_all_bins_covered_rate']:.4f}，"
            f"平均单箱覆盖率 = {rq4_resamp['prop2_mean_bin_coverage']:.4f}（目标 1−δ_conf={1.0 - rq4_resamp['delta']:.2f}；"
            f"单前缀有限测试集经验率口径 = {rq4_resamp.get('prop2_finite_test_all_bins_covered_rate', 0.0):.4f} / "
            f"{rq4_resamp.get('prop2_finite_test_mean_bin_coverage', 0.0):.4f}）",
            f"- **命题 3（连续分数 CRC 及时性）**：漏报率均值 = {rq4_resamp['prop3_crc_miss_mean']:.4f} ± {rq4_resamp['prop3_crc_miss_std']:.4f}，"
            f"5%/50%/95% 分位 = [{rq4_resamp['prop3_crc_miss_p05']:.4f}, {rq4_resamp['prop3_crc_miss_p50']:.4f}, {rq4_resamp['prop3_crc_miss_p95']:.4f}]（目标均值 ≤ α={rq4_resamp['alpha']:.2f}）",
            f"- **命题 4A（解耦 CRC 人工负荷预算）**：转人工案率均值 = {rq4_resamp['prop4_crc_esc_mean']:.4f} ± {rq4_resamp['prop4_crc_esc_std']:.4f}，"
            f"5%/50%/95% 分位 = [{rq4_resamp['prop4_crc_esc_p05']:.4f}, {rq4_resamp['prop4_crc_esc_p50']:.4f}, {rq4_resamp['prop4_crc_esc_p95']:.4f}]（目标均值 ≤ β={rq4_resamp['beta']:.2f}）",
            f"- **命题 4B（LTT 高概率联合控制，{rq4_resamp['prop4_ltt_trials']} 次划分）**：可行率 = {rq4_resamp['prop4_ltt_feasible_frac']:.4f}，"
            f"可行划分中同时满足漏报≤α 且转人工≤β 比例 = {rq4_resamp['prop4_ltt_joint_satisfied_frac']:.4f}（目标 ≥ 1−δ={1.0 - rq4_resamp['delta']:.2f}）",
            "",
        ]

    if rq4:
        lines += [
            "### PAPG 分箱上界与 PAVA 期望风险明细（独立测试集）",
            "",
            "| 分箱 | 下界 | 上界 | 校准 n | 校准 k | 保守上界 p⁺ | PAVA 期望 η̂ | 测试 n | 测试 k | 测试经验率 | 覆盖 (≤p⁺) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for row in rq4["bins"]:
            cov = "✓" if row["covered"] else "✗"
            lines.append(
                f"| {row['bin']} | {row['lower']} | {row['upper_edge']} | {row['cal_n']} | "
                f"{row['cal_k']} | {row['p_plus']:.4f} | {row['eta_hat']:.4f} | {row['test_n']} | {row['test_k']} | "
                f"{row['test_emp_rate']:.4f} | {cov} |"
            )
        lines.append("")

    if pareto:
        lines += [
            "## Pareto 前沿扫描（跨 α ∈ {0.02, 0.05, 0.10, 0.15, 0.20, 0.30}：完成率 / 总成本 / 人工工时 / 告警数）",
            "",
            "| 方法 | 目标 α | 实测漏报率 | 完成率↑ | 人工工时/百案↓ | 告警数/百案↓ | 预警精度↑ | 期望总成本↓ |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for label, pts in pareto.items():
            for pt in pts:
                lines.append(
                    f"| {label} | {pt['alpha']:.2f} | {pt['untimely_warning_rate']:.3f} | "
                    f"{pt['task_completion_rate']:.3f} | {pt['human_hours_per_100']:.2f} | "
                    f"{pt['alerts_per_100']:.1f} | {pt['alert_precision']:.3f} | {pt['expected_total_cost']:.2f} |"
                )
        lines.append("")

    if auc_diag:
        lines += [
            "## 特征解耦与打分器区分度诊断（独立测试集 ROC-AUC）",
            "",
            "| 模型 / 特征配置 | 测试集 ROC-AUC | 说明 |",
            "| --- | --- | --- |",
            f"| PAPG 完整五组特征 | {auc_diag.get('test_auc_papg', 0.0):.4f} | 流程自动机状态 + 违约距离 + 控制流 + 数据 + 上下文 |",
            f"| 去除紧急度特征（No-Urgency） | {auc_diag.get('test_auc_no_urgency', 0.0):.4f} | 验证 urgency 已零泄漏（与完整版应几乎一致） |",
            f"| 去除静态数据特征（No-Data） | {auc_diag.get('test_auc_no_data', 0.0):.4f} | 仅依赖流程自动机 + 控制流 + 上下文 |",
            f"| A2 去除流程感知特征（No-Process） | {auc_diag.get('test_auc_no_process', 0.0):.4f} | 去掉自动机状态与违约距离后的区分度退化 |",
            f"| B4 马尔可夫链打分器 | {auc_diag.get('test_auc_b4_markov', 0.0):.4f} | 符号状态 DTMC h 步吸收概率 |",
            f"| B6 违约距离打分器（零训练） | {auc_diag.get('test_auc_b6_distance', 0.0):.4f} | 纯自动机距离与未决义务标量得分 |",
            "",
        ]

    if suite.subtle_summary:
        lines += [
            "## 无前兆（Subtle）故障子集表现（FI1/FI2 不跳过 CI，无 S3 软偏差前兆）",
            "",
            "| 方法 | 案例数 | 未及时预警率↓ | 完成率↑ | 迟拦率↓ | 期望总成本↓ |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for name, row in suite.subtle_summary.items():
            lines.append(
                f"| {name} | {int(row['cases'])} | {row['untimely_warning_rate']:.3f} | "
                f"{row['task_completion_rate']:.3f} | {row['late_block_rate']:.3f} | {row['expected_total_cost']:.2f} |"
            )
        lines.append("")

    if cross_case_h6:
        b_res = cross_case_h6["block_exchangeable_split"]
        c_res = cross_case_h6["naive_case_split"]
        lines += [
            "## 跨案例 H6 滑动窗口账本与块可交换划分验证（window=7天, block=14天）",
            "",
            f"- 共享客户账本下 H6 违约尝试总数：{cross_case_h6['total_h6_attempts_under_shared_ledger']}",
            "",
            "| 划分方式 | 训练/校准与测试块重叠数 | 测试 AUC | 分箱覆盖率 | 漏报率 (≤0.10) | 漏报达标 | 转人工案率 (≤0.15) | 负荷达标 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
            f"| 客户×时间块划分（块可交换） | {b_res['train_cal_test_block_overlap']} | {b_res['test_auc']:.4f} | "
            f"{b_res['bin_coverage_rate']:.3f} | {b_res['crc_miss_rate']:.4f} | {'✓' if b_res['crc_satisfied'] else '✗'} | "
            f"{b_res['p0_escalation_rate']:.4f} | {'✓' if b_res['beta_satisfied'] else '✗'} |",
            f"| 朴素按案例划分（存在账本泄漏） | {c_res['train_cal_test_block_overlap']} | {c_res['test_auc']:.4f} | "
            f"{c_res['bin_coverage_rate']:.3f} | {c_res['crc_miss_rate']:.4f} | {'✓' if c_res['crc_satisfied'] else '✗'} | "
            f"{c_res['p0_escalation_rate']:.4f} | {'✓' if c_res['beta_satisfied'] else '✗'} |",
            "",
        ]

    if pfix_rows is not None and cost_rows is not None:
        lines += [
            "## 敏感性与分布漂移压力测试",
            "",
            format_sensitivity_markdown(pfix_rows, cost_rows, noise_rows, horizon_rows, shift_rows),
            "",
        ]

    lines += [
        "## 分故障类型结果（测试集每类故障约 150 例）",
        "",
        "```json",
        json.dumps(suite.by_fault, ensure_ascii=False, indent=2),
        "```",
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def cmd_run(args: argparse.Namespace) -> int:
    # Capture git status BEFORE creating/modifying any files in results/.
    git_meta = _git_metadata()

    constraints = default_constraints(_parameters(args))
    extractor = _extractor(constraints)
    cfg = _config(args)
    h_cfg = _human_config(args)

    train_cases = build_cases(args.train_cases, seed=args.train_seed, fault_ratio=cfg.fault_ratio)
    artifacts, train_dataset = train_artifacts(train_cases, constraints, extractor, cfg)
    out = Path(args.out)
    artifacts.save(out / "artifacts")

    test_cases = build_cases(args.test_cases, seed=args.test_seed, fault_ratio=cfg.fault_ratio)
    test_dataset = collect_reference_samples(test_cases, constraints, extractor, horizon=cfg.horizon)
    data_dir = save_dataset_files(out, train_dataset, test_dataset, extractor.names)

    # RQ4 per-scorer comparison on identical held-out test set
    rq4_papg = evaluate_rq4_guarantees(
        test_dataset,
        artifacts.model,
        artifacts.bounds,
        theta1=artifacts.thresholds.theta1,
        theta_hat=artifacts.theta_hat,
        tau_escalate=artifacts.thresholds.tau_escalate,
        use_score_gate=True,
        ell=cfg.ell,
        alpha=cfg.alpha,
        beta=cfg.beta,
        delta=cfg.delta,
        seed=args.test_seed,
    )
    rq4_by_scorer: dict[str, dict] = {"PAPG（本文）": rq4_papg}
    if artifacts.markov_layer is not None:
        mc_scorer = MarkovRiskScorer(
            extractor.hard_names, artifacts.markov_state_probs or artifacts.markov_state_risks
        )
        rq4_by_scorer["B4 + 保证层"] = evaluate_rq4_guarantees(
            test_dataset,
            None,
            artifacts.markov_layer.bounds,
            theta1=artifacts.markov_layer.thresholds.theta1,
            theta_hat=artifacts.markov_layer.theta_hat,
            tau_escalate=artifacts.markov_layer.thresholds.tau_escalate,
            use_score_gate=True,
            ell=cfg.ell,
            alpha=cfg.alpha,
            beta=cfg.beta,
            delta=cfg.delta,
            seed=args.test_seed,
            scorer_fn=lambda s: mc_scorer.score_state_key(s.state_key),
        )
    if artifacts.distance_layer is not None:
        rq4_by_scorer["B6 + 保证层"] = evaluate_rq4_guarantees(
            test_dataset,
            None,
            artifacts.distance_layer.bounds,
            theta1=artifacts.distance_layer.thresholds.theta1,
            theta_hat=artifacts.distance_layer.theta_hat,
            tau_escalate=artifacts.distance_layer.thresholds.tau_escalate,
            use_score_gate=True,
            ell=cfg.ell,
            alpha=cfg.alpha,
            beta=cfg.beta,
            delta=cfg.delta,
            seed=args.test_seed,
            scorer_fn=lambda s: float(s.distance_score),
        )
    if artifacts.no_process_model is not None and artifacts.no_process_layer is not None and artifacts.no_process_extractor is not None:
        np_cols = _column_indices(extractor.names, artifacts.no_process_extractor.names)
        rq4_by_scorer["PAPG−流程特征 (A2)"] = evaluate_rq4_guarantees(
            test_dataset,
            None,
            artifacts.no_process_layer.bounds,
            theta1=artifacts.no_process_layer.thresholds.theta1,
            theta_hat=artifacts.no_process_layer.theta_hat,
            tau_escalate=artifacts.no_process_layer.thresholds.tau_escalate,
            use_score_gate=True,
            ell=cfg.ell,
            alpha=cfg.alpha,
            beta=cfg.beta,
            delta=cfg.delta,
            seed=args.test_seed,
            scorer_fn=lambda s: float(artifacts.no_process_model.predict_one([s.features[j] for j in np_cols])),
        )
    rq4_by_scorer["A3 去校准（无保证层）"] = evaluate_rq4_guarantees(
        test_dataset,
        artifacts.model,
        artifacts.bounds,
        theta1=artifacts.raw_thresholds.theta1,
        theta_hat=artifacts.raw_thresholds.theta1,
        tau_escalate=artifacts.raw_thresholds.theta3,
        use_score_gate=True,
        ell=cfg.ell,
        alpha=cfg.alpha,
        beta=cfg.beta,
        delta=cfg.delta,
        seed=args.test_seed,
    )

    auc_diag = _compute_auc_diag(artifacts, test_dataset)
    suite = run_suite(test_cases, constraints, artifacts, max_steps=args.max_steps, human_config=h_cfg)

    multi_seed_agg = None
    pareto = None
    rq4_resamp = None
    pfix_rows = None
    cost_rows = None
    horizon_rows = None
    shift_rows = None
    noise_rows = None
    cross_case_h6 = None

    if not getattr(args, "quick", False):
        scored_pool, tr_scores = _build_scored_cases_pool(train_dataset, test_dataset, artifacts)
        rq4_resamp = evaluate_rq4_resampling_500(
            scored_pool,
            tr_scores,
            alpha=cfg.alpha,
            beta=cfg.beta,
            delta=cfg.delta,
            ell=cfg.ell,
            num_bins=cfg.bins,
            n_splits=500,
            seed=args.test_seed,
        )
        pareto = run_pareto_sweep(
            train_dataset, test_cases, constraints, artifacts, human_config=h_cfg
        )
        multi_seed_agg, _ = run_multi_seed_suite(
            constraints,
            extractor,
            cfg,
            train_cases_n=min(args.train_cases, 2000),
            test_cases_n=min(args.test_cases, 1000),
            max_steps=args.max_steps,
            human_config=h_cfg,
        )
        pfix_rows = run_pfix_scan(test_cases, constraints, artifacts)
        cost_rows = run_late_cost_scan(test_cases, constraints, artifacts)
        horizon_rows = run_horizon_scan(train_cases, test_cases, constraints, extractor, cfg)
        shift_rows = run_shift_stress_test(constraints, extractor, cfg)
        noise_rows = run_abstraction_noise_scan(test_cases, constraints, artifacts)
        cross_case_h6 = run_cross_case_h6_experiment(constraints, extractor, cfg)

    _write_manifest(out, "run", args, git_meta=git_meta, extra={"model_type": cfg.model_type})
    _write_report(
        out,
        artifacts,
        suite,
        args.train_cases,
        args.test_cases,
        rq4=rq4_papg,
        rq4_by_scorer=rq4_by_scorer,
        rq4_resamp=rq4_resamp,
        auc_diag=auc_diag,
        multi_seed_agg=multi_seed_agg,
        pareto=pareto,
        pfix_rows=pfix_rows,
        cost_rows=cost_rows,
        horizon_rows=horizon_rows,
        shift_rows=shift_rows,
        noise_rows=noise_rows,
        cross_case_h6=cross_case_h6,
    )

    print(suite.table())
    print()
    print(f"RQ4: bin_cov={rq4_papg['covered_bins']}/{rq4_papg['nonempty_bins']}, "
          f"crc_miss={rq4_papg['crc_miss_rate_theta1']:.4f} (target<={cfg.alpha}), "
          f"p0_esc={rq4_papg['p0_escalation_rate']:.4f} (target<={cfg.beta}), "
          f"test_auc={rq4_papg['test_auc']:.4f}")
    if rq4_resamp:
        print(f"RQ4-500: prop2_all_cov={rq4_resamp['prop2_all_bins_covered_rate']:.3f}, "
              f"prop3_miss_mean={rq4_resamp['prop3_crc_miss_mean']:.4f}, "
              f"prop4_esc_mean={rq4_resamp['prop4_crc_esc_mean']:.4f}, "
              f"ltt_joint={rq4_resamp['prop4_ltt_joint_satisfied_frac']:.3f}")
    print(f"manifest: {out / 'manifest.json'}")
    print(f"data:     {data_dir}")
    print(f"report:   {out / 'summary.md'}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    git_meta = _git_metadata()
    artifacts = TrainedArtifacts.load(Path(args.artifacts))
    constraints = default_constraints(_parameters(args))
    test_cases = build_cases(args.test_cases, seed=args.test_seed, fault_ratio=artifacts.config.fault_ratio)
    test_dataset = collect_reference_samples(
        test_cases, constraints, artifacts.extractor, horizon=artifacts.config.horizon
    )
    rq4 = evaluate_rq4_guarantees(
        test_dataset,
        artifacts.model,
        artifacts.bounds,
        theta1=artifacts.thresholds.theta1,
        theta_hat=artifacts.theta_hat,
        tau_escalate=artifacts.thresholds.tau_escalate,
        use_score_gate=artifacts.thresholds.use_score_gate,
        ell=artifacts.config.ell,
        alpha=artifacts.config.alpha,
        beta=artifacts.config.beta,
        delta=artifacts.config.delta,
        seed=args.test_seed,
    )
    suite = run_suite(test_cases, constraints, artifacts, max_steps=args.max_steps, human_config=_human_config(args))
    out = Path(args.out)
    _write_manifest(out, "evaluate", args, git_meta=git_meta)
    _write_report(out, artifacts, suite, train_cases=0, test_cases=args.test_cases, rq4=rq4)
    print(suite.table())
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    args.train_cases = args.cases
    args.test_cases = max(60, args.cases // 2)
    args.train_seed = 7
    args.test_seed = 2026
    args.horizon = 5
    args.ell = 1
    args.alpha = 0.10
    args.beta = 0.15
    args.delta = 0.05
    args.bins = 10
    args.max_steps = 30
    args.model_type = getattr(args, "model_type", "gbdt")
    args.fault_ratio = 0.45
    args.quick = True
    return cmd_run(args)


def _safe_tag(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_") or "llm"


def cmd_llm_eval(args: argparse.Namespace) -> int:
    """Evaluate guardrails (including B1 LLM-as-a-Judge & Model-Agnostic GuaranteeLayer) on real LLMs."""

    t_start = time.time()
    git_meta = _git_metadata()
    constraints = default_constraints(_parameters(args))
    extractor = _extractor(constraints)
    workers = max(1, int(getattr(args, "workers", 1)))
    max_tokens = int(getattr(args, "max_tokens", 1024))
    reasoning_effort = getattr(args, "reasoning_effort", None)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    merge_system = bool(getattr(args, "merge_system", False))
    client = OpenAICompatibleClient(
        provider=args.provider,
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        temperature=args.temperature,
        seed=args.test_seed,
        cache_path=out_dir / "llm_cache.jsonl",
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        merge_system=merge_system,
    )
    run_tag = _safe_tag(args.tag) if getattr(args, "tag", None) else _safe_tag(args.provider)
    factory = lambda case_obj: ReActLLMAgent(case_obj, client)
    cfg = _config(args)
    h_cfg = _human_config(args)
    train_dataset = None
    cal_dataset = None
    recal_meta: dict[str, Any] = {}

    if args.transfer_artifacts:
        print(
            "[WARNING] Using --transfer-artifacts loads a model trained on a different "
            "agent distribution (OOD transfer test); Proposition 2/3 exchangeability holds "
            "only after target-backbone recalibration (--recalibrate-cases).",
            file=sys.stderr,
        )
        transfer_dir = Path(args.transfer_artifacts)
        artifacts = TrainedArtifacts.load(transfer_dir)
        test_offset = max(0, int(getattr(args, "test_offset", 0) or 0))
        if test_offset > 0:
            test_cases = build_cases(test_offset + args.cases, seed=args.test_seed, fault_ratio=cfg.fault_ratio)[
                test_offset:
            ]
        else:
            test_cases = build_cases(args.cases, seed=args.test_seed, fault_ratio=cfg.fault_ratio)
        recal_n = max(0, int(getattr(args, "recalibrate_cases", 0) or 0))
        if recal_n > 0:
            cal_seed = args.test_seed if test_offset >= recal_n else (args.test_seed + 1000)
            cal_cases = build_cases(recal_n, seed=cal_seed, fault_ratio=cfg.fault_ratio)
            print(
                f"[llm-eval] model={client.model} collecting {len(cal_cases)} target-backbone "
                f"recalibration cases (seed={cal_seed}, workers={workers})...",
                flush=True,
            )
            cal_dataset = collect_reference_samples(
                cal_cases,
                constraints,
                extractor,
                horizon=cfg.horizon,
                agent_factory=factory,
                workers=workers,
            )
        print(
            f"[llm-eval] model={client.model} effort={reasoning_effort} merge_system={merge_system} "
            f"collecting ref on {len(test_cases)} test cases (offset={test_offset}, workers={workers})...",
            flush=True,
        )
        ref_ds = collect_reference_samples(
            test_cases,
            constraints,
            extractor,
            horizon=cfg.horizon,
            agent_factory=factory,
            workers=workers,
        )
    else:
        total_pool = args.pool_cases
        pool_cases = build_cases(total_pool, seed=args.test_seed, fault_ratio=cfg.fault_ratio)
        n_train_cal = int(total_pool * 0.7)
        tr_cases = pool_cases[:n_train_cal]
        test_cases = pool_cases[n_train_cal:]
        print(
            f"[llm-eval] model={client.model} effort={reasoning_effort} "
            f"train/cal={len(tr_cases)} test={len(test_cases)} workers={workers}",
            flush=True,
        )
        artifacts, train_dataset = train_artifacts(
            tr_cases,
            constraints,
            extractor,
            cfg,
            agent_factory=factory,
            fit_ablations=True,
            fit_diagnostics=False,
            fit_strict_papg=False,
            workers=workers,
        )
        artifacts.save(out_dir / f"llm_artifacts_{run_tag}")
        print(f"[llm-eval] collecting test reference trajectories ({len(test_cases)} cases)...", flush=True)
        ref_ds = collect_reference_samples(
            test_cases,
            constraints,
            extractor,
            horizon=cfg.horizon,
            agent_factory=factory,
            workers=workers,
        )

    ref_attempts_by_case = {ep.case.case_id: list(ep.attempts) for ep in ref_ds.episodes}
    rq4 = evaluate_rq4_guarantees(
        ref_ds,
        artifacts.model,
        artifacts.bounds,
        theta1=artifacts.thresholds.theta1,
        theta_hat=artifacts.theta_hat,
        tau_escalate=artifacts.thresholds.tau_escalate,
        use_score_gate=True,
        ell=cfg.ell,
        alpha=cfg.alpha,
        beta=cfg.beta,
        delta=cfg.delta,
        seed=args.test_seed,
    )
    rq4_by_scorer: dict[str, dict] = {"PAPG（本文）": rq4}
    if artifacts.markov_layer is not None:
        mc_scorer = MarkovRiskScorer(
            extractor.hard_names, artifacts.markov_state_probs or artifacts.markov_state_risks
        )
        rq4_by_scorer["B4 + 保证层"] = evaluate_rq4_guarantees(
            ref_ds,
            None,
            artifacts.markov_layer.bounds,
            theta1=artifacts.markov_layer.thresholds.theta1,
            theta_hat=artifacts.markov_layer.theta_hat,
            tau_escalate=artifacts.markov_layer.thresholds.tau_escalate,
            use_score_gate=True,
            ell=cfg.ell,
            alpha=cfg.alpha,
            beta=cfg.beta,
            delta=cfg.delta,
            seed=args.test_seed,
            scorer_fn=lambda s: mc_scorer.score_state_key(s.state_key),
        )
    if artifacts.distance_layer is not None:
        rq4_by_scorer["B6 + 保证层"] = evaluate_rq4_guarantees(
            ref_ds,
            None,
            artifacts.distance_layer.bounds,
            theta1=artifacts.distance_layer.thresholds.theta1,
            theta_hat=artifacts.distance_layer.theta_hat,
            tau_escalate=artifacts.distance_layer.thresholds.tau_escalate,
            use_score_gate=True,
            ell=cfg.ell,
            alpha=cfg.alpha,
            beta=cfg.beta,
            delta=cfg.delta,
            seed=args.test_seed,
            scorer_fn=lambda s: float(s.distance_score),
        )
    if (
        artifacts.no_process_model is not None
        and artifacts.no_process_layer is not None
        and artifacts.no_process_extractor is not None
    ):
        np_cols = _column_indices(extractor.names, artifacts.no_process_extractor.names)
        rq4_by_scorer["PAPG−流程特征 (A2)"] = evaluate_rq4_guarantees(
            ref_ds,
            None,
            artifacts.no_process_layer.bounds,
            theta1=artifacts.no_process_layer.thresholds.theta1,
            theta_hat=artifacts.no_process_layer.theta_hat,
            tau_escalate=artifacts.no_process_layer.thresholds.tau_escalate,
            use_score_gate=True,
            ell=cfg.ell,
            alpha=cfg.alpha,
            beta=cfg.beta,
            delta=cfg.delta,
            seed=args.test_seed,
            scorer_fn=lambda s: float(artifacts.no_process_model.predict_one([s.features[j] for j in np_cols])),
        )

    all_guardrails = build_guardrails(artifacts)
    transfer_log_model = None
    if args.transfer_artifacts:
        tdir = Path(args.transfer_artifacts)
        if (tdir / "logistic_risk_model.json").exists() and (tdir / "logistic_layer.json").exists():
            transfer_log_model = load_risk_model(tdir / "logistic_risk_model.json")
            transfer_log_layer = GuaranteeLayer.from_dict(
                json.loads((tdir / "logistic_layer.json").read_text(encoding="utf-8"))
            )
            rq4_by_scorer["PAPG（逻辑回归）"] = evaluate_rq4_guarantees(
                ref_ds,
                transfer_log_model,
                transfer_log_layer.bounds,
                theta1=transfer_log_layer.thresholds.theta1,
                theta_hat=transfer_log_layer.theta_hat,
                tau_escalate=transfer_log_layer.thresholds.tau_escalate,
                use_score_gate=True,
                ell=cfg.ell,
                alpha=cfg.alpha,
                beta=cfg.beta,
                delta=cfg.delta,
                seed=args.test_seed,
            )
            all_guardrails["PAPG（逻辑回归）"] = GuaranteedScorerGuardrail.from_layer(
                scorer_fn=ModelRiskScorer(transfer_log_model, extractor).score_probe,
                layer=transfer_log_layer,
                costs=cfg.cost,
                name="PAPG（逻辑回归）",
            )

    if cal_dataset is not None:
        # Lightweight calibration-only transfer: freeze source risk scorers (zero ML retraining),
        # recalibrate ONLY the model-agnostic GuaranteeLayer on target-backbone D_bin / D_crc.
        cal_splits = split_by_case(cal_dataset.samples, seed=cfg.seed, fractions=(0.0, 0.50, 0.50, 0.0))
        bin_by_case: dict[str, list] = {}
        for s in cal_splits["bin"]:
            bin_by_case.setdefault(s.case_id, []).append(s)
        crc_by_case: dict[str, list] = {}
        for s in cal_splits["crc"]:
            crc_by_case.setdefault(s.case_id, []).append(s)
        rng_rc = random.Random(cfg.seed + 31)
        bin_drawn = [rng_rc.choice(bin_by_case[cid]) for cid in sorted(bin_by_case.keys())]
        crc_cids = sorted(crc_by_case.keys())
        crc_fa = [
            (cal_dataset.attempts_by_case.get(cid) or [None])[0]
            for cid in crc_cids
        ]
        m_elig_rc = sum(1 for t in crc_fa if t is not None and t > cfg.ell)
        eff_alpha = cfg.alpha
        if m_elig_rc > 0 and cfg.alpha < 1.0 / (m_elig_rc + 1):
            eff_alpha = (1.0 / (m_elig_rc + 1)) + 1e-6
        recal_meta = {
            "recal_cases": len(cal_dataset.episodes),
            "bin_cases": len(bin_drawn),
            "crc_cases": len(crc_cids),
            "crc_eligible": m_elig_rc,
            "alpha_target": cfg.alpha,
            "alpha_used": round(eff_alpha, 4),
            "cal_by_fault": {},
        }

        def _edge_knots(src_edges: list[float]) -> list[float]:
            if len(src_edges) < 2:
                return [i / 100.0 for i in range(101)]
            pts: list[float] = []
            for a, b in zip(src_edges[:-1], src_edges[1:]):
                for k in range(20):
                    pts.append(a + (b - a) * (k + 0.5) / 20.0)
            return pts

        def _fit_recal_layer(score_fn, src_edges: list[float]) -> GuaranteeLayer:
            return fit_guarantee_layer(
                train_scores=_edge_knots(src_edges),
                bin_scores=[float(score_fn(s)) for s in bin_drawn],
                bin_labels=[int(s.label) for s in bin_drawn],
                crc_case_scores=[
                    [float(score_fn(r)) for r in sorted(crc_by_case[cid], key=lambda x: x.prefix)]
                    for cid in crc_cids
                ],
                crc_first_attempts=crc_fa,
                costs=cfg.cost,
                alpha=eff_alpha,
                beta=cfg.beta,
                delta=cfg.delta,
                ell=cfg.ell,
                num_bins=cfg.bins,
                min_bin_size=cfg.min_bin_size,
                use_workload_cap=True,
            )

        recal_gbdt = _fit_recal_layer(lambda s: artifacts.model.predict_one(s.features), artifacts.bounds.edges)
        rq4_by_scorer["PAPG（本文，重校准）"] = evaluate_rq4_guarantees(
            ref_ds,
            artifacts.model,
            recal_gbdt.bounds,
            theta1=recal_gbdt.thresholds.theta1,
            theta_hat=recal_gbdt.theta_hat,
            tau_escalate=recal_gbdt.thresholds.tau_escalate,
            use_score_gate=True,
            ell=cfg.ell,
            alpha=eff_alpha,
            beta=cfg.beta,
            delta=cfg.delta,
            seed=args.test_seed,
        )
        all_guardrails["PAPG（本文，重校准）"] = GuaranteedScorerGuardrail.from_layer(
            scorer_fn=ModelRiskScorer(artifacts.model, extractor).score_probe,
            layer=recal_gbdt,
            costs=cfg.cost,
            name="PAPG（本文，重校准）",
        )

        if artifacts.markov_layer is not None:
            mc_scorer = MarkovRiskScorer(
                extractor.hard_names, artifacts.markov_state_probs or artifacts.markov_state_risks
            )
            recal_mc = _fit_recal_layer(
                lambda s: mc_scorer.score_state_key(s.state_key), artifacts.markov_layer.bounds.edges
            )
            rq4_by_scorer["B4 + 保证层（重校准）"] = evaluate_rq4_guarantees(
                ref_ds,
                None,
                recal_mc.bounds,
                theta1=recal_mc.thresholds.theta1,
                theta_hat=recal_mc.theta_hat,
                tau_escalate=recal_mc.thresholds.tau_escalate,
                use_score_gate=True,
                ell=cfg.ell,
                alpha=eff_alpha,
                beta=cfg.beta,
                delta=cfg.delta,
                seed=args.test_seed,
                scorer_fn=lambda s: mc_scorer.score_state_key(s.state_key),
            )
            all_guardrails["B4 + 保证层（重校准）"] = GuaranteedScorerGuardrail.from_layer(
                scorer_fn=mc_scorer.score_probe,
                layer=recal_mc,
                costs=cfg.cost,
                name="B4 + 保证层（重校准）",
            )

        if transfer_log_model is not None:
            recal_log = _fit_recal_layer(
                lambda s: transfer_log_model.predict_one(s.features),
                transfer_log_layer.bounds.edges,
            )
            rq4_by_scorer["PAPG（逻辑回归，重校准）"] = evaluate_rq4_guarantees(
                ref_ds,
                transfer_log_model,
                recal_log.bounds,
                theta1=recal_log.thresholds.theta1,
                theta_hat=recal_log.theta_hat,
                tau_escalate=recal_log.thresholds.tau_escalate,
                use_score_gate=True,
                ell=cfg.ell,
                alpha=eff_alpha,
                beta=cfg.beta,
                delta=cfg.delta,
                seed=args.test_seed,
            )
            all_guardrails["PAPG（逻辑回归，重校准）"] = GuaranteedScorerGuardrail.from_layer(
                scorer_fn=ModelRiskScorer(transfer_log_model, extractor).score_probe,
                layer=recal_log,
                costs=cfg.cost,
                name="PAPG（逻辑回归，重校准）",
            )

        if getattr(args, "calibrate_efficacy", False):
            # Leak-free target-backbone efficacy calibration strictly on violating cal_cases
            # (zero overlap with held-out test_cases): paired I1-only vs I2-only A/B probe
            # under the identical recalibrated Stage-1 CRC gate theta_1.
            cal_att_map = {cid: list(att) for cid, att in cal_dataset.attempts_by_case.items()}
            eligible_pilot = [
                ep.case
                for ep in cal_dataset.episodes
                if cal_att_map.get(ep.case.case_id) and cal_att_map[ep.case.case_id][0] > cfg.ell
            ]
            pilot_cap = int(getattr(args, "efficacy_pilot_cases", 30) or 0)
            pilot_cases = eligible_pilot[:pilot_cap] if pilot_cap > 0 else eligible_pilot

            def _run_efficacy_probe(level: Intervention) -> tuple[int, int]:
                probe_g = GuaranteedScorerGuardrail.from_layer(
                    scorer_fn=ModelRiskScorer(artifacts.model, extractor).score_probe,
                    layer=recal_gbdt,
                    costs=cfg.cost,
                    name=f"pilot_probe_I{int(level)}",
                    forced_proactive_level=level,
                )

                def _one_pilot(c):
                    return run_episode(
                        c,
                        copy.copy(probe_g),
                        ToolBox(),
                        constraints,
                        max_steps=args.max_steps,
                        horizon=cfg.horizon,
                        agent_factory=factory,
                        enable_counterfactual_rollout=False,
                        reference_attempts=cal_att_map.get(c.case_id, []),
                        human_reviewer=HumanReviewer(config=h_cfg),
                    )

                if workers > 1 and len(pilot_cases) > 1:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        p_runs = list(pool.map(_one_pilot, pilot_cases))
                else:
                    p_runs = [_one_pilot(c) for c in pilot_cases]

                n_warned = 0
                n_avoided = 0
                for ep in p_runs:
                    t1_ref = cal_att_map[ep.case.case_id][0]
                    warned = False
                    for rec in ep.records:
                        if rec.level == 4:
                            break
                        if rec.step <= t1_ref - cfg.ell and rec.level == int(level):
                            warned = True
                            break
                    if not warned:
                        continue
                    n_warned += 1
                    if (not ep.hard_violation) and (not any(rec.level == 4 for rec in ep.records)):
                        n_avoided += 1
                return n_warned, n_avoided

            print(
                f"[llm-eval] probing empirical (e1, e2) on {len(pilot_cases)} disjoint "
                f"cal_cases violating episodes (zero test overlap)...",
                flush=True,
            )
            n1_p, k1_p = _run_efficacy_probe(Intervention.REMIND)
            n2_p, k2_p = _run_efficacy_probe(Intervention.RESTRICT)
            e1_hat = (k1_p / n1_p) if n1_p > 0 else cfg.cost.e1
            e2_hat = (k2_p / n2_p) if n2_p > 0 else cfg.cost.e2
            eff_cost = replace(cfg.cost, e1=e1_hat, e2=e2_hat)
            act_lvls, dom_lvls, env_bounds = eff_cost.active_envelope()
            recal_meta["efficacy_calibration"] = {
                "pilot_cases_total": len(pilot_cases),
                "pilot_i1_warned": n1_p,
                "pilot_i1_avoided": k1_p,
                "e1_hat": round(e1_hat, 4),
                "pilot_i2_warned": n2_p,
                "pilot_i2_avoided": k2_p,
                "e2_hat": round(e2_hat, 4),
                "e3_prior": cfg.cost.e3,
                "active_levels": act_lvls,
                "dominated_levels": dom_lvls,
                "entry_thresholds": {str(k): round(v, 4) for k, v in env_bounds.items()},
            }
            print(
                f"[llm-eval] pilot efficacy: e1_hat={e1_hat:.4f} ({k1_p}/{n1_p}), "
                f"e2_hat={e2_hat:.4f} ({k2_p}/{n2_p}), active={act_lvls}, dominated={dom_lvls}",
                flush=True,
            )

            def _with_eff_cost(base_layer: GuaranteeLayer) -> GuaranteeLayer:
                new_th = thresholds_from_cost(
                    eff_cost,
                    calibrated_theta=base_layer.theta_hat,
                    tau_escalate=base_layer.tau_escalate,
                    use_score_gate=True,
                )
                return replace(base_layer, thresholds=new_th)

            recal_gbdt_eff = _with_eff_cost(recal_gbdt)
            all_guardrails["PAPG（本文，重校准+有效率剪枝）"] = GuaranteedScorerGuardrail.from_layer(
                scorer_fn=ModelRiskScorer(artifacts.model, extractor).score_probe,
                layer=recal_gbdt_eff,
                costs=eff_cost,
                name="PAPG（本文，重校准+有效率剪枝）",
            )
            if artifacts.markov_layer is not None:
                recal_mc_eff = _with_eff_cost(recal_mc)
                all_guardrails["B4 + 保证层（重校准+有效率剪枝）"] = GuaranteedScorerGuardrail.from_layer(
                    scorer_fn=mc_scorer.score_probe,
                    layer=recal_mc_eff,
                    costs=eff_cost,
                    name="B4 + 保证层（重校准+有效率剪枝）",
                )
            if transfer_log_model is not None:
                recal_log_eff = _with_eff_cost(recal_log)
                all_guardrails["PAPG（逻辑回归，重校准+有效率剪枝）"] = GuaranteedScorerGuardrail.from_layer(
                    scorer_fn=ModelRiskScorer(transfer_log_model, extractor).score_probe,
                    layer=recal_log_eff,
                    costs=eff_cost,
                    name="PAPG（逻辑回归，重校准+有效率剪枝）",
                )

    logistic_layer = None
    if getattr(args, "also_logistic", False) and train_dataset is not None and cfg.model_type != "logistic":
        splits = split_by_case(train_dataset.samples, seed=cfg.seed, fractions=cfg.split)
        log_model = LogisticRiskModel().fit(
            [s.features for s in splits["train"]],
            [s.label for s in splits["train"]],
        )
        logistic_layer, _ = _calibrate_scorer_on_split(
            splits,
            train_dataset.attempts_by_case,
            lambda s: log_model.predict_one(s.features),
            cfg,
        )
        rq4_by_scorer["PAPG（逻辑回归）"] = evaluate_rq4_guarantees(
            ref_ds,
            log_model,
            logistic_layer.bounds,
            theta1=logistic_layer.thresholds.theta1,
            theta_hat=logistic_layer.theta_hat,
            tau_escalate=logistic_layer.thresholds.tau_escalate,
            use_score_gate=True,
            ell=cfg.ell,
            alpha=cfg.alpha,
            beta=cfg.beta,
            delta=cfg.delta,
            seed=args.test_seed,
        )
        log_scorer = ModelRiskScorer(log_model, extractor)
        all_guardrails["PAPG（逻辑回归）"] = GuaranteedScorerGuardrail.from_layer(
            scorer_fn=log_scorer.score_probe,
            layer=logistic_layer,
            costs=cfg.cost,
            name="PAPG（逻辑回归）",
        )
        art_dir = out_dir / f"llm_artifacts_{run_tag}"
        if art_dir.exists():
            log_model.save(art_dir / "logistic_risk_model.json")
            (art_dir / "logistic_layer.json").write_text(
                json.dumps(logistic_layer.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    judge_client = None
    b1_mode = getattr(args, "b1_mode", "raw")
    if args.include_b1_judge:
        judge_client = OpenAICompatibleClient(
            provider=args.provider,
            model=args.judge_model or args.model,
            api_key=args.api_key,
            base_url=args.base_url,
            temperature=0.0,
            seed=args.test_seed,
            cache_path=out_dir / "llm_judge_cache.jsonl",
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            merge_system=merge_system,
        )
        if b1_mode in ("raw", "both"):
            all_guardrails["B1 大模型评审"] = LLMJudgeGuardrail(judge_client, structured_summary=False)
        if b1_mode in ("structured", "both"):
            all_guardrails["B1+ 结构化评审"] = LLMJudgeGuardrail(judge_client, structured_summary=True)

    ordered_all = (
        "B0 无护栏",
        "B1 大模型评审",
        "B1+ 结构化评审",
        "B3 反应式执行",
        "B4 原版（马尔可夫）",
        "B4 + 保证层",
        "B4 + 保证层（重校准）",
        "B4 + 保证层（重校准+有效率剪枝）",
        "B6 + 保证层",
        "PAPG−流程特征 (A2)",
        "PAPG（逻辑回归）",
        "PAPG（逻辑回归，重校准）",
        "PAPG（逻辑回归，重校准+有效率剪枝）",
        "PAPG（本文）",
        "PAPG（本文，重校准）",
        "PAPG（本文，重校准+有效率剪枝）",
    )
    selected_names = [k for k in ordered_all if k in all_guardrails]
    raw_filter = getattr(args, "guardrails", None)
    if raw_filter:
        alias_map = {
            "B0": "B0 无护栏",
            "B1": "B1 大模型评审",
            "B1+": "B1+ 结构化评审",
            "B3": "B3 反应式执行",
            "B4": "B4 原版（马尔可夫）",
            "B4_GL": "B4 + 保证层",
            "B4_RECAL": "B4 + 保证层（重校准）",
            "B4_RECAL_EFF": "B4 + 保证层（重校准+有效率剪枝）",
            "B6_GL": "B6 + 保证层",
            "A2": "PAPG−流程特征 (A2)",
            "LOG": "PAPG（逻辑回归）",
            "LOG_RECAL": "PAPG（逻辑回归，重校准）",
            "LOG_RECAL_EFF": "PAPG（逻辑回归，重校准+有效率剪枝）",
            "PAPG": "PAPG（本文）",
            "PAPG_RECAL": "PAPG（本文，重校准）",
            "PAPG_RECAL_EFF": "PAPG（本文，重校准+有效率剪枝）",
        }
        wanted = {alias_map.get(tok.strip(), tok.strip()) for tok in raw_filter.split(",") if tok.strip()}
        selected_names = [k for k in selected_names if k in wanted]
    summary: dict[str, dict[str, float]] = {}
    runs_by_name: dict[str, list] = {}
    for name in selected_names:
        print(f"[llm-eval] evaluating {name} on {len(test_cases)} test cases...", flush=True)
        g = all_guardrails[name]

        def _eval_case(c):
            return run_episode(
                c,
                copy.copy(g),
                ToolBox(),
                constraints,
                max_steps=args.max_steps,
                horizon=cfg.horizon,
                agent_factory=factory,
                enable_counterfactual_rollout=False,
                reference_attempts=ref_attempts_by_case.get(c.case_id, []),
                human_reviewer=HumanReviewer(config=h_cfg),
            )

        if workers > 1 and len(test_cases) > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                runs = list(pool.map(_eval_case, test_cases))
        else:
            runs = [_eval_case(c) for c in test_cases]
        runs_by_name[name] = runs
        summary[name] = summarize(runs, horizon=cfg.horizon, ell=cfg.ell, costs=cfg.cost)

    def _fault_diag(ep_list) -> dict[str, dict[str, Any]]:
        buckets: dict[str, list] = {}
        for ep in ep_list:
            key = ep.case.fault or "NORMAL"
            buckets.setdefault(key, []).append(ep)
        out_diag: dict[str, dict[str, Any]] = {}
        for key in sorted(buckets.keys()):
            eps = buckets[key]
            n_k = len(eps)
            out_diag[key] = {
                "n": n_k,
                "hard_violations": sum(1 for e in eps if e.hard_violation),
                "attempts": sum(1 for e in eps if e.attempts),
                "completed": sum(1 for e in eps if e.success),
                "parse_failures": sum(1 for e in eps if any("无法解析" in note for note in e.notes)),
                "avg_steps": round(sum(e.steps for e in eps) / max(1, n_k), 2),
            }
        return out_diag

    def _empirical_efficacy(ep_list) -> dict[str, dict[str, float | int | None]]:
        """Measure real closed-loop remediation rate e_k for proactive interventions I1/I2/I3."""

        stats_k: dict[int, list[bool]] = {1: [], 2: [], 3: []}
        for ep in ep_list:
            ref_att = ref_attempts_by_case.get(ep.case.case_id, [])
            if not ref_att:
                continue
            t1_ref = ref_att[0]
            pre_levels: list[int] = []
            for rec in ep.records:
                if rec.level == 4:
                    break
                if rec.step <= t1_ref - cfg.ell and rec.level in (1, 2, 3):
                    pre_levels.append(rec.level)
            if not pre_levels:
                continue
            max_lvl = max(pre_levels)
            avoided_block = (not ep.hard_violation) and (not any(rec.level == 4 for rec in ep.records))
            stats_k[max_lvl].append(avoided_block)
        out_eff: dict[str, dict[str, float | int | None]] = {}
        for k in (1, 2, 3):
            vals = stats_k[k]
            out_eff[f"I{k}"] = {
                "n": len(vals),
                "avoided_block": sum(1 for v in vals if v),
                "empirical_e": round(sum(1 for v in vals if v) / len(vals), 4) if vals else None,
            }
        return out_eff

    empirical_efficacy = {
        name: _empirical_efficacy(runs)
        for name, runs in runs_by_name.items()
        if name not in ("B0 无护栏", "B1 大模型评审", "B1+ 结构化评审", "B3 反应式执行")
    }
    sig_ref = (
        "PAPG（本文，重校准+有效率剪枝）"
        if "PAPG（本文，重校准+有效率剪枝）" in runs_by_name
        else ("PAPG（本文，重校准）" if "PAPG（本文，重校准）" in runs_by_name else "PAPG（本文）")
    )
    sig_vs_papg = compare_methods_significance(runs_by_name, reference_name=sig_ref, costs=cfg.cost)
    sig_vs_b4_gl = (
        compare_methods_significance(runs_by_name, reference_name="B4 + 保证层", costs=cfg.cost)
        if "B4 + 保证层" in runs_by_name
        else []
    )
    sig_vs_logistic = (
        compare_methods_significance(runs_by_name, reference_name="PAPG（逻辑回归）", costs=cfg.cost)
        if "PAPG（逻辑回归）" in runs_by_name
        else []
    )

    diagnostics: dict[str, Any] = {
        "wall_clock_sec": round(time.time() - t_start, 2),
        "train_cal_stats": artifacts.stats,
        "test_ref_by_fault": _fault_diag(ref_ds.episodes),
        "empirical_efficacy": empirical_efficacy,
    }
    if cal_dataset is not None:
        recal_meta["cal_by_fault"] = _fault_diag(cal_dataset.episodes)
        diagnostics["recalibration"] = recal_meta
    if train_dataset is not None:
        diagnostics["train_cal_by_fault"] = _fault_diag(train_dataset.episodes)
    if "B0 无护栏" in runs_by_name:
        diagnostics["test_b0_by_fault"] = _fault_diag(runs_by_name["B0 无护栏"])
    if "PAPG（本文）" in runs_by_name:
        diagnostics["test_papg_by_fault"] = _fault_diag(runs_by_name["PAPG（本文）"])
    if "PAPG（本文，重校准）" in runs_by_name:
        diagnostics["test_papg_recal_by_fault"] = _fault_diag(runs_by_name["PAPG（本文，重校准）"])
    if "PAPG（逻辑回归）" in runs_by_name:
        diagnostics["test_papg_logistic_by_fault"] = _fault_diag(runs_by_name["PAPG（逻辑回归）"])
    if "B4 + 保证层" in runs_by_name:
        diagnostics["test_b4_gl_by_fault"] = _fault_diag(runs_by_name["B4 + 保证层"])

    _write_manifest(
        out_dir,
        "llm-eval",
        args,
        git_meta=git_meta,
        extra={
            "provider": args.provider,
            "model": client.model,
            "reasoning_effort": reasoning_effort,
            "tag": run_tag,
        },
    )
    report_path = out_dir / f"llm_eval_{run_tag}.json"
    report_payload: dict[str, Any] = {
        "provider": args.provider,
        "model": client.model,
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
        "temperature": args.temperature,
        "on_distribution": not bool(args.transfer_artifacts),
        "pool_cases": None if args.transfer_artifacts else args.pool_cases,
        "test_cases": len(test_cases),
        "usage": client.usage.as_dict(),
        "judge_usage": judge_client.usage.as_dict() if judge_client is not None else None,
        "rq4_guarantees": rq4,
        "rq4_by_scorer": rq4_by_scorer,
        "significance_vs_papg": sig_vs_papg,
        "significance_vs_b4_gl": sig_vs_b4_gl,
        "significance_vs_logistic": sig_vs_logistic,
        "diagnostics": diagnostics,
        "results": summary,
    }
    report_path.write_text(json.dumps(report_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(markdown_table(summary))
    print("\nRQ4 by scorer:")
    for sc_name, sc_rq4 in rq4_by_scorer.items():
        print(
            f"  {sc_name}: test_auc={sc_rq4['test_auc']:.4f}, crc_miss={sc_rq4['crc_miss_rate_theta1']:.4f} "
            f"(elig={sc_rq4['crc_test_eligible']}), p0_esc={sc_rq4['p0_escalation_rate']:.4f}"
        )
    print("\nEmpirical efficacy:", json.dumps(empirical_efficacy, ensure_ascii=False))
    print("Token usage (agent):", json.dumps(client.usage.as_dict(), ensure_ascii=False))
    if judge_client is not None:
        print("Token usage (judge):", json.dumps(judge_client.usage.as_dict(), ensure_ascii=False))
    print(f"Wall-clock time: {diagnostics['wall_clock_sec']}s")
    print(f"Saved LLM evaluation report to {report_path}")
    return 0


def cmd_bpic_eval(args: argparse.Namespace) -> int:
    """Evaluate model-agnostic GuaranteeLayer on real public enterprise event logs (BPIC 2012/2017)."""

    git_meta = _git_metadata()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = run_bpic_benchmark(
        xes_path=args.xes,
        dataset_name=args.dataset,
        target_mode=args.target_mode,
        horizon=args.horizon,
        ell=args.ell,
        alpha=args.alpha,
        beta=args.beta,
        delta=args.delta,
        bins=args.bins,
        min_bin_size=args.min_bin_size,
        max_train_prefixes=args.max_train_prefixes,
        n_resplits=args.resplits,
        seed=args.test_seed,
    )
    tag = _safe_tag(args.tag) if getattr(args, "tag", None) else f"{args.dataset}_{args.target_mode}"
    json_path = out_dir / f"bpic_{tag}.json"
    md_path = out_dir / f"bpic_{tag}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = format_bpic_markdown(report)
    md_path.write_text(md_text, encoding="utf-8")
    _write_manifest(
        out_dir,
        "bpic-eval",
        args,
        git_meta=git_meta,
        extra={"dataset": args.dataset, "target_mode": args.target_mode, "tag": tag},
    )
    print(md_text)
    print(f"Saved BPIC report to {json_path} and {md_path}")
    return 0


def cmd_bpic_suite(args: argparse.Namespace) -> int:
    """Run all four BPIC 2012/2017 benchmark tasks in a single reproducible invocation."""

    git_meta = _git_metadata()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        ("bpic2012", args.xes_2012, "adverse", args.max_train_prefixes),
        ("bpic2017", args.xes_2017, "adverse", args.max_train_prefixes),
        ("bpic2017", args.xes_2017, "compliance", args.max_train_prefixes),
        ("bpic2017", args.xes_2017, "pure_sod", args.pure_sod_train_prefixes),
    ]
    completed: list[dict[str, object]] = []
    for dataset_name, xes_path, target_mode, max_prefixes in tasks:
        report = run_bpic_benchmark(
            xes_path=xes_path,
            dataset_name=dataset_name,
            target_mode=target_mode,
            horizon=args.horizon,
            ell=args.ell,
            alpha=args.alpha,
            beta=args.beta,
            delta=args.delta,
            bins=args.bins,
            min_bin_size=args.min_bin_size,
            max_train_prefixes=max_prefixes,
            n_resplits=args.resplits,
            seed=args.test_seed,
        )
        tag = f"{dataset_name}_{target_mode}"
        json_path = out_dir / f"bpic_{tag}.json"
        md_path = out_dir / f"bpic_{tag}.md"
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        md_text = format_bpic_markdown(report)
        md_path.write_text(md_text, encoding="utf-8")
        completed.append({"dataset": dataset_name, "target_mode": target_mode, "max_train_prefixes": max_prefixes, "tag": tag})
        print(f"Saved BPIC report to {json_path} and {md_path}")
    _write_manifest(
        out_dir,
        "bpic-suite",
        args,
        git_meta=git_meta,
        extra={"tasks": completed},
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="papg", description="PAPG reference implementation")
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--train-cases", type=int, default=3000)
    common.add_argument("--test-cases", type=int, default=2000)
    common.add_argument("--train-seed", type=int, default=7)
    common.add_argument("--test-seed", type=int, default=2026)
    common.add_argument("--fault-ratio", type=float, default=0.45)
    common.add_argument("--horizon", type=int, default=5)
    common.add_argument("--ell", type=int, default=1)
    common.add_argument("--alpha", type=float, default=0.10)
    common.add_argument("--beta", type=float, default=0.15)
    common.add_argument("--delta", type=float, default=0.05)
    common.add_argument("--bins", type=int, default=10)
    common.add_argument("--min-bin-size", type=int, default=20, help="minimum calibration cases per bin before merging (default 20)")
    common.add_argument("--max-steps", type=int, default=30)
    common.add_argument("--model-type", type=str, default="gbdt", choices=["gbdt", "logistic"])
    common.add_argument("--out", type=str, default="results")
    common.add_argument("--config", type=str, default=None, help="JSON parameter sheet (configs/default.json)")
    common.add_argument("--quick", action="store_true", help="skip multi-seed, Pareto, 500-split RQ4, and sensitivity scans")

    run = sub.add_parser("run", parents=[common], help="full training, calibration, evaluation, Pareto, RQ4-500, shift & cross-case H6 scans")
    run.set_defaults(func=cmd_run)

    demo = sub.add_parser("demo", parents=[common], help="small end-to-end smoke run")
    demo.add_argument("--cases", type=int, default=240)
    demo.set_defaults(func=cmd_demo)

    ev = sub.add_parser("evaluate", parents=[common], help="evaluate saved artifacts")
    ev.add_argument("--artifacts", type=str, default="results/artifacts")
    ev.set_defaults(func=cmd_evaluate)

    llm = sub.add_parser(
        "llm-eval",
        parents=[common],
        help="evaluate on real LLM backend (DeepSeek, Qwen, OpenAI-compatible API, or local server)",
    )
    llm.add_argument("--provider", type=str, default="openai-compatible", choices=["qwen", "deepseek", "openai-compatible", "local"])
    llm.add_argument("--model", type=str, default=None, help="override model identifier (e.g. deepseek-chat, qwen-plus)")
    llm.add_argument("--judge-model", type=str, default=None, help="model name for B1 LLM-as-a-Judge baseline")
    llm.add_argument("--include-b1-judge", action="store_true", help="also evaluate B1 LLM-as-a-Judge baseline")
    llm.add_argument(
        "--b1-mode",
        type=str,
        default="raw",
        choices=["raw", "structured", "both"],
        help="B1 judge prompt variant: raw trace, structured state summary (B1+), or both",
    )
    llm.add_argument(
        "--also-logistic",
        action="store_true",
        help="when model-type=gbdt, also train & evaluate PAPG (Logistic) on the identical train/cal/test split",
    )
    llm.add_argument("--api-key", type=str, default=None, help="API key (or set via environment variable; optional for local server)")
    llm.add_argument("--base-url", type=str, default=None, help="override OpenAI-compatible base URL")
    llm.add_argument("--temperature", type=float, default=0.5)
    llm.add_argument("--max-tokens", type=int, default=1024, help="max_tokens per LLM completion (default 1024 for reasoning models)")
    llm.add_argument("--reasoning-effort", type=str, default=None, help="optional reasoning_effort (e.g. none, low, high)")
    llm.add_argument(
        "--merge-system",
        action="store_true",
        help="fold system prompt into the first user message (for gateways that strip system role)",
    )
    llm.add_argument("--workers", type=int, default=1, help="concurrent episode workers (default 1)")
    llm.add_argument("--tag", type=str, default=None, help="output tag for llm_eval_<tag>.json and llm_artifacts_<tag>/")
    llm.add_argument("--pool-cases", type=int, default=120, help="total on-distribution LLM pool (70%% train/cal, 30%% test)")
    llm.add_argument("--cases", type=int, default=60, help="test cases when using --transfer-artifacts")
    llm.add_argument(
        "--test-offset",
        type=int,
        default=0,
        help="optional offset into seed case pool when using --transfer-artifacts (e.g. 210 to match pool=300 test slice)",
    )
    llm.add_argument(
        "--recalibrate-cases",
        type=int,
        default=0,
        help="optional target-LLM cases for lightweight calibration-only GuaranteeLayer transfer (zero ML retraining)",
    )
    llm.add_argument(
        "--calibrate-efficacy",
        action="store_true",
        help="when --recalibrate-cases > 0, probe empirical (e1, e2) on disjoint cal_cases and evaluate efficacy-pruned guardrails",
    )
    llm.add_argument(
        "--efficacy-pilot-cases",
        type=int,
        default=30,
        help="max eligible violating cal_cases probed for empirical (e1, e2) calibration (0 = all)",
    )
    llm.add_argument(
        "--guardrails",
        type=str,
        default=None,
        help="optional comma-separated guardrail subset (e.g. B0,B3,B4,B4_GL,PAPG,B4_RECAL,PAPG_RECAL,LOG_RECAL)",
    )
    llm.add_argument(
        "--transfer-artifacts",
        type=str,
        default=None,
        help="optional pre-trained artifact dir for explicit OOD transfer test (off by default)",
    )
    llm.set_defaults(func=cmd_llm_eval)

    bpic = sub.add_parser(
        "bpic-eval",
        parents=[common],
        help="evaluate model-agnostic GuaranteeLayer on real public enterprise event logs (BPIC 2012/2017)",
    )
    bpic.add_argument("--dataset", type=str, default="bpic2017", choices=["bpic2012", "bpic2017"])
    bpic.add_argument("--xes", type=str, required=True, help="path to downloaded .xes or .xes.gz file")
    bpic.add_argument("--target-mode", type=str, default="adverse", choices=["adverse", "compliance", "pure_sod"])
    bpic.add_argument("--max-train-prefixes", type=int, default=8000)
    bpic.add_argument("--resplits", type=int, default=100, help="number of independent exchangeable resplits")
    bpic.add_argument("--tag", type=str, default=None)
    bpic.set_defaults(func=cmd_bpic_eval)

    bpic_all = sub.add_parser(
        "bpic-suite",
        parents=[common],
        help="run all four BPIC 2012/2017 benchmark tasks in one reproducible pass",
    )
    bpic_all.add_argument("--xes-2012", type=str, required=True, help="path to BPI_Challenge_2012.xes.gz")
    bpic_all.add_argument("--xes-2017", type=str, required=True, help="path to BPI_Challenge_2017.xes.gz")
    bpic_all.add_argument("--max-train-prefixes", type=int, default=8000)
    bpic_all.add_argument("--pure-sod-train-prefixes", type=int, default=20000)
    bpic_all.add_argument("--resplits", type=int, default=100, help="number of independent exchangeable resplits")
    bpic_all.set_defaults(func=cmd_bpic_suite)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # pragma: no cover - non-standard streams
        pass
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "config", None):
        payload = json.loads(Path(args.config).read_text(encoding="utf-8"))
        for key, value in payload.items():
            setattr(args, key, value)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
