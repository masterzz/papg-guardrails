# Architecture and Paper-to-Code Mapping (`papg-guardrails` v1.0.0)

This document maps the formal definitions, propositions, and empirical benchmarks in the manuscript to the corresponding modules in `src/papg/`.

## 1. Runtime Mediation Pipeline

```text
Proposed Tool Call γ
  └─▶ Whitelisted Abstraction π (unknown tools fail-closed → I4)
        └─▶ Hard Product Automaton A_H (exceptions or Dead(A_H) → I4 + Allow(q))
              ├─▶ Soft Automata S1–S4 (pure Definition 4 cost, decoupled from rework)
              ├─▶ Flexible Automata F1–F3 (zero penalty)
              └─▶ Plug-in Scalar Prefix Scorer f(σ_≤t·e, z'_t) ∈ [0, 1]
                    ├─ MarkovRiskScorer        (B4 + GuaranteeLayer)
                    ├─ DistanceRiskScorer      (B6 + GuaranteeLayer)
                    ├─ GBDTNoProcessScorer     (A2: PAPG − Process Features)
                    ├─ LogisticRiskModel       (PAPG Logistic)
                    └─ GBDTRiskModel           (PAPG GBDT)
                          └─▶ Model-Agnostic GuaranteeLayer
                                ├─ Prop. 2: F_{D_train}-measurable binned Clopper–Pearson p+ & PAVA η̂
                                ├─ Prop. 3: Continuous-score trajectory CRC early-warning gate τ₁ (≤ α)
                                ├─ Prop. 4: Decoupled CRC / Learn-then-Test workload gate τ₃ (≤ β)
                                └─ §4.4: Two-step Pareto + lower-convex-hull efficacy pruning
```

## 2. Paper-to-Code Cross-Reference

| Manuscript Section | Key Classes & Functions | Source File(s) |
| :--- | :--- | :--- |
| §3.2 Definitions 1–2 (Agent trajectory & fail-closed abstraction $\pi$) | `ToolCall`, `TOOL_TO_ACTIVITY`, `READONLY_TOOLS`, `is_known_tool`, `abstract` | `src/papg/events.py` |
| §3.3 Definitions 3–4 (Three-tier $\Gamma$ & pure deviation cost) | `ConstraintSet`, `with_strict_conformance`, `MonitoringState.soft_cost` | `src/papg/constraints.py`, `src/papg/monitor.py`, `src/papg/simulation/env.py` |
| §3.4 & §4.1 Definition 5 & Proposition 1 (Fail-closed hard shield) | `ProductAutomaton.would_be_dead`, `ReactiveGuardrail`, `PAPGGuardrail` | `src/papg/automata.py`, `src/papg/guardrail.py` |
| §4.2 Prefix representation & plug-in scorers | `FeatureExtractor`, `GBDTRiskModel`, `LogisticRiskModel`, `MarkovRiskScorer`, `DistanceRiskScorer` | `src/papg/features.py`, `src/papg/risk.py` |
| §4.3 Propositions 2–4 (Model-agnostic `GuaranteeLayer` & online ACI) | `BinnedUpperBounds`, `conformal_warning_threshold`, `conformal_escalation_threshold`, `ltt_joint_thresholds`, `AdaptiveConformalTracker`, `GuaranteeLayer` | `src/papg/calibration.py` |
| §4.4 Two-step non-monotonic efficacy pruning & 5-level policy | `CostModel.active_envelope`, `CostModel.optimal_level`, `Policy.decide`, `GuaranteedScorerGuardrail` | `src/papg/policy.py`, `src/papg/guardrail.py` |
| §5.2 De-leaked LTC simulation & realistic human review | `ScriptedAgent` (AST-verified zero fault peeking outside `_initial_plan`), `HumanReviewer`, `make_cases`, `split_by_block` | `src/papg/simulation/agent.py`, `src/papg/simulation/env.py`, `src/papg/experiment/dataset.py` |
| §5.2 & §6.4–6.5 Live ReAct LLM & B1/B1+ LLM judges | `OpenAICompatibleClient`, `ReActLLMAgent`, `LLMJudgeGuardrail` | `src/papg/simulation/llm_agent.py`, `src/papg/guardrail.py`, `src/papg/cli.py` |
| §6.1–6.3 Simulation suite, Pareto, 500-split RQ3, shifts & cross-case H6 | `build_guardrails`, `run_multi_seed_suite`, `run_pareto_sweep`, `evaluate_rq4_resampling_500`, `run_shift_stress_test`, `run_cross_case_h6_experiment` | `src/papg/experiment/evaluate.py`, `src/papg/experiment/metrics.py`, `src/papg/experiment/sensitivity.py` |
| §6.6 Real banking logs (BPIC 2012/2017, `pure_sod`, B7 Conformal-PPM) | `run_bpic_evaluation`, `evaluate_conformal_ppm_baseline` | `src/papg/experiment/bpic.py` |

## 3. Design Invariants Verified by Automated Tests

The 69 automated tests in `tests/` enforce key methodological invariants:
1. **Zero Fault-Label Peeking (`tests/test_guarantees.py::test_zero_fault_peeking_outside_initial_plan`):** Parses the AST of `ScriptedAgent` to verify that `case.fault` is never referenced outside `_initial_plan`; all guardrails share the identical generic local replanner driven solely by structured guardrail feedback.
2. **Train–Inference Feature Bit Parity (`test_training_and_online_feature_vectors_identical`):** Verifies that offline prefix feature extraction and online single-step scoring emit bit-identical feature vectors.
3. **Fail-Closed Mediation (`test_fail_closed_on_exception_and_unknown_tool`):** Confirms unregistered tools and internal automaton exceptions deterministically return `I4 Block`.
4. **Statistical Calibration Invariants (`tests/test_calibration.py`, `tests/test_guarantees.py`):** Verifies $\mathcal{F}_{D_{\mathrm{train}}}$-measurable bin merging, Clopper–Pearson upper envelopes, split-CRC monotonicity, exact-float LTT joint validity, two-step Pareto + lower-convex-hull pruning, and zero-overlap customer $\times$ time-block splitting for cross-case `H6`.
