# papg-guardrails

Reference implementation and reproducibility package for:

> **Process-Aware Risk-Graded Guardrails for LLM Agents: From Internal-Control Constraints to Model-Agnostic Warning and Workload Guarantees**  
> Binrong Zhu, Yalin He

`papg-guardrails` (`v1.0.0`) is a zero-dependency Python (`>= 3.10`) implementation of the PAPG runtime governance architecture, covering the Lead-to-Cash (LTC) multi-role simulation suite, live ReAct LLM evaluation and cross-vendor/cross-channel transfer pipeline, and offline replay benchmarks on BPIC 2012 and BPIC 2017.

## Key Components

- **Three-Tier LTLf/Declare Deterministic Shield (Proposition 1):** Compiles hard internal-control rules (`H1`–`H6`) into fail-closed minimal DFAs (rejecting unregistered tools, exceptions, and unfulfilled closure obligations), separates weighted soft rules (`S1`–`S4`) from rework penalties, and tolerates zero-cost flexible rules (`F1`–`F3`).
- **Model-Agnostic Trajectory-Level `GuaranteeLayer` (Propositions 2–4):** Wraps any scalar prefix risk scorer (symbolic DTMC `B4 + GL`, zero-training automaton distance `B6 + GL`, process-ablated GBDT `A2`, logistic regression `PAPG Logistic`, or histogram GBDT `PAPG GBDT`) to provide:
  - *Proposition 2:* $\mathcal{F}_{D_{\mathrm{train}}}$-measurable binned Clopper–Pearson risk upper bounds $p^+$ with monotone upper envelope and PAVA calibrated expected risk $\hat\eta$.
  - *Proposition 3:* Continuous-score split Conformal Risk Control (CRC) early-warning threshold $\hat\tau_1$ bounding missed pre-breach warnings at $\le \alpha$ (preserved in closed-loop deployment for the first warning via pre-intervention sample-path coupling).
  - *Proposition 4:* Joint human escalation control ($\le \beta$) via decoupled CRC and Holm–Bonferroni Learn-then-Test (LTT), plus online Adaptive Conformal Inference (ACI) under temporal or behavioral shift.
- **Two-Step Non-Monotonic Efficacy-Aware Pruning:** Applies strict Pareto filtering followed by lower convex hull construction over empirical remediation efficacies $(e_k, c_k)$ to eliminate dominated intervention tiers without assuming monotonic efficacy.
- **De-Leaked Evaluation Suites:** AST-enforced zero fault peeking outside `_initial_plan`, symmetric benign/faulty covariates, realistic stochastic `HumanReviewer`, live OpenAI-compatible ReAct agent and B1/B1+ LLM-as-a-Judge harness, and BPIC 2012/2017 real-log evaluation including `pure_sod` and single-step Mondrian Conformal-PPM (`B7`).

## Quick Start (Zero Mandatory Dependencies)

Requires Python `>= 3.10`. No third-party packages are required to run tests or reproduce all simulation, BPIC, and LLM evaluation pipelines.

```bash
# 1. Run all 69 unit, AST-invariant, and statistical-guarantee tests
python -m unittest discover -s tests -t . -v

# 2. Fast end-to-end smoke run
python run.py demo --cases 240 --out results_demo

# 3. Full LTC simulation benchmark (3,000 train / 2,000 test, 5 independent pools,
#    500-split RQ3 resampling, cross-alpha Pareto, S0-S3 shift + ACI, cross-case H6)
python run.py run --config configs/default.json --out results

# 4. Real-world banking event logs (download BPIC 2012/2017 XES from 4TU.ResearchData)
python run.py bpic-suite \
  --xes-2012 data_public/BPI_Challenge_2012.xes.gz \
  --xes-2017 data_public/BPI_Challenge_2017.xes.gz \
  --out results_bpic
# (or run any individual task via `python run.py bpic-eval --dataset bpic2017 --xes ... --target-mode pure_sod --max-train-prefixes 20000 --out results_bpic`)

# 5. Live ReAct LLM & cross-vendor/channel transfer (see docs/LLM_EXPERIMENT_GUIDE.md)
python run.py llm-eval --provider openai-compatible --model <model-id> \
  --pool-cases 300 --fault-ratio 0.60 --include-b1-judge --b1-mode both --also-logistic --out results_llm_300
```

## Repository Structure and Archived Artifacts

| Path | Description |
| :--- | :--- |
| `src/papg/` | Core library: `events.py`, `constraints.py`, `automata.py`, `monitor.py`, `features.py`, `risk.py`, `calibration.py`, `policy.py`, `guardrail.py`, `cli.py`, `simulation/`, and `experiment/`. |
| `tests/` | 69 automated unit, AST zero-leakage, automaton, calibration, and simulation tests. |
| `configs/` | Simulation hyperparameter sheet (`default.json`) and OpenAI-compatible provider templates (`llm_providers.json`). |
| `docs/` | Architecture-to-paper mapping ([`docs/DESIGN.md`](docs/DESIGN.md)) and live LLM evaluation guide ([`docs/LLM_EXPERIMENT_GUIDE.md`](docs/LLM_EXPERIMENT_GUIDE.md)). |
| `results/` | Deterministic LTC simulation benchmark outputs regenerated cleanly from this release commit (`manifest.json`, `metrics.json`, `multi_seed_metrics.json`, `pareto.json`, `rq4_resampling.json`, `shift_stress.json`, `cross_case_h6.json`, `by_fault.json`, `sensitivity.json`, `summary.md`, `artifacts/`). |
| `results_bpic/` | BPIC 2012 (`adverse`) and BPIC 2017 (`adverse`, `compliance`, `pure_sod`) benchmark outputs regenerated cleanly from this release commit. |
| `results_llm_smoke/`, `results_llm_150/`, `results_llm_300/` | Archived structured JSON metrics, model artifacts, and run manifests from the progressive DeepSeek V4.1 Flash live closed-loop campaign (`pool = 60 -> 150 -> 300`). |
| `results_llm_transfer_gpt6/`, `results_llm_transfer_minimax/`, `results_llm_transfer_ds1017/` | Archived structured JSON metrics and manifests from the cross-vendor (`gpt-6-luna`, `MiniMax-M3.1-Flash`) and cross-channel/snapshot (`deepseek-v4.1-flash-1017`) zero-retraining transfer and paired efficacy-pruning experiments (`120` calibration / `30` pilot / `90` held-out test cases). |

> **Reproducibility Note:** The deterministic LTC simulation suite (`results/`) and all four BPIC 2012/2017 evaluations (`results_bpic/`) are freshly generated from this release commit (`git_dirty=false`, `code_dirty=false`) and can be reproduced locally without API credentials (BPIC XES files are publicly hosted at 4TU.ResearchData: [BPIC 2012](https://doi.org/10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f) and [BPIC 2017](https://doi.org/10.4121/uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b)). Live LLM JSON summaries (`results_llm_*`) are preserved as archived snapshots from the original commercial API runs; raw prompt/response cache logs (`*_cache.jsonl`) are excluded via `.gitignore`. To maintain verbatim fidelity with the original experiments, the LTC prompt templates (`src/papg/simulation/llm_agent.py`, `src/papg/guardrail.py`) and simulation markdown summaries (`results/summary.md`) retain their original Chinese enterprise workflow labels.
