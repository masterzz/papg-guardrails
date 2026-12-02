# Live LLM & Cross-Vendor/Cross-Channel Transfer Guide

This guide explains how to run live closed-loop ReAct agent experiments, B1/B1+ LLM-as-a-Judge baselines, and zero-retraining cross-vendor/cross-channel transfer using the zero-dependency OpenAI-compatible client in [`src/papg/simulation/llm_agent.py`](../src/papg/simulation/llm_agent.py).

## 1. Environment Configuration

`papg-guardrails` supports direct vendor endpoints (`deepseek`, `qwen`), any OpenAI-compatible REST endpoint or unified gateway (`openai-compatible`), and local servers (`local`, e.g., vLLM / Ollama / SGLang):

```bash
# Option A: Generic OpenAI-compatible endpoint or API gateway
export OPENAI_COMPAT_BASE_URL="https://api.openai.com/v1/chat/completions"
export OPENAI_COMPAT_API_KEY="your-api-key"
export OPENAI_COMPAT_MODEL="deepseek-v4.1-flash-sg"

# Option B: Direct DeepSeek API
export DEEPSEEK_API_KEY="your-deepseek-key"
export DEEPSEEK_MODEL="deepseek-chat"

# Option C: Direct Alibaba Cloud DashScope (Qwen)
export DASHSCOPE_API_KEY="your-dashscope-key"
export QWEN_MODEL="qwen-plus"

# Option D: Local OpenAI-compatible server (vLLM / Ollama / SGLang)
export LOCAL_BASE_URL="http://127.0.0.1:8000/v1/chat/completions"
export LOCAL_MODEL="Qwen2.5-14B-Instruct"
export LOCAL_API_KEY="local"
```

## 2. Running Live Closed-Loop Evaluations (RQ4)

The paper's progressive evaluation (`pool = 60 -> 150 -> 300`, `fault_ratio = 0.60`, `temperature = 0.5`, including both raw B1 and structured B1+ LLM judges and both GBDT and Logistic scorers) uses:

```bash
python run.py llm-eval \
  --provider openai-compatible \
  --model deepseek-v4.1-flash-sg \
  --judge-model deepseek-v4.1-flash-sg \
  --reasoning-effort none \
  --max-tokens 1024 \
  --temperature 0.5 \
  --pool-cases 300 \
  --fault-ratio 0.60 \
  --alpha 0.10 \
  --beta 0.15 \
  --bins 5 \
  --min-bin-size 10 \
  --workers 8 \
  --include-b1-judge \
  --b1-mode both \
  --also-logistic \
  --tag deepseek_v41_flash_300 \
  --out results_llm_300
```

> **Model snapshot & judge configuration note:** `deepseek-v4.1-flash-sg` was the hosted commercial snapshot identifier used during the November 2026 live runs via an OpenAI-compatible API endpoint; when connecting directly to DeepSeek's public API instead, pass `--provider deepseek --model deepseek-chat`. Setting `--judge-model` equal to `--model` evaluates B1/B1+ under matched model capacity and inference cost (with judge decoding fixed at `temperature = 0.0`); you may also pass any external frontier model to `--judge-model` for cross-model judge evaluation.

## 3. Cross-Vendor & Cross-Channel Zero-Retraining Transfer (RQ5)

Freezing the source scorer weights in `results_llm_300/llm_artifacts_deepseek_v41_flash_300`, transfer to a target vendor endpoint or alternate API channel using 120 recalibration cases, a disjoint 30-case paired A/B efficacy pilot (`I1` vs. `I2`), and 90 held-out test cases (`case-2026-0210..0299`):

```bash
python run.py llm-eval \
  --provider openai-compatible \
  --model <target-model-id> \
  --max-tokens 1024 \
  --temperature 0.5 \
  --transfer-artifacts results_llm_300/llm_artifacts_deepseek_v41_flash_300 \
  --recalibrate-cases 120 \
  --calibrate-efficacy \
  --efficacy-pilot-cases 30 \
  --test-offset 210 \
  --cases 90 \
  --fault-ratio 0.60 \
  --alpha 0.10 \
  --beta 0.15 \
  --bins 5 \
  --min-bin-size 10 \
  --workers 6 \
  --guardrails B0,B3,B4,B4_GL,PAPG,B4_RECAL,B4_RECAL_EFF,PAPG_RECAL,PAPG_RECAL_EFF,LOG_RECAL,LOG_RECAL_EFF \
  --tag <target-tag> \
  --out <target-dir>
```

For chain-of-thought models that emit longer reasoning traces (such as `MiniMax-M3.1-Flash`), pass `--max-tokens 3072 --reasoning-effort none`.

## 4. Output Artifacts

- `<out>/manifest.json`: Execution parameters, timestamps, and model/decoding configuration.
- `<out>/llm_artifacts_<tag>/`: Frozen prefix risk models and calibrated `GuaranteeLayer` JSON artifacts.
- `<out>/llm_eval_<tag>.json`: Full closed-loop safety, completion, alert, rework, cost, and finite-sample calibration metrics plus token usage breakdowns.
- `<out>/llm_cache.jsonl` (git-ignored): Local SHA-256 response cache enabling deterministic resumption after network interruptions.
