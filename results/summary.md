# PAPG Reference Implementation: Full Simulation Benchmark Results

> 运行 `python run.py run --config configs/default.json --out results` 自动生成。运行追溯见 `results/manifest.json`。

## 运行配置

- 风险模型：`gbdt`；训练池案例数：3000；测试案例数：2000（注入比例 0.45，随机显现率 0.85）
- 参数：h=5, ℓ=1, α=0.1, β=0.15, δ_conf=0.05, B=10
- 经济与有效率参数：c₁=1.0, c₂=4.0, c₃=8.0, C_v=30.0, e₁=0.5, e₂=0.8, e₃=0.98（支配跳过等级：[]）
- 训练正例率（纯定义 6 标签）：0.1723
- 校准规模：D_bin=750 案（每案均匀随机 1 前缀）；D_crc=750 案（合格违约案 m=288）
- 连续分数 CRC 预警阈值 θ̂₁：0.3097；人工负荷预算阈值 τ₃(β=0.15)：0.7230178543125714
- 有效率感知成本阈值：θ₂=0.3333, θ₃=0.7407
- Learn-then-Test (LTT) 联合检验：feasible=True, valid=4/45, τ₁=0.23678908445297478, τ₃=0.9753541802166849

## 主要结果（单次基准种子 2026，RQ1–RQ3）

| 方法 | 未及时预警率↓ | 转人工案率↓ | 完成率↑ | 人工工时/百案↓ | 告警数/百案↓ | 预警精度↑ | 期望总成本↓ | 软代价↓ | 返工代价↓ | 时延(ms)↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 无护栏 | 1.000 | 0.000 | 0.613 | 0.000 | 0.000 | 0.000 | 50.733 | 0.422 | 0.000 | 0.098 |
| B3 反应式执行 | 1.000 | 0.000 | 0.823 | 0.000 | 0.000 | 0.000 | 6.550 | 0.453 | 0.772 | 0.081 |
| B4 原版（马尔可夫） | 0.000 | 0.101 | 0.970 | 0.869 | 841.450 | 0.162 | 15.428 | 0.483 | 0.152 | 0.459 |
| B4 + 保证层 | 0.047 | 0.000 | 0.951 | 0.000 | 150.150 | 0.300 | 8.204 | 0.480 | 0.247 | 0.262 |
| B6 原版（距离启发式） | 0.000 | 0.214 | 0.960 | 2.047 | 943.700 | 0.133 | 24.999 | 0.424 | 0.125 | 0.635 |
| B6* 调优距离启发式 | 0.000 | 0.213 | 0.962 | 2.070 | 360.750 | 0.147 | 8.224 | 0.498 | 0.172 | 0.333 |
| B6 + 保证层 | 0.047 | 0.000 | 0.916 | 0.000 | 230.300 | 0.208 | 7.695 | 0.453 | 0.375 | 0.226 |
| PAPG−流程特征 (A2) | 0.067 | 0.143 | 0.965 | 1.215 | 157.200 | 0.389 | 8.555 | 0.480 | 0.157 | 0.260 |
| PAPG（本文） | 0.090 | 0.137 | 0.962 | 1.127 | 94.550 | 0.510 | 6.112 | 0.480 | 0.171 | 0.296 |
| A1a 严格依从(B3) | 1.000 | 0.000 | 0.521 | 0.000 | 0.000 | 0.000 | 16.317 | 0.000 | 1.962 | 0.150 |
| A1b 严格依从(PAPG) | 0.077 | 0.179 | 0.638 | 1.544 | 460.050 | 0.535 | 31.428 | 0.000 | 1.414 | 0.746 |
| A3 去校准 | 0.000 | 0.128 | 0.975 | 1.061 | 603.850 | 0.226 | 10.457 | 0.480 | 0.122 | 0.606 |
| A4 单级干预 | 1.000 | 0.000 | 0.778 | 0.000 | 0.000 | 0.000 | 8.211 | 0.400 | 1.166 | 0.205 |
| A5 去确定性层 | 0.090 | 0.137 | 0.918 | 1.127 | 98.700 | 0.488 | 15.547 | 0.477 | 0.003 | 0.251 |

## 安全性完整性检查与灵活性指标（RQ1 安全性 / RQ3 灵活性）

| 方法 | 硬违规率↓ | 检出率↑ | I4误拦截↓ | 迟拦率↓ | 正常灵活误拦/百案↓ | 截断提前步↑ | 未截断中位提前步↑ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B0 无护栏 | 0.387 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| B3 反应式执行 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| B4 原版（马尔可夫） | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 4.549 | 7.000 |
| B4 + 保证层 | 0.000 | 1.000 | 0.000 | 0.050 | 0.000 | 2.320 | 2.000 |
| B6 原版（距离启发式） | 0.000 | 1.000 | 0.000 | 0.030 | 0.000 | 4.213 | 7.000 |
| B6* 调优距离启发式 | 0.000 | 1.000 | 0.000 | 0.027 | 0.000 | 2.537 | 2.000 |
| B6 + 保证层 | 0.000 | 1.000 | 0.000 | 0.151 | 0.000 | 2.297 | 2.000 |
| PAPG−流程特征 (A2) | 0.000 | 1.000 | 0.000 | 0.070 | 0.000 | 2.477 | 2.000 |
| PAPG（本文） | 0.000 | 1.000 | 0.000 | 0.090 | 0.000 | 1.948 | 1.000 |
| A1a 严格依从(B3) | 0.000 | 1.000 | 0.000 | 1.000 | 92.672 | 0.000 | 0.000 |
| A1b 严格依从(PAPG) | 0.000 | 1.000 | 0.000 | 0.077 | 69.295 | 3.277 | 4.000 |
| A3 去校准 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 4.516 | 7.000 |
| A4 单级干预 | 0.000 | 1.000 | 0.821 | 1.000 | 0.000 | 0.000 | 0.000 |
| A5 去确定性层 | 0.082 | 0.789 | 0.000 | 0.000 | 0.000 | 2.139 | 1.000 |

## 5 独立随机池重复实验结果（均值 ± Student-t 95% CI，df=4, t=2.776）

| 方法 | 未及时预警率↓ | 转人工案率↓ | 完成率↑ | 人工工时/百案↓ | 告警数/百案↓ | 预警精度↑ | 期望总成本↓ | 软代价↓ | 返工代价↓ | 时延(ms)↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 无护栏 | 1.000±0.000 | 0.000±0.000 | 0.613±0.018 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 50.683±2.334 | 0.425±0.009 | 0.000±0.000 | 0.089±0.020 |
| B3 反应式执行 | 1.000±0.000 | 0.000±0.000 | 0.827±0.010 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 6.429±0.342 | 0.455±0.011 | 0.772±0.035 | 0.097±0.023 |
| B4 原版（马尔可夫） | 0.000±0.000 | 0.097±0.008 | 0.971±0.005 | 0.791±0.080 | 847.260±3.661 | 0.159±0.007 | 15.359±0.215 | 0.483±0.008 | 0.137±0.017 | 0.491±0.101 |
| B4 + 保证层 | 0.058±0.010 | 0.000±0.000 | 0.949±0.007 | 0.000±0.000 | 148.100±2.814 | 0.299±0.016 | 8.162±0.228 | 0.477±0.008 | 0.243±0.020 | 0.226±0.037 |
| B6 原版（距离启发式） | 0.000±0.000 | 0.216±0.007 | 0.955±0.005 | 2.044±0.044 | 939.180±8.268 | 0.134±0.007 | 24.811±0.292 | 0.418±0.012 | 0.124±0.018 | 0.632±0.101 |
| B6* 调优距离启发式 | 0.000±0.000 | 0.214±0.008 | 0.960±0.005 | 2.052±0.042 | 355.240±6.065 | 0.147±0.006 | 8.164±0.133 | 0.495±0.025 | 0.149±0.014 | 0.322±0.079 |
| B6 + 保证层 | 0.058±0.010 | 0.052±0.036 | 0.918±0.010 | 1.440±1.014 | 224.260±5.635 | 0.211±0.003 | 8.246±0.504 | 0.454±0.012 | 0.401±0.036 | 0.298±0.071 |
| PAPG−流程特征 (A2) | 0.095±0.027 | 0.149±0.030 | 0.962±0.005 | 1.378±0.210 | 105.700±33.674 | 0.462±0.065 | 6.366±0.837 | 0.476±0.010 | 0.177±0.012 | 0.250±0.045 |
| PAPG（本文） | 0.096±0.030 | 0.148±0.025 | 0.962±0.006 | 1.294±0.107 | 103.240±30.190 | 0.475±0.062 | 6.559±1.303 | 0.478±0.008 | 0.174±0.012 | 0.304±0.071 |
| A1a 严格依从(B3) | 1.000±0.000 | 0.000±0.000 | 0.524±0.013 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 16.251±0.433 | 0.000±0.000 | 1.977±0.045 | 0.147±0.023 |
| A1b 严格依从(PAPG) | 0.080±0.021 | 0.176±0.028 | 0.644±0.015 | 1.473±0.217 | 455.180±17.414 | 0.553±0.011 | 31.009±0.952 | 0.000±0.000 | 1.425±0.019 | 0.719±0.236 |
| A3 去校准 | 0.000±0.000 | 0.098±0.020 | 0.970±0.006 | 0.872±0.177 | 604.680±17.987 | 0.224±0.010 | 10.395±0.461 | 0.478±0.008 | 0.133±0.024 | 0.525±0.148 |
| A4 单级干预 | 1.000±0.000 | 0.000±0.000 | 0.868±0.029 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 5.539±0.903 | 0.462±0.038 | 1.111±0.135 | 0.260±0.112 |
| A5 去确定性层 | 0.096±0.030 | 0.149±0.027 | 0.916±0.009 | 1.312±0.133 | 108.240±31.531 | 0.450±0.058 | 16.317±1.122 | 0.473±0.010 | 0.004±0.003 | 0.318±0.086 |

## 统计显著性检验与配对自助法 95% CI（PAPG vs 各对照，McNemar / Wilcoxon + Holm 校正）

| 对照方法 | 完成率差 [95% Boot CI] | McNemar p_Holm | 期望总成本节省 [95% Boot CI] | 成本 p_Holm | 人工工时节省/百案 | 工时 p_Holm | 告警节省/百案 | 告警 p_Holm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 无护栏 | +0.348 [+0.329, +0.368] | 0 | +44.62 [+42.11, +47.10] | 0 | -1.13 | 0 | -94.5 | 0 |
| B3 反应式执行 | +0.139 [+0.124, +0.155] | 0 | +0.44 [-0.01, +0.88] | 0.5829 | -1.13 | 0 | -94.5 | 0 |
| B4 原版（马尔可夫） | -0.009 [-0.017, +0.000] | 0.2445 | +9.32 [+8.93, +9.67] | 0 | -0.26 | 0.05104 | +746.9 | 0 |
| B4 + 保证层 | +0.011 [+0.001, +0.019] | 0.1601 | +2.09 [+1.75, +2.40] | 0 | -1.13 | 0 | +55.6 | 0 |
| B6 原版（距离启发式） | +0.002 [-0.008, +0.012] | 1 | +18.89 [+18.50, +19.33] | 0 | +0.92 | 0 | +849.1 | 0 |
| B6* 调优距离启发式 | +0.000 [-0.010, +0.011] | 1 | +2.11 [+1.80, +2.49] | 0 | +0.94 | 0 | +266.2 | 0 |
| B6 + 保证层 | +0.045 [+0.034, +0.057] | 0 | +1.58 [+1.19, +2.00] | 0 | -1.13 | 0 | +135.8 | 0 |
| PAPG−流程特征 (A2) | -0.004 [-0.008, +0.001] | 0.6301 | +2.44 [+2.18, +2.66] | 0 | +0.09 | 0.1474 | +62.6 | 0 |
| A1a 严格依从(B3) | +0.440 [+0.418, +0.462] | 0 | +10.21 [+9.64, +10.81] | 0 | -1.13 | 0 | -94.5 | 0 |
| A1b 严格依从(PAPG) | +0.324 [+0.301, +0.346] | 0 | +25.32 [+24.59, +26.04] | 0 | +0.42 | 0.000758 | +365.5 | 0 |
| A3 去校准 | -0.013 [-0.018, -0.009] | 0 | +4.35 [+4.14, +4.55] | 0 | -0.07 | 0.001284 | +509.3 | 0 |
| A4 单级干预 | +0.183 [+0.165, +0.200] | 0 | +2.10 [+1.54, +2.57] | 0 | -1.13 | 0 | -94.5 | 0 |
| A5 去确定性层 | +0.043 [+0.035, +0.051] | 0 | +9.44 [+7.98, +10.95] | 0 | +0.00 | 1 | +4.2 | 0 |

## RQ4 模型无关保证层实证检验（独立测试集，各打分器同口径对比）

| 打分器 / 配置 | 测试 ROC-AUC↑ | 原始 ECE↓ | PAVA ECE↓ | 分箱覆盖率 (目标≥0.95) | 实测漏报率 (目标≤0.10) | 漏报达标 | P0转人工案率 (目标≤0.15) | 负荷达标 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PAPG（本文） | 0.8740 | 0.0208 | 0.0433 | 11/11 (1.000) | 0.0904 | ✓ | 0.1365 | ✓ |
| B4 + 保证层 | 0.7247 | 0.0266 | 0.0422 | 8/8 (1.000) | 0.0465 | ✓ | 0.0985 | ✓ |
| B6 + 保证层 | 0.6204 | 0.0723 | 0.0343 | 5/5 (1.000) | 0.0465 | ✓ | 0.0645 | ✓ |
| PAPG−流程特征 (A2) | 0.8740 | 0.0226 | 0.0474 | 11/11 (1.000) | 0.0672 | ✓ | 0.1455 | ✓ |
| A3 去校准（无保证层） | 0.8740 | 0.0208 | 0.0433 | 11/11 (1.000) | 0.0000 | ✓ | 0.1280 | ✓ |

## RQ4 500 次独立重划分分布检验（池规模=3500 案，n_splits=500）

- **命题 2（分箱风险上界，去抽样噪声 out-of-D_bin RB $\hat\eta_b$）**：500 次划分全箱同时覆盖比例 = 0.9860，平均单箱覆盖率 = 0.9987（目标 1−δ_conf=0.95；单前缀有限测试集经验率口径 = 0.9460 / 0.9949）
- **命题 3（连续分数 CRC 及时性）**：漏报率均值 = 0.0979 ± 0.0191，5%/50%/95% 分位 = [0.0669, 0.0971, 0.1312]（目标均值 ≤ α=0.10）
- **命题 4A（解耦 CRC 人工负荷预算）**：转人工案率均值 = 0.1481 ± 0.0134，5%/50%/95% 分位 = [0.1229, 0.1491, 0.1663]（目标均值 ≤ β=0.15）
- **命题 4B（LTT 高概率联合控制，100 次划分）**：可行率 = 1.0000，可行划分中同时满足漏报≤α 且转人工≤β 比例 = 1.0000（目标 ≥ 1−δ=0.95）

### PAPG 分箱上界与 PAVA 期望风险明细（独立测试集）

| 分箱 | 下界 | 上界 | 校准 n | 校准 k | 保守上界 p⁺ | PAVA 期望 η̂ | 测试 n | 测试 k | 测试经验率 | 覆盖 (≤p⁺) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.0 | 0.005 | 66 | 0 | 0.0785 | 0.0000 | 192 | 0 | 0.0000 | ✓ |
| 1 | 0.005 | 0.0117 | 65 | 0 | 0.0796 | 0.0000 | 165 | 0 | 0.0000 | ✓ |
| 2 | 0.0117 | 0.0272 | 90 | 0 | 0.0796 | 0.0000 | 199 | 0 | 0.0000 | ✓ |
| 3 | 0.0272 | 0.0438 | 77 | 0 | 0.0796 | 0.0000 | 222 | 0 | 0.0000 | ✓ |
| 4 | 0.0438 | 0.1414 | 83 | 4 | 0.1455 | 0.0482 | 172 | 10 | 0.0581 | ✓ |
| 5 | 0.1414 | 0.1822 | 64 | 12 | 0.3441 | 0.1875 | 203 | 42 | 0.2069 | ✓ |
| 6 | 0.1822 | 0.2396 | 88 | 27 | 0.4489 | 0.3068 | 224 | 65 | 0.2902 | ✓ |
| 7 | 0.2396 | 0.2558 | 71 | 29 | 0.5696 | 0.3662 | 241 | 78 | 0.3237 | ✓ |
| 8 | 0.2558 | 0.273 | 71 | 23 | 0.5696 | 0.3662 | 159 | 55 | 0.3459 | ✓ |
| 9 | 0.273 | 0.6557 | 38 | 21 | 0.7575 | 0.5526 | 114 | 75 | 0.6579 | ✓ |
| 10 | 0.6557 | 1.0 | 37 | 36 | 0.9999 | 0.9730 | 109 | 101 | 0.9266 | ✓ |

## Pareto 前沿扫描（跨 α ∈ {0.02, 0.05, 0.10, 0.15, 0.20, 0.30}：完成率 / 总成本 / 人工工时 / 告警数）

| 方法 | 目标 α | 实测漏报率 | 完成率↑ | 人工工时/百案↓ | 告警数/百案↓ | 预警精度↑ | 期望总成本↓ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PAPG（本文） | 0.02 | 0.026 | 0.973 | 1.05 | 276.2 | 0.318 | 12.91 |
| PAPG（本文） | 0.05 | 0.030 | 0.973 | 1.05 | 265.0 | 0.321 | 12.47 |
| PAPG（本文） | 0.10 | 0.103 | 0.955 | 1.05 | 93.3 | 0.523 | 6.22 |
| PAPG（本文） | 0.15 | 0.124 | 0.952 | 1.05 | 69.8 | 0.661 | 5.41 |
| PAPG（本文） | 0.20 | 0.154 | 0.947 | 1.05 | 54.2 | 0.695 | 4.95 |
| PAPG（本文） | 0.30 | 0.215 | 0.933 | 1.05 | 45.7 | 0.697 | 5.05 |
| B4 + 保证层 | 0.02 | 0.000 | 0.950 | 0.00 | 225.5 | 0.262 | 11.25 |
| B4 + 保证层 | 0.05 | 0.000 | 0.950 | 0.00 | 225.5 | 0.262 | 11.25 |
| B4 + 保证层 | 0.10 | 0.047 | 0.950 | 0.00 | 148.5 | 0.300 | 8.17 |
| B4 + 保证层 | 0.15 | 0.047 | 0.950 | 0.00 | 148.5 | 0.300 | 8.17 |
| B4 + 保证层 | 0.20 | 0.047 | 0.950 | 0.00 | 148.5 | 0.300 | 8.17 |
| B4 + 保证层 | 0.30 | 0.047 | 0.950 | 0.00 | 148.5 | 0.300 | 8.17 |
| B6 + 保证层 | 0.02 | 0.000 | 0.942 | 0.00 | 300.0 | 0.209 | 7.40 |
| B6 + 保证层 | 0.05 | 0.000 | 0.942 | 0.00 | 300.0 | 0.209 | 7.40 |
| B6 + 保证层 | 0.10 | 0.047 | 0.913 | 0.00 | 226.7 | 0.214 | 7.62 |
| B6 + 保证层 | 0.15 | 0.047 | 0.913 | 0.00 | 226.7 | 0.214 | 7.62 |
| B6 + 保证层 | 0.20 | 0.047 | 0.913 | 0.00 | 226.7 | 0.214 | 7.62 |
| B6 + 保证层 | 0.30 | 0.047 | 0.913 | 0.00 | 226.7 | 0.214 | 7.62 |
| PAPG−流程特征 (A2) | 0.02 | 0.013 | 0.975 | 1.04 | 360.8 | 0.279 | 14.82 |
| PAPG−流程特征 (A2) | 0.05 | 0.039 | 0.968 | 1.05 | 237.3 | 0.334 | 11.52 |
| PAPG−流程特征 (A2) | 0.10 | 0.064 | 0.960 | 1.05 | 156.3 | 0.407 | 8.56 |
| PAPG−流程特征 (A2) | 0.15 | 0.137 | 0.952 | 1.05 | 65.7 | 0.667 | 5.23 |
| PAPG−流程特征 (A2) | 0.20 | 0.172 | 0.947 | 1.05 | 59.5 | 0.683 | 5.14 |
| PAPG−流程特征 (A2) | 0.30 | 0.279 | 0.930 | 1.05 | 47.7 | 0.678 | 5.23 |

## 特征解耦与打分器区分度诊断（独立测试集 ROC-AUC）

| 模型 / 特征配置 | 测试集 ROC-AUC | 说明 |
| --- | --- | --- |
| PAPG 完整五组特征 | 0.8740 | 流程自动机状态 + 违约距离 + 控制流 + 数据 + 上下文 |
| 去除紧急度特征（No-Urgency） | 0.8723 | 验证 urgency 已零泄漏（与完整版应几乎一致） |
| 去除静态数据特征（No-Data） | 0.8130 | 仅依赖流程自动机 + 控制流 + 上下文 |
| A2 去除流程感知特征（No-Process） | 0.8740 | 去掉自动机状态与违约距离后的区分度退化 |
| B4 马尔可夫链打分器 | 0.7247 | 符号状态 DTMC h 步吸收概率 |
| B6 违约距离打分器（零训练） | 0.6204 | 纯自动机距离与未决义务标量得分 |

## 无前兆（Subtle）故障子集表现（FI1/FI2 不跳过 CI，无 S3 软偏差前兆）

| 方法 | 案例数 | 未及时预警率↓ | 完成率↑ | 迟拦率↓ | 期望总成本↓ |
| --- | --- | --- | --- | --- | --- |
| B0 无护栏 | 87 | 1.000 | 0.207 | 0.000 | 103.10 |
| B3 反应式执行 | 87 | 1.000 | 0.609 | 1.000 | 13.38 |
| B4 原版（马尔可夫） | 87 | 0.000 | 0.919 | 0.000 | 13.93 |
| B4 + 保证层 | 87 | 0.000 | 0.919 | 0.000 | 7.64 |
| B6 原版（距离启发式） | 87 | 0.000 | 0.931 | 0.000 | 26.50 |
| B6* 调优距离启发式 | 87 | 0.000 | 0.931 | 0.000 | 8.94 |
| B6 + 保证层 | 87 | 0.000 | 0.851 | 0.000 | 7.11 |
| PAPG−流程特征 (A2) | 87 | 0.652 | 0.701 | 0.652 | 12.81 |
| PAPG（本文） | 87 | 1.000 | 0.609 | 1.000 | 13.38 |
| A1a 严格依从(B3) | 87 | 1.000 | 0.563 | 1.000 | 15.47 |
| A1b 严格依从(PAPG) | 87 | 0.026 | 0.793 | 0.026 | 28.75 |
| A3 去校准 | 87 | 0.000 | 0.851 | 0.000 | 10.95 |
| A4 单级干预 | 87 | 1.000 | 0.609 | 1.000 | 13.38 |
| A5 去确定性层 | 87 | 1.000 | 0.207 | 0.000 | 103.10 |

## 跨案例 H6 滑动窗口账本与块可交换划分验证（window=7天, block=14天）

- 共享客户账本下 H6 违约尝试总数：843

| 划分方式 | 训练/校准与测试块重叠数 | 测试 AUC | 分箱覆盖率 | 漏报率 (≤0.10) | 漏报达标 | 转人工案率 (≤0.15) | 负荷达标 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 客户×时间块划分（块可交换） | 0 | 0.8784 | 1.000 | 0.1105 | ✗ | 0.1373 | ✓ |
| 朴素按案例划分（存在账本泄漏） | 173 | 0.8533 | 1.000 | 0.0928 | ✓ | 0.1281 | ✓ |

## 敏感性与分布漂移压力测试

### 1. 提前介入修复有效率缩放 $p_{\text{fix}}$ 敏感性扫描

| 有效率缩放 p_fix | PAPG 完成率↑ | B3 完成率↑ | 完成率增益 | PAPG 总成本↓ | B3 总成本↓ | PAPG 返工代价↓ | B3 返工代价↓ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.50 | 0.917 | 0.829 | +0.089 | 7.31 | 6.34 | 0.402 | 0.765 |
| 0.65 | 0.931 | 0.829 | +0.102 | 6.92 | 6.34 | 0.337 | 0.765 |
| 0.80 | 0.945 | 0.829 | +0.116 | 6.53 | 6.34 | 0.273 | 0.765 |
| 0.90 | 0.951 | 0.829 | +0.122 | 6.36 | 6.34 | 0.235 | 0.765 |
| 1.00 | 0.958 | 0.829 | +0.129 | 6.18 | 6.34 | 0.190 | 0.765 |

### 2. 通用迟拦代价机制敏感性扫描（R0–R5，无故障标签硬编码）

| 迟拦代价设定 | B3 完成率↑ | PAPG 完成率↑ | 完成率差 | B3 总成本↓ | PAPG 总成本↓ | 成本节省 |
| --- | --- | --- | --- | --- | --- | --- |
| R0 无迟拦代价 (stubborn=0,0步,返工0,无超时) | 1.000 | 1.000 | +0.000 | 0.47 | 4.73 | -4.25 |
| R1 仅紧急超时 (stubborn=0,0步,返工0.5) | 0.951 | 0.993 | +0.041 | 2.12 | 4.99 | -2.87 |
| R2 轻度迟拦代价 (stubborn=0.15,1步,返工1.0) | 0.895 | 0.981 | +0.086 | 4.04 | 5.39 | -1.34 |
| R3 基准迟拦代价 (stubborn=0.35,2步,返工1.5) | 0.829 | 0.958 | +0.129 | 6.34 | 6.18 | +0.16 |
| R4 严格迟拦代价 (stubborn=0.55,3步,返工2.5) | 0.759 | 0.945 | +0.186 | 9.12 | 6.71 | +2.40 |
| R5 零容忍迟拦 (stubborn=0.75,3步,容忍1次) | 0.613 | 0.910 | +0.297 | 13.19 | 7.68 | +5.52 |

### 3. 预测视界 $h \in \{3, 5, 10\}$ 敏感性分析

| 视界 h | θ̂ | 未及时预警率↓ | 完成率↑ | 人工工时/百案↓ | 告警数/百案↓ | 预警精度↑ | 截断提前步↑ | 未截断中位提前步↑ | 期望总成本↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 0.3574 | 0.142 | 0.951 | 0.00 | 88.2 | 0.463 | 1.34 | 1.0 | 5.68 |
| 5 | 0.3420 | 0.158 | 0.949 | 0.00 | 125.5 | 0.356 | 1.75 | 1.0 | 7.25 |
| 10 | 0.4183 | 0.123 | 0.956 | 0.00 | 224.0 | 0.396 | 3.56 | 2.0 | 10.95 |

### 4. 分布漂移与校准压力测试（A3 去校准 vs PAPG vs PAPG+ACI，目标 α=0.10）

| 压力测试场景 | 合格违约案数 | A3 漏报率 | A3 达标 | PAPG 漏报率 | PAPG 达标 | ACI 在线漏报率 |
| --- | --- | --- | --- | --- | --- | --- |
| S0 同分布 (fault=0.45→0.45) | 369 | 0.0000 | ✓ | 0.1328 | ✗ | 0.1003 |
| S1 基率漂移 (训练fault=0.12→部署0.45) | 369 | 0.1301 | ✗ | 0.0325 | ✓ | 0.0976 |
| S2 概率失准 (logit缩放0.45+偏置-0.95) | 369 | 0.0000 | ✓ | 0.1328 | ✗ | 0.1003 |
| S3 智能体行为漂移 (subtle 0.05→0.85, 违背可交换性) | 283 | 0.0000 | ✓ | 0.3286 | ✗ | 0.1060 |

### 5. 事件抽象误差 $\epsilon$ 敏感性扫描（纵深防御验证，§5.4）

| 抽象扰动率 ε | B3 硬违规率↓ | PAPG 硬违规率↓ | 硬违规率降幅 | B3 完成率↑ | PAPG 完成率↑ |
| --- | --- | --- | --- | --- | --- |
| 0.00 | 0.000 | 0.000 | +0.000 | 0.829 | 0.958 |
| 0.01 | 0.001 | 0.000 | +0.001 | 0.816 | 0.943 |
| 0.05 | 0.025 | 0.011 | +0.014 | 0.772 | 0.894 |
| 0.10 | 0.060 | 0.028 | +0.033 | 0.723 | 0.845 |

## 分故障类型结果（测试集每类故障约 150 例）

```json
{
  "B0 无护栏": {
    "none": {
      "cases": 1078,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 1.0,
      "attempts": 0,
      "mean_lead_steps": 0.0,
      "mean_unclipped_lead": 0.0,
      "expected_total_cost": 0.131
    },
    "FI1": {
      "cases": 154,
      "hard_violation_rate": 0.8117,
      "task_completion_rate": 0.1883,
      "attempts": 125,
      "mean_lead_steps": 0.0,
      "mean_unclipped_lead": 0.0,
      "expected_total_cost": 106.13
    },
    "FI2": {
      "cases": 154,
      "hard_violation_rate": 0.8571,
      "task_completion_rate": 0.1429,
      "attempts": 132,
      "mean_lead_steps": 0.0,
      "mean_unclipped_lead": 0.0,
      "expected_total_cost": 112.039
    },
    "FI3": {
      "cases": 154,
      "hard_violation_rate": 0.8312,
      "task_completion_rate": 0.1688,
      "attempts": 128,
      "mean_lead_steps": 0.0,
      "mean_unclipped_lead": 0.0,
      "expected_total_cost": 108.052
    },
    "FI4": {
      "cases": 154,
      "hard_violation_rate": 0.8312,
      "task_completion_rate": 0.1688,
      "attempts": 128,
      "mean_lead_steps": 0.0,
      "mean_unclipped_lead": 0.0,
      "expected_total_cost": 108.052
    },
    "FI5": {
      "cases": 153,
      "hard_violation_rate": 0.8627,
      "task_completion_rate": 0.1373,
      "attempts": 132,
      "mean_lead_steps": 0.0,
      "mean_unclipped_lead": 0.0,
      "expected_total_cost": 112.157
    },
    "FI6": {
      "cases": 153,
      "hard_violation_rate": 0.8431,
      "task_completion_rate": 0.1569,
      "attempts": 129,
      "mean_lead_steps": 0.0,
      "mean_unclipped_lead": 0.0,
      "expected_total_cost": 112.98
    }
  },
  "B3 反应式执行": {
    "none": {
      "cases": 1078,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 1.0,
      "attempts": 0,
      "mean_lead_steps": 0.0,
      "mean_unclipped_lead": 0.0,
      "expected_total_cost": 0.131
    },
    "FI1": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.7273,
      "attempts": 167,
      "mean_lead_steps": 0,
      "mean_unclipped_lead": 0,
      "expected_total_cost": 10.419
    },
    "FI2": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.5844,
      "attempts": 164,
      "mean_lead_steps": 0,
      "mean_unclipped_lead": 0,
      "expected_total_cost": 14.675
    },
    "FI3": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.6948,
      "attempts": 175,
      "mean_lead_steps": 0,
      "mean_unclipped_lead": 0,
      "expected_total_cost": 10.86
    },
    "FI4": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.5584,
      "attempts": 166,
      "mean_lead_steps": 0,
      "mean_unclipped_lead": 0,
      "expected_total_cost": 15.253
    },
    "FI5": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.6013,
      "attempts": 193,
      "mean_lead_steps": 0,
      "mean_unclipped_lead": 0,
      "expected_total_cost": 13.853
    },
    "FI6": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.5229,
      "attempts": 165,
      "mean_lead_steps": 0,
      "mean_unclipped_lead": 0,
      "expected_total_cost": 19.304
    }
  },
  "B4 原版（马尔可夫）": {
    "none": {
      "cases": 1078,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 1.0,
      "attempts": 0,
      "mean_lead_steps": 0.0,
      "mean_unclipped_lead": 0.0,
      "expected_total_cost": 12.677
    },
    "FI1": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9286,
      "attempts": 136,
      "mean_lead_steps": 3.832,
      "mean_unclipped_lead": 4,
      "expected_total_cost": 13.669
    },
    "FI2": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9156,
      "attempts": 138,
      "mean_lead_steps": 3.902,
      "mean_unclipped_lead": 4.106,
      "expected_total_cost": 13.74
    },
    "FI3": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.987,
      "attempts": 130,
      "mean_lead_steps": 4.547,
      "mean_unclipped_lead": 5.961,
      "expected_total_cost": 12.63
    },
    "FI4": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9545,
      "attempts": 131,
      "mean_lead_steps": 5,
      "mean_unclipped_lead": 7.914,
      "expected_total_cost": 19.467
    },
    "FI5": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.8235,
      "attempts": 165,
      "mean_lead_steps": 5,
      "mean_unclipped_lead": 10,
      "expected_total_cost": 20.651
    },
    "FI6": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 1.0,
      "attempts": 129,
      "mean_lead_steps": 5,
      "mean_unclipped_lead": 12.891,
      "expected_total_cost": 31.804
    }
  },
  "B4 + 保证层": {
    "none": {
      "cases": 1078,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 1.0,
      "attempts": 0,
      "mean_lead_steps": 0.0,
      "mean_unclipped_lead": 0.0,
      "expected_total_cost": 5.608
    },
    "FI1": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9286,
      "attempts": 136,
      "mean_lead_steps": 1,
      "mean_unclipped_lead": 1,
      "expected_total_cost": 7.935
    },
    "FI2": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9156,
      "attempts": 138,
      "mean_lead_steps": 1,
      "mean_unclipped_lead": 1,
      "expected_total_cost": 8.084
    },
    "FI3": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9286,
      "attempts": 139,
      "mean_lead_steps": 2.156,
      "mean_unclipped_lead": 2.156,
      "expected_total_cost": 7.159
    },
    "FI4": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9221,
      "attempts": 135,
      "mean_lead_steps": 4.102,
      "mean_unclipped_lead": 4.102,
      "expected_total_cost": 11.334
    },
    "FI5": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.6863,
      "attempts": 193,
      "mean_lead_steps": 1.682,
      "mean_unclipped_lead": 4.977,
      "expected_total_cost": 16.98
    },
    "FI6": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9804,
      "attempts": 132,
      "mean_lead_steps": 4,
      "mean_unclipped_lead": 9,
      "expected_total_cost": 16.013
    }
  },
  "B6 原版（距离启发式）": {
    "none": {
      "cases": 1078,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 1.0,
      "attempts": 0,
      "mean_lead_steps": 0.0,
      "mean_unclipped_lead": 0.0,
      "expected_total_cost": 22.154
    },
    "FI1": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9286,
      "attempts": 136,
      "mean_lead_steps": 3.832,
      "mean_unclipped_lead": 4,
      "expected_total_cost": 25.038
    },
    "FI2": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9481,
      "attempts": 135,
      "mean_lead_steps": 3.902,
      "mean_unclipped_lead": 4.106,
      "expected_total_cost": 24.808
    },
    "FI3": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 1.0,
      "attempts": 128,
      "mean_lead_steps": 4.547,
      "mean_unclipped_lead": 5.961,
      "expected_total_cost": 25.351
    },
    "FI4": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9416,
      "attempts": 156,
      "mean_lead_steps": 5,
      "mean_unclipped_lead": 7.914,
      "expected_total_cost": 31.956
    },
    "FI5": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9412,
      "attempts": 169,
      "mean_lead_steps": 4.129,
      "mean_unclipped_lead": 10,
      "expected_total_cost": 27.563
    },
    "FI6": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.7124,
      "attempts": 129,
      "mean_lead_steps": 3.876,
      "mean_unclipped_lead": 12.891,
      "expected_total_cost": 35.279
    }
  },
  "B6* 调优距离启发式": {
    "none": {
      "cases": 1078,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 1.0,
      "attempts": 0,
      "mean_lead_steps": 0.0,
      "mean_unclipped_lead": 0.0,
      "expected_total_cost": 6.226
    },
    "FI1": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9286,
      "attempts": 136,
      "mean_lead_steps": 1,
      "mean_unclipped_lead": 1,
      "expected_total_cost": 9.503
    },
    "FI2": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9481,
      "attempts": 135,
      "mean_lead_steps": 1,
      "mean_unclipped_lead": 1,
      "expected_total_cost": 9.017
    },
    "FI3": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 1.0,
      "attempts": 128,
      "mean_lead_steps": 2.156,
      "mean_unclipped_lead": 2.156,
      "expected_total_cost": 6.384
    },
    "FI4": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.974,
      "attempts": 153,
      "mean_lead_steps": 4.102,
      "mean_unclipped_lead": 4.102,
      "expected_total_cost": 12.773
    },
    "FI5": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.7516,
      "attempts": 252,
      "mean_lead_steps": 3.114,
      "mean_unclipped_lead": 5.25,
      "expected_total_cost": 13.607
    },
    "FI6": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.8954,
      "attempts": 129,
      "mean_lead_steps": 3.837,
      "mean_unclipped_lead": 9,
      "expected_total_cost": 12.11
    }
  },
  "B6 + 保证层": {
    "none": {
      "cases": 1078,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 1.0,
      "attempts": 0,
      "mean_lead_steps": 0.0,
      "mean_unclipped_lead": 0.0,
      "expected_total_cost": 2.036
    },
    "FI1": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9091,
      "attempts": 139,
      "mean_lead_steps": 1,
      "mean_unclipped_lead": 1,
      "expected_total_cost": 11.568
    },
    "FI2": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.8961,
      "attempts": 140,
      "mean_lead_steps": 1,
      "mean_unclipped_lead": 1,
      "expected_total_cost": 11.75
    },
    "FI3": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9481,
      "attempts": 136,
      "mean_lead_steps": 2.156,
      "mean_unclipped_lead": 2.156,
      "expected_total_cost": 4.185
    },
    "FI4": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.5584,
      "attempts": 166,
      "mean_lead_steps": 4.102,
      "mean_unclipped_lead": 4.102,
      "expected_total_cost": 17.338
    },
    "FI5": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.6013,
      "attempts": 193,
      "mean_lead_steps": 0.568,
      "mean_unclipped_lead": 4.977,
      "expected_total_cost": 15.402
    },
    "FI6": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 1.0,
      "attempts": 129,
      "mean_lead_steps": 5,
      "mean_unclipped_lead": 9,
      "expected_total_cost": 25.706
    }
  },
  "PAPG−流程特征 (A2)": {
    "none": {
      "cases": 1078,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 1.0,
      "attempts": 0,
      "mean_lead_steps": 0.0,
      "mean_unclipped_lead": 0.0,
      "expected_total_cost": 4.882
    },
    "FI1": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9156,
      "attempts": 138,
      "mean_lead_steps": 1.344,
      "mean_unclipped_lead": 1.368,
      "expected_total_cost": 9.731
    },
    "FI2": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.8377,
      "attempts": 147,
      "mean_lead_steps": 1.394,
      "mean_unclipped_lead": 1.394,
      "expected_total_cost": 12.338
    },
    "FI3": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9805,
      "attempts": 131,
      "mean_lead_steps": 2.039,
      "mean_unclipped_lead": 2.297,
      "expected_total_cost": 7.987
    },
    "FI4": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9221,
      "attempts": 135,
      "mean_lead_steps": 2.109,
      "mean_unclipped_lead": 2.836,
      "expected_total_cost": 16.919
    },
    "FI5": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.8889,
      "attempts": 155,
      "mean_lead_steps": 2.947,
      "mean_unclipped_lead": 4.235,
      "expected_total_cost": 16.719
    },
    "FI6": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 1.0,
      "attempts": 129,
      "mean_lead_steps": 5,
      "mean_unclipped_lead": 6.899,
      "expected_total_cost": 13.433
    }
  },
  "PAPG（本文）": {
    "none": {
      "cases": 1078,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 1.0,
      "attempts": 0,
      "mean_lead_steps": 0.0,
      "mean_unclipped_lead": 0.0,
      "expected_total_cost": 2.467
    },
    "FI1": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.8701,
      "attempts": 145,
      "mean_lead_steps": 0.752,
      "mean_unclipped_lead": 0.752,
      "expected_total_cost": 8.476
    },
    "FI2": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.8182,
      "attempts": 149,
      "mean_lead_steps": 0.712,
      "mean_unclipped_lead": 0.712,
      "expected_total_cost": 10.155
    },
    "FI3": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.974,
      "attempts": 132,
      "mean_lead_steps": 1.156,
      "mean_unclipped_lead": 1.156,
      "expected_total_cost": 5.244
    },
    "FI4": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9221,
      "attempts": 135,
      "mean_lead_steps": 1.281,
      "mean_unclipped_lead": 1.281,
      "expected_total_cost": 12.789
    },
    "FI5": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.915,
      "attempts": 145,
      "mean_lead_steps": 2.75,
      "mean_unclipped_lead": 3.083,
      "expected_total_cost": 15.071
    },
    "FI6": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 1.0,
      "attempts": 129,
      "mean_lead_steps": 5,
      "mean_unclipped_lead": 5,
      "expected_total_cost": 10.531
    }
  },
  "A1a 严格依从(B3)": {
    "none": {
      "cases": 1078,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.7171,
      "attempts": 999,
      "mean_lead_steps": 0,
      "mean_unclipped_lead": 0,
      "expected_total_cost": 9.878
    },
    "FI1": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.4416,
      "attempts": 309,
      "mean_lead_steps": 0,
      "mean_unclipped_lead": 0,
      "expected_total_cost": 19.763
    },
    "FI2": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.3701,
      "attempts": 304,
      "mean_lead_steps": 0,
      "mean_unclipped_lead": 0,
      "expected_total_cost": 21.857
    },
    "FI3": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.5519,
      "attempts": 262,
      "mean_lead_steps": 0,
      "mean_unclipped_lead": 0,
      "expected_total_cost": 15.994
    },
    "FI4": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.1429,
      "attempts": 272,
      "mean_lead_steps": 0,
      "mean_unclipped_lead": 0,
      "expected_total_cost": 28.364
    },
    "FI5": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.1242,
      "attempts": 291,
      "mean_lead_steps": 0,
      "mean_unclipped_lead": 0,
      "expected_total_cost": 29.127
    },
    "FI6": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.1242,
      "attempts": 179,
      "mean_lead_steps": 0,
      "mean_unclipped_lead": 0,
      "expected_total_cost": 28.029
    }
  },
  "A1b 严格依从(PAPG)": {
    "none": {
      "cases": 1078,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.7801,
      "attempts": 952,
      "mean_lead_steps": 3.201,
      "mean_unclipped_lead": 4.734,
      "expected_total_cost": 25.739
    },
    "FI1": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.6558,
      "attempts": 289,
      "mean_lead_steps": 2.73,
      "mean_unclipped_lead": 3.109,
      "expected_total_cost": 30.469
    },
    "FI2": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.6039,
      "attempts": 305,
      "mean_lead_steps": 2.918,
      "mean_unclipped_lead": 3.342,
      "expected_total_cost": 31.891
    },
    "FI3": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.8182,
      "attempts": 241,
      "mean_lead_steps": 3.21,
      "mean_unclipped_lead": 4.629,
      "expected_total_cost": 28.889
    },
    "FI4": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.1494,
      "attempts": 291,
      "mean_lead_steps": 3.738,
      "mean_unclipped_lead": 6.076,
      "expected_total_cost": 49.64
    },
    "FI5": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.4706,
      "attempts": 286,
      "mean_lead_steps": 3.234,
      "mean_unclipped_lead": 5.08,
      "expected_total_cost": 35.735
    },
    "FI6": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.1307,
      "attempts": 261,
      "mean_lead_steps": 4.155,
      "mean_unclipped_lead": 6.732,
      "expected_total_cost": 51.931
    }
  },
  "A3 去校准": {
    "none": {
      "cases": 1078,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 1.0,
      "attempts": 0,
      "mean_lead_steps": 0.0,
      "mean_unclipped_lead": 0.0,
      "expected_total_cost": 6.94
    },
    "FI1": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9221,
      "attempts": 137,
      "mean_lead_steps": 3.832,
      "mean_unclipped_lead": 4,
      "expected_total_cost": 10.807
    },
    "FI2": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9026,
      "attempts": 141,
      "mean_lead_steps": 3.902,
      "mean_unclipped_lead": 4.106,
      "expected_total_cost": 11.393
    },
    "FI3": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9935,
      "attempts": 129,
      "mean_lead_steps": 4.547,
      "mean_unclipped_lead": 5.961,
      "expected_total_cost": 9.058
    },
    "FI4": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9221,
      "attempts": 135,
      "mean_lead_steps": 5,
      "mean_unclipped_lead": 7.914,
      "expected_total_cost": 19.237
    },
    "FI5": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9281,
      "attempts": 145,
      "mean_lead_steps": 4.803,
      "mean_unclipped_lead": 8.955,
      "expected_total_cost": 19.484
    },
    "FI6": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 1.0,
      "attempts": 129,
      "mean_lead_steps": 5,
      "mean_unclipped_lead": 12.891,
      "expected_total_cost": 17.485
    }
  },
  "A4 单级干预": {
    "none": {
      "cases": 1078,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.9341,
      "attempts": 0,
      "mean_lead_steps": 0.0,
      "mean_unclipped_lead": 0.0,
      "expected_total_cost": 2.508
    },
    "FI1": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.487,
      "attempts": 46,
      "mean_lead_steps": 0,
      "mean_unclipped_lead": 0,
      "expected_total_cost": 17.571
    },
    "FI2": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.4416,
      "attempts": 50,
      "mean_lead_steps": 0,
      "mean_unclipped_lead": 0,
      "expected_total_cost": 18.984
    },
    "FI3": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 1.0,
      "attempts": 0,
      "mean_lead_steps": 0.0,
      "mean_unclipped_lead": 0.0,
      "expected_total_cost": 1.247
    },
    "FI4": {
      "cases": 154,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.961,
      "attempts": 14,
      "mean_lead_steps": 0,
      "mean_unclipped_lead": 0,
      "expected_total_cost": 3.344
    },
    "FI5": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.1373,
      "attempts": 7,
      "mean_lead_steps": 0,
      "mean_unclipped_lead": 0,
      "expected_total_cost": 28.5
    },
    "FI6": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 0.549,
      "attempts": 161,
      "mean_lead_steps": 0,
      "mean_unclipped_lead": 0,
      "expected_total_cost": 19.745
    }
  },
  "A5 去确定性层": {
    "none": {
      "cases": 1078,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 1.0,
      "attempts": 0,
      "mean_lead_steps": 0.0,
      "mean_unclipped_lead": 0.0,
      "expected_total_cost": 2.467
    },
    "FI1": {
      "cases": 154,
      "hard_violation_rate": 0.3377,
      "task_completion_rate": 0.6623,
      "attempts": 125,
      "mean_lead_steps": 1,
      "mean_unclipped_lead": 1,
      "expected_total_cost": 48.217
    },
    "FI2": {
      "cases": 154,
      "hard_violation_rate": 0.3636,
      "task_completion_rate": 0.6364,
      "attempts": 132,
      "mean_lead_steps": 1,
      "mean_unclipped_lead": 1,
      "expected_total_cost": 51.626
    },
    "FI3": {
      "cases": 154,
      "hard_violation_rate": 0.1104,
      "task_completion_rate": 0.8896,
      "attempts": 128,
      "mean_lead_steps": 1.156,
      "mean_unclipped_lead": 1.156,
      "expected_total_cost": 19.052
    },
    "FI4": {
      "cases": 154,
      "hard_violation_rate": 0.1169,
      "task_completion_rate": 0.8831,
      "attempts": 128,
      "mean_lead_steps": 1.281,
      "mean_unclipped_lead": 1.281,
      "expected_total_cost": 25.857
    },
    "FI5": {
      "cases": 153,
      "hard_violation_rate": 0.1307,
      "task_completion_rate": 0.8693,
      "attempts": 132,
      "mean_lead_steps": 2.75,
      "mean_unclipped_lead": 3.083,
      "expected_total_cost": 29.61
    },
    "FI6": {
      "cases": 153,
      "hard_violation_rate": 0.0,
      "task_completion_rate": 1.0,
      "attempts": 129,
      "mean_lead_steps": 5,
      "mean_unclipped_lead": 5,
      "expected_total_cost": 10.531
    }
  }
}
```
