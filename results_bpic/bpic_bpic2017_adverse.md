# Real Enterprise Event Log Benchmark: BPIC2017 (adverse)

- Source log: `BPI_Challenge_2017.xes.gz` | Total cases: **31,509** | Adverse cases: **14,183** (45.0%)
- Parameters: h=5, ℓ=1, α=0.1, β=0.15, δ=0.05, B=10 | Wall-clock: 188.18s

## Protocol 1: Exchangeable Held-Out Split

- Split cases: train=12,603 (prefixes used=8,000), D_bin=4,726, D_crc=4,727 (m_cal=2,122), D_test=9,453

| Scorer | Test AUC↑ | Raw / PAVA ECE↓ | Bin Cov (Prop 2) | CRC Miss (≤0.10) | CRC Esc (≤0.15) | LTT Joint (Prop 4B) | Alerts/100↓ | Precision↑ | Mean Lead↑ | ACI Miss (Drift) |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| PAPG (GBDT) | 0.7875 | 0.0089 / 0.0624 | 11/11 (1.000) | 0.1179 ✗ | 0.1421 ✓ | m=0.000, e=0.000 ✓ | 347.1 | 0.351 | 5.41 | — |
| A3 Raw GBDT (Uncalibrated) | 0.7875 | 0.0089 / 0.0624 | 11/11 (1.000) | 0.0000 ✓ | 1.0000 ✗ | — | 917.7 | 0.239 | 7.51 | — |
| B7 Conformal-PPM (Shoush & Dumas) | 0.7875 | 0.0089 / 0.0624 | 11/11 (1.000) | 0.2796 ✗ | 0.6562 ✗ | — | 200.8 | 0.399 | 4.66 | — |
| PAPG (Logistic) | 0.7867 | 0.0081 / 0.0628 | 11/11 (1.000) | 0.1157 ✗ | 0.1401 ✓ | m=0.001, e=0.001 ✓ | 297.6 | 0.364 | 5.14 | — |
| PAPG-NoProcess (A2) | 0.7875 | 0.0066 / 0.0623 | 11/11 (1.000) | 0.1183 ✗ | 0.1376 ✓ | m=0.001, e=0.000 ✓ | 349.1 | 0.350 | 5.54 | — |
| B4 Markov + GL | 0.7765 | 0.0031 / 0.0604 | 10/10 (1.000) | 0.0113 ✓ | 0.1118 ✓ | m=0.011, e=0.069 ✓ | 106.4 | 0.376 | 2.92 | — |
| B6 Heuristic + GL | 0.6420 | 0.0772 / 0.0764 | 11/11 (1.000) | 0.1025 ✗ | 0.1569 ✗ | m=0.000, e=0.000 ✓ | 546.1 | 0.228 | 4.56 | — |

### 100-Split Empirical Guarantee Distribution (PAPG GBDT, pool=18,906 real cases)

- Prop 2 (Bin Upper Bounds, out-of-D_bin RB η_b): all-bins simultaneous coverage = **0.9800**, mean single-bin coverage = **0.9982** (target ≥ 0.95; finite 1-prefix D_test check = 0.8900 / 0.9882)
- Prop 3 (CRC Miss Rate): mean = **0.0986 ± 0.0077**, [p05, p50, p95] = `[0.0846, 0.0987, 0.1088]` (target ≤ 0.10)
- Prop 4A (Decoupled CRC Escalation): mean = **0.1489 ± 0.0069**, [p05, p50, p95] = `[0.137, 0.1501, 0.1586]` (target ≤ 0.15)
- Prop 4B (LTT Joint Control, 50 splits): feasible = **1.0000**, joint satisfied = **1.0** (target ≥ 0.95)

## Protocol 2: Strict Chronological Split (Real Temporal Drift + Online ACI)

- Split cases: train=12,603 (prefixes used=8,000), D_bin=4,726, D_crc=4,727 (m_cal=2,113), D_test=9,453
- Time spans: train `2016-01..2016-06`, D_bin `2016-06..2016-07`, D_crc `2016-07..2016-09`, D_test `2016-09..2016-12`

| Scorer | Test AUC↑ | Raw / PAVA ECE↓ | Bin Cov (Prop 2) | CRC Miss (≤0.10) | CRC Esc (≤0.15) | LTT Joint (Prop 4B) | Alerts/100↓ | Precision↑ | Mean Lead↑ | ACI Miss (Drift) |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| PAPG (GBDT) | 0.7798 | 0.0075 / 0.0559 | 11/11 (1.000) | 0.1070 ✗ | 0.1294 ✓ | m=0.001, e=0.000 ✓ | 238.5 | 0.371 | 4.52 | 0.1011 |
| A3 Raw GBDT (Uncalibrated) | 0.7798 | 0.0075 / 0.0559 | 11/11 (1.000) | 0.0000 ✓ | 1.0000 ✗ | — | 920.6 | 0.239 | 7.47 | — |
| B7 Conformal-PPM (Shoush & Dumas) | 0.7798 | 0.0075 / 0.0559 | 11/11 (1.000) | 0.1730 ✗ | 0.7776 ✗ | — | 195.1 | 0.385 | 4.24 | — |
| PAPG (Logistic) | 0.7788 | 0.0095 / 0.0573 | 11/11 (1.000) | 0.1094 ✗ | 0.1109 ✓ | m=0.001, e=0.000 ✓ | 232.3 | 0.370 | 4.25 | 0.1009 |
| PAPG-NoProcess (A2) | 0.7809 | 0.0073 / 0.0556 | 11/11 (1.000) | 0.0976 ✓ | 0.1329 ✓ | m=0.002, e=0.000 ✓ | 219.7 | 0.377 | 4.29 | 0.1002 |
| B4 Markov + GL | 0.7684 | 0.0101 / 0.0603 | 10/10 (1.000) | 0.0124 ✓ | 0.1110 ✓ | m=0.012, e=0.000 ✓ | 106.7 | 0.371 | 2.91 | 0.0962 |
| B6 Heuristic + GL | 0.6334 | 0.0806 / 0.0708 | 11/11 (1.000) | 0.1000 ✓ | 0.1809 ✗ | m=0.001, e=0.002 ✓ | 550.9 | 0.225 | 4.55 | 0.1009 |
