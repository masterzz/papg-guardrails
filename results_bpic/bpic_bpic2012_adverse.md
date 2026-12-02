# Real Enterprise Event Log Benchmark: BPIC2012 (adverse)

- Source log: `BPI_Challenge_2012.xes.gz` | Total cases: **13,087** | Adverse cases: **3,609** (27.6%)
- Parameters: h=5, ℓ=1, α=0.1, β=0.15, δ=0.05, B=10 | Wall-clock: 162.29s

## Protocol 1: Exchangeable Held-Out Split

- Split cases: train=5,234 (prefixes used=8,000), D_bin=1,963, D_crc=1,963 (m_cal=537), D_test=3,927

| Scorer | Test AUC↑ | Raw / PAVA ECE↓ | Bin Cov (Prop 2) | CRC Miss (≤0.10) | CRC Esc (≤0.15) | LTT Joint (Prop 4B) | Alerts/100↓ | Precision↑ | Mean Lead↑ | ACI Miss (Drift) |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| PAPG (GBDT) | 0.7970 | 0.0050 / 0.0659 | 11/11 (1.000) | 0.1124 ✗ | 0.1492 ✓ | m=0.000, e=0.000 ✓ | 432.3 | 0.228 | 11.37 | — |
| A3 Raw GBDT (Uncalibrated) | 0.7970 | 0.0050 / 0.0659 | 11/11 (1.000) | 0.0346 ✓ | 0.5544 ✗ | — | 586.9 | 0.193 | 13.39 | — |
| B7 Conformal-PPM (Shoush & Dumas) | 0.7970 | 0.0050 / 0.0659 | 11/11 (1.000) | 0.1470 ✗ | 0.4461 ✗ | — | 314.9 | 0.268 | 9.83 | — |
| PAPG (Logistic) | 0.7828 | 0.0116 / 0.0707 | 11/11 (1.000) | 0.1067 ✗ | 0.1426 ✓ | m=0.001, e=0.000 ✓ | 362.6 | 0.248 | 10.99 | — |
| PAPG-NoProcess (A2) | 0.7963 | 0.0064 / 0.0646 | 11/11 (1.000) | 0.1049 ✗ | 0.1477 ✓ | m=0.000, e=0.001 ✓ | 438.2 | 0.228 | 11.31 | — |
| B4 Markov + GL | 0.7797 | 0.0016 / 0.0693 | 11/11 (1.000) | 0.0833 ✓ | 0.0968 ✓ | m=0.000, e=0.007 ✓ | 302.9 | 0.266 | 11.64 | — |
| B6 Heuristic + GL | 0.6831 | 0.1228 / 0.0739 | 10/10 (1.000) | 0.1105 ✗ | 0.1541 ✗ | m=0.000, e=0.000 ✓ | 668.7 | 0.166 | 11.30 | — |

### 100-Split Empirical Guarantee Distribution (PAPG GBDT, pool=7,853 real cases)

- Prop 2 (Bin Upper Bounds, out-of-D_bin RB η_b): all-bins simultaneous coverage = **1.0000**, mean single-bin coverage = **1.0000** (target ≥ 0.95; finite 1-prefix D_test check = 0.9300 / 0.9936)
- Prop 3 (CRC Miss Rate): mean = **0.1003 ± 0.0149**, [p05, p50, p95] = `[0.0768, 0.1007, 0.1237]` (target ≤ 0.10)
- Prop 4A (Decoupled CRC Escalation): mean = **0.1478 ± 0.0093**, [p05, p50, p95] = `[0.1327, 0.1485, 0.1609]` (target ≤ 0.15)
- Prop 4B (LTT Joint Control, 50 splits): feasible = **1.0000**, joint satisfied = **1.0** (target ≥ 0.95)

## Protocol 2: Strict Chronological Split (Real Temporal Drift + Online ACI)

- Split cases: train=5,234 (prefixes used=8,000), D_bin=1,963, D_crc=1,963 (m_cal=591), D_test=3,927
- Time spans: train `2011-10..2011-11`, D_bin `2011-11..2011-12`, D_crc `2011-12..2012-01`, D_test `2012-01..2012-02`

| Scorer | Test AUC↑ | Raw / PAVA ECE↓ | Bin Cov (Prop 2) | CRC Miss (≤0.10) | CRC Esc (≤0.15) | LTT Joint (Prop 4B) | Alerts/100↓ | Precision↑ | Mean Lead↑ | ACI Miss (Drift) |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| PAPG (GBDT) | 0.7757 | 0.0124 / 0.0585 | 11/11 (1.000) | 0.1346 ✗ | 0.1080 ✓ | m=0.004, e=0.000 ✓ | 367.1 | 0.205 | 10.13 | 0.0999 |
| A3 Raw GBDT (Uncalibrated) | 0.7757 | 0.0124 / 0.0585 | 11/11 (1.000) | 0.0022 ✓ | 0.5735 ✗ | — | 624.5 | 0.158 | 12.81 | — |
| B7 Conformal-PPM (Shoush & Dumas) | 0.7757 | 0.0124 / 0.0585 | 11/11 (1.000) | 0.1878 ✗ | 0.4609 ✗ | — | 256.6 | 0.245 | 8.86 | — |
| PAPG (Logistic) | 0.7541 | 0.0187 / 0.0581 | 11/11 (1.000) | 0.1292 ✗ | 0.1179 ✓ | m=0.000, e=0.000 ✓ | 266.7 | 0.233 | 9.62 | 0.0999 |
| PAPG-NoProcess (A2) | 0.7747 | 0.0123 / 0.0625 | 11/11 (1.000) | 0.1379 ✗ | 0.1070 ✓ | m=0.000, e=0.000 ✓ | 354.1 | 0.210 | 9.92 | 0.0988 |
| B4 Markov + GL | 0.7522 | 0.0159 / 0.0683 | 11/11 (1.000) | 0.0945 ✓ | 0.0807 ✓ | m=0.000, e=0.008 ✓ | 291.9 | 0.216 | 10.74 | 0.0977 |
| B6 Heuristic + GL | 0.6574 | 0.1223 / 0.0756 | 10/10 (1.000) | 0.1422 ✗ | 0.1187 ✓ | m=0.000, e=0.000 ✓ | 633.0 | 0.142 | 10.14 | 0.0988 |
