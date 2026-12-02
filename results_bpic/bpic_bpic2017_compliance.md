# Real Enterprise Event Log Benchmark: BPIC2017 (compliance)

- Source log: `BPI_Challenge_2017.xes.gz` | Total cases: **31,509** | Adverse cases: **4,246** (13.5%)
- Parameters: h=5, ℓ=1, α=0.1, β=0.15, δ=0.05, B=10 | Wall-clock: 188.33s

## Protocol 1: Exchangeable Held-Out Split

- Split cases: train=12,603 (prefixes used=8,000), D_bin=4,726, D_crc=4,727 (m_cal=614), D_test=9,453

| Scorer | Test AUC↑ | Raw / PAVA ECE↓ | Bin Cov (Prop 2) | CRC Miss (≤0.10) | CRC Esc (≤0.15) | LTT Joint (Prop 4B) | Alerts/100↓ | Precision↑ | Mean Lead↑ | ACI Miss (Drift) |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| PAPG (GBDT) | 0.8101 | 0.0056 / 0.0101 | 11/11 (1.000) | 0.0987 ✓ | 0.1498 ✓ | m=0.000, e=0.000 ✓ | 180.7 | 0.149 | 3.95 | — |
| A3 Raw GBDT (Uncalibrated) | 0.8101 | 0.0056 / 0.0101 | 11/11 (1.000) | 0.0290 ✓ | 0.9188 ✗ | — | 389.8 | 0.118 | 5.30 | — |
| B7 Conformal-PPM (Shoush & Dumas) | 0.8101 | 0.0056 / 0.0101 | 11/11 (1.000) | 0.1113 ✗ | 0.6726 ✗ | — | 164.7 | 0.152 | 3.87 | — |
| PAPG (Logistic) | 0.8013 | 0.0124 / 0.0083 | 11/11 (1.000) | 0.0948 ✓ | 0.1430 ✓ | m=0.000, e=0.000 ✓ | 134.4 | 0.159 | 3.60 | — |
| PAPG-NoProcess (A2) | 0.8106 | 0.0049 / 0.0100 | 11/11 (1.000) | 0.0980 ✓ | 0.1487 ✓ | m=0.002, e=0.001 ✓ | 183.5 | 0.151 | 3.90 | — |
| B4 Markov + GL | 0.7973 | 0.0016 / 0.0089 | 10/10 (1.000) | 0.0635 ✓ | 0.0410 ✓ | m=0.000, e=0.007 ✓ | 73.9 | 0.163 | 2.56 | — |
| B6 Heuristic + GL | 0.6550 | 0.1386 / 0.0090 | 11/11 (1.000) | 0.0995 ✓ | 0.1504 ✗ | m=0.000, e=0.000 ✓ | 347.9 | 0.063 | 4.77 | — |

### 100-Split Empirical Guarantee Distribution (PAPG GBDT, pool=18,906 real cases)

- Prop 2 (Bin Upper Bounds, out-of-D_bin RB η_b): all-bins simultaneous coverage = **0.9900**, mean single-bin coverage = **0.9991** (target ≥ 0.95; finite 1-prefix D_test check = 0.9100 / 0.9918)
- Prop 3 (CRC Miss Rate): mean = **0.0979 ± 0.0147**, [p05, p50, p95] = `[0.0751, 0.0976, 0.12]` (target ≤ 0.10)
- Prop 4A (Decoupled CRC Escalation): mean = **0.1498 ± 0.0076**, [p05, p50, p95] = `[0.1371, 0.1499, 0.161]` (target ≤ 0.15)
- Prop 4B (LTT Joint Control, 50 splits): feasible = **1.0000**, joint satisfied = **1.0** (target ≥ 0.95)

## Protocol 2: Strict Chronological Split (Real Temporal Drift + Online ACI)

- Split cases: train=12,603 (prefixes used=8,000), D_bin=4,726, D_crc=4,727 (m_cal=581), D_test=9,453
- Time spans: train `2016-01..2016-06`, D_bin `2016-06..2016-07`, D_crc `2016-07..2016-09`, D_test `2016-09..2016-12`

| Scorer | Test AUC↑ | Raw / PAVA ECE↓ | Bin Cov (Prop 2) | CRC Miss (≤0.10) | CRC Esc (≤0.15) | LTT Joint (Prop 4B) | Alerts/100↓ | Precision↑ | Mean Lead↑ | ACI Miss (Drift) |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| PAPG (GBDT) | 0.8035 | 0.0057 / 0.0040 | 10/11 (0.909) | 0.0806 ✓ | 0.1722 ✗ | m=0.001, e=0.000 ✓ | 272.5 | 0.138 | 5.38 | 0.1015 |
| A3 Raw GBDT (Uncalibrated) | 0.8035 | 0.0057 / 0.0040 | 10/11 (0.909) | 0.0470 ✓ | 0.9090 ✗ | — | 379.9 | 0.122 | 6.04 | — |
| B7 Conformal-PPM (Shoush & Dumas) | 0.8035 | 0.0057 / 0.0040 | 10/11 (0.909) | 0.1709 ✗ | 0.6406 ✗ | — | 154.4 | 0.168 | 4.52 | — |
| PAPG (Logistic) | 0.7922 | 0.0099 / 0.0072 | 10/11 (0.909) | 0.1164 ✗ | 0.1386 ✓ | m=0.004, e=0.000 ✓ | 121.7 | 0.169 | 3.56 | 0.1000 |
| PAPG-NoProcess (A2) | 0.8072 | 0.0052 / 0.0033 | 11/11 (1.000) | 0.0746 ✓ | 0.1609 ✗ | m=0.003, e=0.000 ✓ | 283.7 | 0.139 | 5.22 | 0.1000 |
| B4 Markov + GL | 0.7877 | 0.0031 / 0.0069 | 11/11 (1.000) | 0.0545 ✓ | 0.1698 ✗ | m=0.054, e=0.008 ✓ | 116.6 | 0.162 | 3.61 | 0.1000 |
| B6 Heuristic + GL | 0.6560 | 0.1351 / 0.0066 | 11/11 (1.000) | 0.1216 ✗ | 0.1821 ✗ | m=0.000, e=0.000 ✓ | 328.5 | 0.068 | 4.91 | 0.1000 |
