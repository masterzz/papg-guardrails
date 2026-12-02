# Real Enterprise Event Log Benchmark: BPIC2017 (pure_sod)

- Source log: `BPI_Challenge_2017.xes.gz` | Total cases: **31,509** | Adverse cases: **387** (1.2%)
- Parameters: h=5, ℓ=1, α=0.1, β=0.15, δ=0.05, B=10 | Wall-clock: 244.5s

## Protocol 1: Exchangeable Held-Out Split

- Split cases: train=12,603 (prefixes used=20,000), D_bin=4,726, D_crc=4,727 (m_cal=49), D_test=9,453

| Scorer | Test AUC↑ | Raw / PAVA ECE↓ | Bin Cov (Prop 2) | CRC Miss (≤0.10) | CRC Esc (≤0.15) | LTT Joint (Prop 4B) | Alerts/100↓ | Precision↑ | Mean Lead↑ | ACI Miss (Drift) |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| PAPG (GBDT) | 0.8754 | 0.0013 / 0.0027 | 10/10 (1.000) | 0.0811 ✓ | 0.1458 ✓ | infeasible (0/38) | 223.9 | 0.019 | 5.71 | — |
| A3 Raw GBDT (Uncalibrated) | 0.8754 | 0.0013 / 0.0027 | 10/10 (1.000) | 0.5405 ✗ | 0.0526 ✓ | — | 12.4 | 0.138 | 4.00 | — |
| B7 Conformal-PPM (Shoush & Dumas) | 0.8754 | 0.0013 / 0.0027 | 10/10 (1.000) | 0.1081 ✗ | 0.4642 ✗ | — | 168.5 | 0.023 | 5.12 | — |
| PAPG (Logistic) | 0.8534 | 0.0023 / 0.0023 | 10/10 (1.000) | 0.0631 ✓ | 0.1476 ✓ | infeasible (0/40) | 263.8 | 0.015 | 6.56 | — |
| PAPG-NoProcess (A2) | 0.8728 | 0.0013 / 0.0029 | 10/10 (1.000) | 0.0541 ✓ | 0.1478 ✓ | infeasible (0/40) | 328.4 | 0.014 | 6.95 | — |
| B4 Markov + GL | 0.8087 | 0.0006 / 0.0021 | 10/10 (1.000) | 0.0721 ✓ | 0.1187 ✓ | infeasible (0/22) | 139.8 | 0.016 | 5.16 | — |
| B6 Heuristic + GL | 0.6116 | 0.1811 / 0.0022 | 11/11 (1.000) | 0.0811 ✓ | 0.1502 ✗ | infeasible (0/77) | 540.7 | 0.005 | 6.02 | — |

### 100-Split Empirical Guarantee Distribution (PAPG GBDT, pool=18,906 real cases)

- Prop 2 (Bin Upper Bounds, out-of-D_bin RB η_b): all-bins simultaneous coverage = **1.0000**, mean single-bin coverage = **1.0000** (target ≥ 0.95; finite 1-prefix D_test check = 0.9800 / 0.9980)
- Prop 3 (CRC Miss Rate): mean = **0.0867 ± 0.0448**, [p05, p50, p95] = `[0.0098, 0.0818, 0.1619]` (target ≤ 0.10)
- Prop 4A (Decoupled CRC Escalation): mean = **0.1496 ± 0.0066**, [p05, p50, p95] = `[0.1403, 0.1484, 0.161]` (target ≤ 0.15)
- Prop 4B (LTT Joint Control, 50 splits): feasible = **0.0600**, joint satisfied = **1.0** (target ≥ 0.95)

## Protocol 2: Strict Chronological Split (Real Temporal Drift + Online ACI)

- Split cases: train=12,603 (prefixes used=20,000), D_bin=4,726, D_crc=4,727 (m_cal=42), D_test=9,453
- Time spans: train `2016-01..2016-06`, D_bin `2016-06..2016-07`, D_crc `2016-07..2016-09`, D_test `2016-09..2016-12`

| Scorer | Test AUC↑ | Raw / PAVA ECE↓ | Bin Cov (Prop 2) | CRC Miss (≤0.10) | CRC Esc (≤0.15) | LTT Joint (Prop 4B) | Alerts/100↓ | Precision↑ | Mean Lead↑ | ACI Miss (Drift) |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| PAPG (GBDT) | 0.8832 | 0.0010 / 0.0007 | 10/10 (1.000) | 0.0206 ✓ | 0.1497 ✓ | infeasible (0/41) | 311.5 | 0.013 | 5.81 | 0.0825 |
| A3 Raw GBDT (Uncalibrated) | 0.8832 | 0.0010 / 0.0007 | 10/10 (1.000) | 0.5979 ✗ | 0.0190 ✓ | — | 5.1 | 0.261 | 3.21 | — |
| B7 Conformal-PPM (Shoush & Dumas) | 0.8832 | 0.0010 / 0.0007 | 10/10 (1.000) | 0.1856 ✗ | 0.3607 ✗ | — | 163.2 | 0.020 | 5.25 | — |
| PAPG (Logistic) | 0.8697 | 0.0025 / 0.0003 | 10/10 (1.000) | 0.0722 ✓ | 0.1396 ✓ | infeasible (0/42) | 249.6 | 0.015 | 7.17 | 0.0825 |
| PAPG-NoProcess (A2) | 0.8728 | 0.0014 / 0.0007 | 10/10 (1.000) | 0.0309 ✓ | 0.1454 ✓ | infeasible (0/40) | 340.3 | 0.012 | 5.78 | 0.1031 |
| B4 Markov + GL | 0.7877 | 0.0017 / 0.0012 | 10/10 (1.000) | 0.0928 ✓ | 0.1173 ✓ | infeasible (0/25) | 158.1 | 0.012 | 4.41 | 0.0928 |
| B6 Heuristic + GL | 0.5772 | 0.1809 / 0.0009 | 11/11 (1.000) | 0.2268 ✗ | 0.1828 ✗ | infeasible (0/71) | 537.9 | 0.003 | 4.65 | 0.1031 |
