"""Unit tests for cross-backbone transfer helpers, O(n log n) CRC, and BPIC real-log module."""

from __future__ import annotations

import gzip
import random
import tempfile
import unittest
from pathlib import Path

from papg.calibration import (
    BinnedUpperBounds,
    conformal_escalation_threshold,
    conformal_warning_threshold,
    ltt_joint_thresholds,
)
from papg.experiment.bpic import (
    RealCase,
    RealEvent,
    RealLogFeatureBuilder,
    RealPrefixSample,
    _shoush_dumas_singleton_threshold,
    load_bpic_xes,
    run_bpic_benchmark,
)
from papg.policy import CostModel, Intervention, Policy, thresholds_from_cost
from papg.simulation.llm_agent import OpenAICompatibleClient


class ExtensionTests(unittest.TestCase):
    def test_merge_system_folds_leading_system_into_user(self) -> None:
        msgs = [
            {"role": "system", "content": "SYS_RULES"},
            {"role": "user", "content": "STEP_1"},
        ]
        folded = OpenAICompatibleClient._fold_system_messages(msgs)
        self.assertEqual(len(folded), 1)
        self.assertEqual(folded[0]["role"], "user")
        self.assertIn("SYS_RULES", folded[0]["content"])
        self.assertIn("STEP_1", folded[0]["content"])

    def test_bisect_crc_matches_bruteforce_reference(self) -> None:
        rng = random.Random(123)
        scores = [[round(rng.random(), 3) for _ in range(rng.randint(3, 10))] for _ in range(120)]
        attempts = [rng.randint(2, len(s)) if rng.random() < 0.4 else None for s in scores]

        for alpha in (0.05, 0.10, 0.20):
            got = conformal_warning_threshold(scores, attempts, alpha=alpha, ell=1)
            elig = [s[: t - 1] for s, t in zip(scores, attempts) if t is not None and t > 1]
            maxima = [max(s, default=0.0) for s in elig]
            ref = 0.0
            for th in sorted(set(maxima) | {0.0, 1.0}):
                loss = sum(1.0 for mx in maxima if mx < th)
                if (loss + 1.0) / (len(elig) + 1.0) <= alpha + 1e-12:
                    ref = th
            self.assertAlmostEqual(got, ref, places=12)

        for beta in (0.10, 0.15, 0.25):
            got = conformal_escalation_threshold(scores, beta=beta)
            maxima = [max(s, default=0.0) for s in scores]
            ref = 1.0 + 1e-6
            for t3 in sorted({0.0, 1.0 + 1e-6} | {min(1.0 + 1e-6, mx + 1e-9) for mx in maxima}):
                esc = sum(1.0 for mx in maxima if mx >= t3)
                if (esc + 1.0) / (len(scores) + 1.0) <= beta + 1e-12:
                    ref = min(1.0 + 1e-6, t3)
                    break
            self.assertAlmostEqual(got, ref, places=12)

    def test_binned_upper_bounds_edges_strictly_independent_of_dbin(self) -> None:
        rng = random.Random(99)
        train_scores = [rng.random() for _ in range(1000)]
        # Two completely different D_bin draws of identical fixed length n_cal=120
        dbin_a = [0.01] * 120
        labels_a = [0] * 120
        dbin_b = [0.99] * 120
        labels_b = [1] * 120
        b_a = BinnedUpperBounds(num_bins=10, delta=0.05, min_bin_size=15).fit(
            dbin_a, labels_a, edge_scores=train_scores
        )
        b_b = BinnedUpperBounds(num_bins=10, delta=0.05, min_bin_size=15).fit(
            dbin_b, labels_b, edge_scores=train_scores
        )
        self.assertEqual(b_a.edges, b_b.edges)
        self.assertEqual(b_a.bin_count, b_b.bin_count)
        # Empty bins must conservatively receive p+ = 1.0
        self.assertEqual(b_a.upper[-1], 1.0)
        self.assertEqual(b_b.upper[0], 1.0)

    def test_cost_model_prunes_nonmonotonic_strictly_dominated_level(self) -> None:
        # Real-world MiniMax-like regime: e1=0.95 > e2=0.50 with c1=1 < c2=4
        cm = CostModel(c1=1.0, c2=4.0, c3=8.0, violation_cost=30.0, e1=0.95, e2=0.50, e3=0.98)
        active, dominated, boundaries = cm.active_envelope()
        self.assertEqual(active, [0, 1, 3])
        self.assertEqual(dominated, [2])
        self.assertGreater(boundaries[3], 1.0)
        th = thresholds_from_cost(cm, calibrated_theta=0.15, use_score_gate=True)
        self.assertEqual(th.dominated_levels, (2,))
        pol = Policy(th, costs=cm)
        # Even at high calibrated expected risk eta=0.90, strictly dominated I2 is never selected
        self.assertEqual(pol.decide(0.95, p_expected=0.90, score=0.90), Intervention.REMIND)
        # Also when costs=None fallback uses dominated_levels
        pol_fallback = Policy(th, costs=None)
        self.assertEqual(pol_fallback.decide(0.95, p_expected=0.90, score=0.90), Intervention.REMIND)

        # Edge case: e1=1.0 dominates both I2 and I3
        cm_top = CostModel(c1=1.0, c2=4.0, c3=8.0, violation_cost=30.0, e1=1.0, e2=0.90, e3=0.98)
        active_top, dom_top, _ = cm_top.active_envelope()
        self.assertEqual(active_top, [0, 1])
        self.assertEqual(dom_top, [2, 3])

        # Edge case: weak I1 (e1=0.05) convexly dominated by I2 (e2=0.85)
        cm_weak1 = CostModel(c1=1.0, c2=4.0, c3=8.0, violation_cost=30.0, e1=0.05, e2=0.85, e3=0.98)
        active_w1, dom_w1, _ = cm_weak1.active_envelope()
        self.assertEqual(active_w1, [0, 2, 3])
        self.assertEqual(dom_w1, [1])

    def test_ltt_preserves_exact_float_for_discrete_ties(self) -> None:
        # Discrete scorer with mass at 1/3 = 0.3333333333...; rounding to 6 decimals would round DOWN,
        # whereas 2/3 = 0.6666666667... would round UP to 0.666667 and falsely miss every tied case!
        tied = 2.0 / 3.0
        scores = [[tied, tied, tied] for _ in range(200)]
        attempts = [3 if i < 80 else None for i in range(200)]
        res = ltt_joint_thresholds(scores, attempts, alpha=0.10, beta=0.15, delta_ltt=0.05, ell=1)
        self.assertTrue(res["feasible"])
        self.assertLessEqual(float(res["tau1"]), tied)

    def test_bpic_feature_builder_and_end_to_end_pipeline(self) -> None:
        # Construct a tiny synthetic gzipped XES file matching BPIC 2017 schema
        lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<log xes.version="1.0">']
        rng = random.Random(7)
        for i in range(160):
            month = "2016-01" if i < 110 else "2016-09"
            adverse = (i % 3 == 0)
            lines.append("  <trace>")
            lines.append(f'    <string key="concept:name" value="C{i}"/>')
            lines.append(f'    <float key="RequestedAmount" value="{10000 + (i % 5) * 5000}"/>')
            lines.append('    <string key="ApplicationType" value="New credit"/>')
            lines.append('    <string key="LoanGoal" value="Car"/>')
            seq = ["A_Create Application", "A_Concept", "A_Accepted", "O_Create Offer", "O_Sent (mail and online)"]
            if adverse:
                seq += ["W_Call after offers", "A_Incomplete", "W_Call incomplete files", "A_Denied"]
            else:
                seq += ["O_Returned", "W_Validate application", "O_Accepted", "A_Pending"]
            for step_idx, act in enumerate(seq):
                ts = f"{month}-{(i % 20) + 1:02d}T{10 + step_idx:02d}:00:00.000Z"
                res = "User_10" if step_idx % 2 == 0 else "User_20"
                lines.append("    <event>")
                lines.append(f'      <string key="concept:name" value="{act}"/>')
                lines.append('      <string key="lifecycle:transition" value="complete"/>')
                lines.append(f'      <string key="org:resource" value="{res}"/>')
                lines.append(f'      <date key="time:timestamp" value="{ts}"/>')
                lines.append("    </event>")
            lines.append("  </trace>")
        lines.append("</log>")

        with tempfile.TemporaryDirectory() as tmp:
            xes_gz = Path(tmp) / "tiny_bpic2017.xes.gz"
            with gzip.open(xes_gz, "wb") as fh:
                fh.write("\n".join(lines).encode("utf-8"))
            rep = run_bpic_benchmark(
                xes_gz,
                dataset_name="bpic2017",
                target_mode="adverse",
                alpha=0.15,
                beta=0.20,
                bins=4,
                min_bin_size=8,
                n_resplits=5,
                seed=42,
            )
            self.assertEqual(rep["total_cases"], 160)
            self.assertIn("PAPG (GBDT)", rep["exchangeable"]["scorers"])
            self.assertIn("B7 Conformal-PPM (Shoush & Dumas)", rep["exchangeable"]["scorers"])
            self.assertIn("B4 Markov + GL", rep["exchangeable"]["scorers"])
            self.assertIn("aci_online", rep["chronological"]["scorers"]["PAPG (GBDT)"])

    def test_shoush_dumas_mondrian_singleton_threshold(self) -> None:
        # Negative prefixes uniformly distributed on [0.01, 0.50], positives on [0.60, 0.99]
        neg_cases = [[RealPrefixSample(f"N{i}", 1, [0.0], 0, "S", i / 200.0)] for i in range(1, 101)]
        pos_cases = [[RealPrefixSample(f"P{i}", 1, [0.0], 1, "S", 0.60 + i * 0.0038)] for i in range(1, 101)]
        tau = _shoush_dumas_singleton_threshold(
            neg_cases + pos_cases, lambda r: r.heuristic_score, alpha=0.10, cost_theta=0.05, seed=7
        )
        # 90% quantile of negatives (~0.455) and 1 - 90% nonconf of positives (~0.642) -> singleton {1} requires >= ~0.64
        self.assertGreater(tau, 0.45)
        self.assertLess(tau, 0.70)

    def test_bpic_pure_sod_excludes_business_denials(self) -> None:
        # Trace 0: A_Denied only (must NOT trigger pure_sod)
        # Trace 1: same non-system user creates offer & validates (MUST trigger pure_sod)
        # Trace 2: User_1 system actor creates & validates (must NOT trigger pure_sod)
        traces = [
            ("T0", [("O_Create Offer", "User_10"), ("A_Denied", "User_20")]),
            ("T1", [("O_Create Offer", "User_10"), ("O_Returned", "User_20"), ("W_Validate application", "User_10")]),
            ("T2", [("O_Create Offer", "User_1"), ("W_Validate application", "User_1")]),
        ]
        lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<log xes.version="1.0">']
        for cid, evs in traces:
            lines.append("  <trace>")
            lines.append(f'    <string key="concept:name" value="{cid}"/>')
            lines.append('    <float key="RequestedAmount" value="15000"/>')
            for idx, (act, res) in enumerate(evs):
                lines.append("    <event>")
                lines.append(f'      <string key="concept:name" value="{act}"/>')
                lines.append('      <string key="lifecycle:transition" value="complete"/>')
                lines.append(f'      <string key="org:resource" value="{res}"/>')
                lines.append(f'      <date key="time:timestamp" value="2016-05-01T{10 + idx:02d}:00:00.000Z"/>')
                lines.append("    </event>")
            lines.append("  </trace>")
        lines.append("</log>")
        with tempfile.TemporaryDirectory() as tmp:
            xes_p = Path(tmp) / "sod_test.xes"
            xes_p.write_text("\n".join(lines), encoding="utf-8")
            parsed = load_bpic_xes(xes_p, dataset_name="bpic2017", target_mode="pure_sod")
            by_id = {c.case_id: c for c in parsed}
            self.assertIsNone(by_id["T0"].first_adverse_step)
            self.assertEqual(by_id["T1"].first_adverse_step, 3)
            self.assertEqual(by_id["T1"].adverse_reason, "SOD_CONFLICT")
            self.assertIsNone(by_id["T2"].first_adverse_step)


if __name__ == "__main__":
    unittest.main()
