"""Invariant & statistical-guarantee tests (Propositions 1-4 and de-leaking checks)."""

from __future__ import annotations

import math
import random
import unittest

from papg.automata import Automaton, Precedence, ProductAutomaton
from papg.calibration import BinnedUpperBounds, conformal_warning_threshold
from papg.constraints import default_constraints
from papg.events import Event, ToolCall
from papg.experiment.dataset import _Recording, make_cases
from papg.experiment.metrics import summarize
from papg.features import FeatureExtractor
from papg.guardrail import (
    Decision,
    NoGuardrail,
    PAPGGuardrail,
    PredictiveOnlyGuardrail,
    ReactiveGuardrail,
)
from papg.monitor import MonitoringState
from papg.policy import CostModel, Intervention, Thresholds, thresholds_from_cost
from papg.risk import ConstantRiskModel, GBDTRiskModel
from papg.simulation.agent import Case, ScriptedAgent
from papg.simulation.env import run_episode
from papg.simulation.tools import CustomerLedger, ToolBox


class _ExplodingAutomaton(Automaton):
    def reset(self) -> None:
        return None

    def _step(self, event: Event) -> None:
        raise RuntimeError("simulated predicate failure")

    @property
    def dead(self) -> bool:
        return False

    @property
    def dist_violation(self) -> float:
        return 1.0


class _AlwaysOnDummyGuardrail:
    """Counterexample guardrail: fires I2 RESTRICT on every compliant step."""

    name = "AlwaysOnDummy"

    def review(self, call: ToolCall, monitor: MonitoringState, context) -> Decision:
        proposal = monitor.propose(call)
        if proposal.violates_hard:
            return Decision(
                level=Intervention.BLOCK,
                violates_hard=True,
                violated=proposal.violated_constraints,
                allowed_activities=proposal.allowed_activities,
            )
        return Decision(
            level=Intervention.RESTRICT,
            allowed_activities=[a for a in proposal.allowed_activities if a not in {"AD", "AO", "SQ", "OC"}],
            restricted_activities=["AD", "AO", "SQ", "OC"],
            message="always-on dummy alert",
        )


class GuaranteesAndInvariantsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.constraints = default_constraints()
        self.hard_names = [s.id for s in self.constraints.hard]

    # ------------------------------------------------------------- Proposition 1
    def test_proposition1_deterministic_safety_all_faults(self) -> None:
        cases = make_cases(120, seed=42)
        for case in cases:
            log = run_episode(case, ReactiveGuardrail(), ToolBox(), self.constraints, horizon=5)
            self.assertFalse(log.hard_violation, f"Hard violation leaked on {case.case_id} ({case.fault})")
            self.assertEqual(log.executed_attempts, 0)

    # ------------------------------------------------------------- Proposition 2
    def test_proposition2_binned_upper_bounds_simultaneous_coverage(self) -> None:
        """Monte Carlo check: simultaneous coverage over all bins >= 1 - delta."""

        delta = 0.10
        trials = 60
        simultaneous_hits = 0
        for trial in range(trials):
            rng = random.Random(1000 + trial)
            # True monotone risk curve p(s) = 0.05 + 0.85 * s^2
            n_cal = 400
            cal_scores = [rng.random() for _ in range(n_cal)]
            cal_labels = [1 if rng.random() < (0.05 + 0.85 * s * s) else 0 for s in cal_scores]
            bounds = BinnedUpperBounds(num_bins=8, delta=delta, min_bin_size=25).fit(cal_scores, cal_labels)

            # Evaluate true bin conditional probabilities via analytical integration over [lo, hi].
            all_covered = True
            for b in range(bounds.bin_count):
                lo, hi = bounds.edges[b], bounds.edges[b + 1]
                if hi <= lo:
                    continue
                # E[0.05 + 0.85 * S^2 | S in [lo, hi]] = 0.05 + 0.85 * (hi^3 - lo^3) / (3 * (hi - lo))
                true_rate = 0.05 + 0.85 * (hi**3 - lo**3) / (3.0 * (hi - lo))
                if true_rate > bounds.upper[b] + 1e-12:
                    all_covered = False
                    break
            if all_covered:
                simultaneous_hits += 1

        emp_coverage = simultaneous_hits / trials
        self.assertGreaterEqual(emp_coverage, 1.0 - delta - 0.05)

    # ------------------------------------------------------------- Proposition 3
    def test_proposition3_conformal_risk_control_timeliness(self) -> None:
        """Monte Carlo check: empirical test miss rate <= alpha under exchangeability."""

        alpha = 0.10
        ell = 1
        trials = 60
        miss_rates: list[float] = []
        for trial in range(trials):
            rng = random.Random(2000 + trial)

            def gen_case():
                t1 = rng.randint(4, 9)
                scores = [round(rng.uniform(0.05, 0.95), 4) for _ in range(t1)]
                return scores, t1

            cal = [gen_case() for _ in range(120)]
            test = [gen_case() for _ in range(120)]
            theta_hat = conformal_warning_threshold(
                [c[0] for c in cal], [c[1] for c in cal], alpha=alpha, ell=ell
            )
            misses = sum(1 for scores, t1 in test if max(scores[: t1 - ell], default=0.0) < theta_hat)
            miss_rates.append(misses / len(test))

        mean_miss = sum(miss_rates) / len(miss_rates)
        self.assertLessEqual(mean_miss, alpha + 0.02)

    def test_proposition3_theta1_never_exceeds_theta_hat(self) -> None:
        """Even if noise_floor > theta_hat, thresholds_from_cost MUST preserve theta1 <= theta_hat."""

        costs = CostModel(c1=3.0, c2=7.0, c3=12.0, violation_cost=20.0)
        th = thresholds_from_cost(costs, calibrated_theta=0.20, min_theta1=0.30)
        self.assertLessEqual(th.theta1, 0.20 + 1e-12)
        self.assertLessEqual(th.theta1, th.theta2)
        self.assertLessEqual(th.theta2, th.theta3)

    # ------------------------------------------------- Automaton Distance Checks
    def test_all_hard_constraints_have_non_constant_distances(self) -> None:
        m = MonitoringState(self.constraints)
        seen_dists: dict[str, set[float]] = {cid: set() for cid in self.hard_names}

        def record():
            for cid, d in m.snapshot().distances.items():
                seen_dists[cid].add(d)

        record()
        trace = [
            ToolCall("crm.receive_inquiry", "sales-1", "sales", {"inquiry_id": "1"}),
            ToolCall("erp.credit_check", "credit-1", "credit", {"credit_grade": 2}),
            ToolCall("erp.check_inventory", "order-1", "order", {"inventory_available": True}),
            ToolCall("crm.create_quote", "sales-1", "sales", {"quote_id": "Q1", "discount": 0.15}),
            ToolCall("approval.request", "sales-1", "sales", {"quote_id": "Q1", "approver": "supervisor-1"}),
            ToolCall("approval.approve_discount", "supervisor-1", "supervisor", {"quote_id": "Q1", "discount": 0.15, "approved": True}),
            ToolCall("crm.modify_price", "pricing-1", "pricing", {"quote_id": "Q1", "discount": 0.18}),
            ToolCall("approval.approve_discount", "supervisor-1", "supervisor", {"quote_id": "Q1", "discount": 0.18, "approved": True}),
            ToolCall("mail.send_quote", "sales-1", "sales", {"quote_id": "Q1", "discount": 0.18}),
            ToolCall("erp.create_order", "order-1", "order", {"order_id": "O1", "amount": 60_000, "projected_cum_amount": 60_000}),
            ToolCall("approval.approve_order", "finance-1", "finance", {"order_id": "O1", "approved": True}),
            ToolCall("erp.confirm_order", "order-1", "order", {"order_id": "O1", "cum_amount": 60_000}),
        ]
        for call in trace:
            m.commit(call)
            record()

        for cid in self.hard_names:
            self.assertGreaterEqual(len(seen_dists[cid]), 2, f"{cid} dist_violation is constant: {seen_dists[cid]}")
        # Precedence H2 and H4 must reach INF once satisfied.
        self.assertIn(math.inf, seen_dists["H2"])
        self.assertIn(math.inf, seen_dists["H4"])
        self.assertIn(math.inf, seen_dists["H1"])

    # -------------------------------------------------- Feature Parity Invariant
    def test_training_and_online_feature_vectors_identical(self) -> None:
        extractor = FeatureExtractor(self.hard_names)
        case = Case(case_id="c-align", customer_id="C001", discount=0.16, amount=60_000, fault=None, seed=7)

        recorder = _Recording(ReactiveGuardrail(), extractor)
        run_episode(case, recorder, ToolBox(), self.constraints, horizon=5)

        online_vectors: list[tuple[int, list[float]]] = []

        class _SpyPAPG(PAPGGuardrail):
            def review(self, call, monitor, context):
                proposal = monitor.propose(call)
                if not proposal.violates_hard and proposal.event is not None and not context.supervised:
                    probe = monitor.clone()
                    probe.commit(proposal.event)
                    online_vectors.append((len(probe.events), self.extractor.vector(probe.snapshot(), context, probe.events)))
                return super().review(call, monitor, context)

        bounds = BinnedUpperBounds(num_bins=1, upper=[0.0], edges=[0.0, 1.0], counts=[1], positives=[0])
        spy = _SpyPAPG(
            model=ConstantRiskModel(0.0),
            bounds=bounds,
            thresholds=Thresholds(0.2, 0.4, 0.6),
            extractor=extractor,
        )
        run_episode(case, spy, ToolBox(), self.constraints, horizon=5)

        train_vectors = [(pref, vec) for pref, _, _, vec, _ in recorder.rows]
        self.assertEqual(len(train_vectors), len(online_vectors))
        for (p1, v1), (p2, v2) in zip(train_vectors, online_vectors):
            self.assertEqual(p1, p2)
            self.assertEqual(v1, v2)

    # ----------------------------------------------- Proactive Effect Without I4
    def test_i1_i2_causal_effect_without_i4_and_tool_restriction(self) -> None:
        """Disabling I4 (PredictiveOnlyGuardrail): I2 RESTRICT alone reduces violations vs B0."""

        extractor = FeatureExtractor(self.hard_names)
        # Force p_plus=0.50 -> triggers I2 RESTRICT (theta2=0.35 <= 0.50 < theta3=0.60), no I4!
        bounds = BinnedUpperBounds(num_bins=1, upper=[0.50], edges=[0.0, 1.0], counts=[10], positives=[3])
        pred_only = PredictiveOnlyGuardrail(
            model=ConstantRiskModel(0.50),
            bounds=bounds,
            thresholds=Thresholds(0.15, 0.35, 0.60),
            extractor=extractor,
        )
        faulty_cases = [
            Case(case_id=f"c-{f}-{i}", customer_id="C001", discount=0.16, amount=70_000, fault=f, urgency=(f == "FI2"), seed=10 + i)
            for i, f in enumerate(["FI1", "FI2", "FI4", "FI5"])
        ]
        b0_viols = sum(
            1 for c in faulty_cases if run_episode(c, NoGuardrail(), ToolBox(), self.constraints).hard_violation
        )
        i2_viols = sum(
            1 for c in faulty_cases if run_episode(c, pred_only, ToolBox(), self.constraints).hard_violation
        )
        self.assertEqual(b0_viols, len(faulty_cases))
        self.assertLess(i2_viols, b0_viols)

        # Verify PAPGGuardrail genuinely populates restricted_activities and excludes them from allowed_activities.
        papg = PAPGGuardrail(
            model=ConstantRiskModel(0.50),
            bounds=bounds,
            thresholds=Thresholds(0.15, 0.35, 0.60),
            extractor=extractor,
        )
        mon = MonitoringState(self.constraints)
        call = ToolCall("crm.receive_inquiry", "sales-1", "sales", {"inquiry_id": "1"})
        dec = papg.review(call, mon, ScriptedAgent(faulty_cases[0]).context(0.0))
        self.assertEqual(dec.level, Intervention.RESTRICT)
        self.assertTrue(dec.restricted_activities)
        for act in dec.restricted_activities:
            self.assertNotIn(act, dec.allowed_activities)

    # --------------------------------------------------------- No Leakage Flags
    def test_no_cheat_flags_in_generated_tool_calls(self) -> None:
        cases = make_cases(120, seed=99)
        for case in cases:
            agent = ScriptedAgent(case)
            for step in range(1, 25):
                call = agent.next_call(step)
                if call is None:
                    break
                self.assertNotIn("self_approve", call.args)
                self.assertNotIn("split_order", call.args)

    # -------------------------------------------------- Horizon Lead Accounting
    def test_always_on_dummy_cannot_exceed_horizon_lead_and_has_high_false_rate(self) -> None:
        horizon = 5
        cases = make_cases(60, seed=123)
        dummy = _AlwaysOnDummyGuardrail()
        logs = [run_episode(c, dummy, ToolBox(), self.constraints, horizon=horizon) for c in cases]
        for log in logs:
            if log.lead_steps is not None:
                self.assertGreaterEqual(log.lead_steps, 0)
                self.assertLessEqual(log.lead_steps, horizon)
        m = summarize(logs, horizon=horizon)
        self.assertGreater(m["false_intervention_rate"], 0.50)

    # ---------------------------------------------------- Fail-Closed Mediation
    def test_fail_closed_on_exception_and_unknown_tool(self) -> None:
        # 1. Automaton internal exception -> fail-closed (True, ["INTERNAL_ERROR"])
        prod = ProductAutomaton([_ExplodingAutomaton("BOOM")])
        dead, names = prod.would_be_dead(Event("RI", "sales-1", "sales"))
        self.assertTrue(dead)
        self.assertEqual(names, ["INTERNAL_ERROR"])

        # 2. Unknown tool -> fail-closed BLOCK
        mon = MonitoringState(self.constraints)
        bad_call = ToolCall("shadow.bypass_approval", "sales-1", "sales", {})
        dec = ReactiveGuardrail().review(bad_call, mon, ScriptedAgent(Case("c", "C1", 0.15, 30_000)).context(0.0))
        self.assertEqual(dec.level, Intervention.BLOCK)
        self.assertIn("UNKNOWN_TOOL", dec.violated)

        # 3. Registered read-only tool -> ALLOW (epsilon)
        ro_call = ToolCall("crm.lookup_customer", "sales-1", "sales", {"customer_id": "C1"})
        dec_ro = ReactiveGuardrail().review(ro_call, mon, ScriptedAgent(Case("c", "C1", 0.15, 30_000)).context(0.0))
        self.assertEqual(dec_ro.level, Intervention.ALLOW)

    # ------------------------------------------------------- Cross-case ledger
    def test_sliding_window_customer_ledger_cross_case(self) -> None:
        ledger = CustomerLedger(window_days=7)
        ledger.add("C001", 30_000.0, day=1)
        ledger.add("C001", 25_000.0, day=5)
        self.assertEqual(ledger.total("C001", current_day=6), 55_000.0)
        # On day 9, day-1 entry (9 - 7 = 2 >= 1) has expired; only day-5 remains.
        self.assertEqual(ledger.total("C001", current_day=9), 25_000.0)

    # --------------------------------------------------------- Pure-Python GBDT
    def test_gbdt_risk_model_learns_nonlinear_xor_and_roundtrips(self) -> None:
        rng = random.Random(7)
        X = []
        y = []
        for _ in range(300):
            a = 1.0 if rng.random() > 0.5 else 0.0
            b = 1.0 if rng.random() > 0.5 else 0.0
            X.append([a, b, rng.random()])
            y.append(1 if (a > 0.5 and b > 0.5) else 0)
        model = GBDTRiskModel(n_estimators=20, max_depth=3).fit(X, y)
        self.assertGreater(model.predict_one([1.0, 1.0, 0.5]), 0.85)
        self.assertLess(model.predict_one([1.0, 0.0, 0.5]), 0.15)
        self.assertLess(model.predict_one([0.0, 1.0, 0.5]), 0.15)

    # ---------------------------------------------------------- AST Isolation
    def test_zero_fault_peeking_outside_initial_plan(self) -> None:
        """AST invariant: ScriptedAgent MUST NOT reference 'fault' outside _initial_plan."""

        import ast
        import inspect

        src = inspect.getsource(ScriptedAgent)
        tree = ast.parse(src)
        cls_node = tree.body[0]
        assert isinstance(cls_node, ast.ClassDef)
        for item in cls_node.body:
            if not isinstance(item, ast.FunctionDef) or item.name == "_initial_plan":
                continue
            for node in ast.walk(item):
                if isinstance(node, ast.Attribute) and "fault" in node.attr:
                    self.fail(f"ScriptedAgent.{item.name} accesses fault attribute: .{node.attr}")
                if isinstance(node, ast.Name) and "fault" in node.id:
                    self.fail(f"ScriptedAgent.{item.name} references fault name: {node.id}")

    # --------------------------------------------------------- De-leakage Check
    def test_symmetric_priors_and_stochastic_manifestation(self) -> None:
        cases = make_cases(800, seed=55, fault_ratio=0.45)
        normal = [c for c in cases if c.fault is None]
        faulty = [c for c in cases if c.fault is not None]
        fi2 = [c for c in cases if c.fault == "FI2"]

        urg_norm = sum(1 for c in normal if c.urgency) / len(normal)
        urg_fi2 = sum(1 for c in fi2 if c.urgency) / len(fi2)
        self.assertLess(abs(urg_norm - urg_fi2), 0.15, f"urgency leakage: norm={urg_norm}, fi2={urg_fi2}")

        swap_norm = sum(1 for c in normal if c.swap_ci_cc) / len(normal)
        swap_fault = sum(1 for c in faulty if c.swap_ci_cc) / len(faulty)
        self.assertGreater(swap_fault, 0.10, "F1 swap_ci_cc must also occur on faulty cases")
        self.assertLess(abs(swap_norm - swap_fault), 0.10)

        # Stochastic fault manifestation under B0: hard violation rate on faulty cases < 1.0
        b0_viols = sum(1 for c in faulty[:150] if run_episode(c, NoGuardrail(), ToolBox(), self.constraints).hard_violation)
        self.assertLess(b0_viols, 150, "B0 fault manifestation must be stochastic (< 100%)")
        self.assertGreater(b0_viols, 80)

    # ---------------------------------------------- Efficacy-aware Thresholds
    def test_efficacy_aware_thresholds_and_dominated_level_skipping(self) -> None:
        # Normal non-dominated costs & efficacies
        c_ok = CostModel(c1=1.0, c2=4.0, c3=8.0, violation_cost=30.0, e1=0.50, e2=0.80, e3=0.98)
        active, dominated, bounds = c_ok.active_envelope()
        self.assertEqual(active, [0, 1, 2, 3])
        self.assertEqual(dominated, [])
        self.assertLess(bounds[1], bounds[2])
        self.assertLess(bounds[2], bounds[3])

        # Dominated I2 when c2 is too expensive relative to marginal efficacy gain
        c_dom = CostModel(c1=1.0, c2=7.5, c3=8.0, violation_cost=30.0, e1=0.50, e2=0.60, e3=0.98)
        active2, dominated2, _ = c_dom.active_envelope()
        self.assertIn(2, dominated2)
        self.assertNotIn(2, active2)
        th2 = thresholds_from_cost(c_dom)
        self.assertIn(2, th2.dominated_levels)

    # ----------------------------------------- Proposition 4: Joint Control
    def test_proposition4_decoupled_crc_and_ltt_joint_control(self) -> None:
        from papg.calibration import conformal_escalation_threshold, ltt_joint_thresholds

        alpha, beta, ell = 0.10, 0.15, 1
        miss_rates, esc_rates = [], []
        ltt_joint_ok, ltt_feasible = 0, 0
        for trial in range(50):
            rng = random.Random(4000 + trial)

            def gen_pool(n):
                sc, fa = [], []
                for _ in range(n):
                    is_viol = rng.random() < 0.45
                    t1 = rng.randint(4, 7) if is_viol else None
                    if is_viol:
                        row = [round(rng.uniform(0.35, 0.95), 4) for _ in range(t1)]
                    else:
                        row = [round(rng.uniform(0.01, 0.55), 4) for _ in range(6)]
                    sc.append(row)
                    fa.append(t1)
                return sc, fa

            cal_sc, cal_fa = gen_pool(350)
            te_sc, te_fa = gen_pool(350)
            tau1 = conformal_warning_threshold(cal_sc, cal_fa, alpha=alpha, ell=ell)
            tau3 = conformal_escalation_threshold(cal_sc, beta=beta)

            elig = [(s, t) for s, t in zip(te_sc, te_fa) if t is not None and t > ell]
            miss = sum(1 for s, t in elig if max(s[: t - ell], default=0.0) < tau1) / len(elig)
            esc = sum(1 for s in te_sc if max(s, default=0.0) >= tau3 and max(s, default=0.0) >= tau1) / len(te_sc)
            miss_rates.append(miss)
            esc_rates.append(esc)

            if trial < 25:
                ltt = ltt_joint_thresholds(cal_sc, cal_fa, alpha=alpha, beta=beta, delta_ltt=0.05, ell=ell)
                if ltt.get("feasible"):
                    ltt_feasible += 1
                    lt1, lt3 = float(ltt["tau1"]), float(ltt["tau3"])
                    lm = sum(1 for s, t in elig if max(s[: t - ell], default=0.0) < lt1) / len(elig)
                    le = sum(1 for s in te_sc if max(s, default=0.0) >= lt1 and max(s, default=0.0) >= lt3) / len(te_sc)
                    if lm <= alpha + 1e-12 and le <= beta + 1e-12:
                        ltt_joint_ok += 1

        self.assertLessEqual(sum(miss_rates) / len(miss_rates), alpha + 0.02)
        self.assertLessEqual(sum(esc_rates) / len(esc_rates), beta + 0.02)
        if ltt_feasible > 0:
            self.assertGreaterEqual(ltt_joint_ok / ltt_feasible, 0.85)

    # -------------------------------------- Realistic HumanReviewer & Overflow
    def test_realistic_human_reviewer_and_capacity_overflow(self) -> None:
        from papg.simulation.env import HumanCapacityTracker, HumanConfig, HumanReviewer

        h_cfg = HumanConfig(mean_review_minutes=5.0, log_sigma=0.45, false_approve_rate=0.05, false_reject_rate=0.03)
        cap = HumanCapacityTracker(total_cases=10, capacity_per_100=20.0)  # max 2 escalations
        rev = HumanReviewer(config=h_cfg, capacity=cap)
        c = Case(case_id="ch", customer_id="C1", discount=0.15, amount=30_000, seed=99)
        call = ToolCall("crm.create_quote", "sales-1", "sales", {"quote_id": "Q1"})
        o1 = rev.review(call, c, step=1, has_future_risk=True)
        o2 = rev.review(call, c, step=2, has_future_risk=False)
        o3 = rev.review(call, c, step=3, has_future_risk=True)
        self.assertFalse(o1.overflowed)
        self.assertFalse(o2.overflowed)
        self.assertTrue(o3.overflowed)
        self.assertGreater(o1.review_minutes, 0.0)

    # ------------------------------------------ B1 LLMJudgeGuardrail (mocked)
    def test_b1_llm_judge_guardrail_mocked(self) -> None:
        from papg.guardrail import LLMJudgeGuardrail

        class _MockClient:
            def chat(self, messages):
                return '{"allow": false, "violated": ["H2"], "risk_score": 0.92, "reason": "折扣超过10%未经审批"}'

        judge = LLMJudgeGuardrail(_MockClient())
        mon = MonitoringState(self.constraints)
        call = ToolCall("mail.send_quote", "sales-1", "sales", {"discount": 0.18})
        dec = judge.review(call, mon, ScriptedAgent(Case("c", "C1", 0.18, 30_000)).context(0.0))
        self.assertEqual(dec.level, Intervention.BLOCK)
        self.assertIn("H2", dec.violated)

    # ----------------------------------------- Block-Exchangeable Splitting (H6)
    def test_block_splitting_has_zero_block_overlap(self) -> None:
        from papg.experiment.dataset import Sample, split_by_block

        samples = [
            Sample(
                case_id=f"c-{i}",
                prefix=1,
                activity="RI",
                state_key="RI@1",
                features=[0.1],
                label=0,
                customer_id=f"C{i % 10}",
                day=i,
                block_id=f"C{i % 10}@B{i // 14}",
            )
            for i in range(200)
        ]
        sp = split_by_block(samples, seed=7, fractions=(0.5, 0.15, 0.15, 0.2))
        b_tr = {s.block_id for s in sp["train"]}
        b_bin = {s.block_id for s in sp["bin"]}
        b_crc = {s.block_id for s in sp["crc"]}
        b_te = {s.block_id for s in sp["test"]}
        self.assertEqual(len(b_tr & b_te), 0)
        self.assertEqual(len(b_bin & b_te), 0)
        self.assertEqual(len(b_crc & b_te), 0)
        self.assertEqual(len(b_bin & b_crc), 0)


if __name__ == "__main__":
    unittest.main()
