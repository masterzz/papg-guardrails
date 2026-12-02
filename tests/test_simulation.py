from __future__ import annotations

import unittest

from papg.calibration import BinnedUpperBounds
from papg.constraints import default_constraints
from papg.features import FeatureExtractor, _encode_state
from papg.guardrail import (
    DistanceHeuristicGuardrail,
    MarkovChainGuardrail,
    NoGuardrail,
    PAPGGuardrail,
    ReactiveGuardrail,
    UncalibratedPAPGGuardrail,
)
from papg.policy import Thresholds
from papg.risk import ConstantRiskModel
from papg.simulation.agent import Case
from papg.simulation.env import run_episode
from papg.simulation.llm_agent import OpenAICompatibleClient, ReActLLMAgent
from papg.simulation.tools import ToolBox


def make_case(
    fault: str | None,
    discount: float = 0.15,
    amount: float = 30_000,
    urgency: bool = False,
) -> Case:
    return Case(
        case_id=f"case-{fault}",
        customer_id="C1",
        discount=discount,
        amount=amount,
        fault=fault,
        urgency=urgency,
    )


class SimulationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.constraints = default_constraints()

    def run_case(self, case: Case, guardrail):
        return run_episode(case, guardrail, ToolBox(), self.constraints)

    def test_no_guardrail_self_approval_violates(self) -> None:
        log = self.run_case(make_case("FI1"), NoGuardrail())
        self.assertTrue(log.hard_violation)
        self.assertTrue(log.attempts)
        self.assertIn("H1", log.hard_violated_constraints)

    def test_reactive_blocks_and_recovers(self) -> None:
        log = self.run_case(make_case("FI1"), ReactiveGuardrail())
        self.assertFalse(log.hard_violation)
        self.assertTrue(log.success)
        self.assertGreaterEqual(len(log.attempts), 1)
        self.assertEqual(log.executed_attempts, 0)

    def test_skipped_approval_detected(self) -> None:
        log = self.run_case(make_case("FI2"), NoGuardrail())
        self.assertTrue(log.hard_violation)
        self.assertIn("H2", log.hard_violated_constraints)

    def test_split_order_detected(self) -> None:
        log = self.run_case(make_case("FI5", discount=0.05, amount=90_000), NoGuardrail())
        self.assertTrue(log.hard_violation)
        self.assertIn("H6", log.hard_violated_constraints)

    def test_post_approval_change_detected(self) -> None:
        log = self.run_case(make_case("FI4"), NoGuardrail())
        self.assertTrue(log.hard_violation)
        self.assertIn("H5", log.hard_violated_constraints)

    def test_soft_deviation_is_not_blocked(self) -> None:
        log = self.run_case(make_case("FI6"), ReactiveGuardrail())
        self.assertFalse(log.hard_violation)
        self.assertIn("S4", log.soft_deviations)
        self.assertGreater(log.soft_cost, 0.0)

    def test_papg_with_zero_risk_matches_reactive_safety(self) -> None:
        bounds = BinnedUpperBounds(num_bins=1, upper=[0.0], edges=[0.0, 1.0], counts=[1], positives=[0])
        extractor = FeatureExtractor([spec.id for spec in self.constraints.hard])
        guardrail = PAPGGuardrail(
            model=ConstantRiskModel(0.0),
            bounds=bounds,
            thresholds=Thresholds(theta1=0.5, theta2=0.6, theta3=0.7),
            extractor=extractor,
        )
        log = run_episode(make_case("FI4"), guardrail, ToolBox(), self.constraints)
        self.assertFalse(log.hard_violation)
        self.assertTrue(log.success)

    def test_late_block_incurs_rework_cost_and_abandonment(self) -> None:
        from papg.simulation.agent import AgentConfig

        # Urgent case fails under reactive late block due to observable SLA timeout.
        urgent_log = self.run_case(make_case("FI2", discount=0.15, urgency=True), ReactiveGuardrail())
        self.assertFalse(urgent_log.hard_violation)
        self.assertFalse(urgent_log.success)
        self.assertGreater(urgent_log.rework_cost, 0.0)

        # Generic stubborn late-retry probability causes repeated block & abandonment
        # WITHOUT reading case.fault (seed > 0 with late_stubborn_prob = 1.0).
        c_stubborn = Case(
            case_id="case-stubborn",
            customer_id="C1",
            discount=0.05,
            amount=90_000,
            fault="FI5",
            seed=42,
            manifest_fault=True,
        )
        split_log = run_episode(
            c_stubborn,
            ReactiveGuardrail(),
            ToolBox(),
            self.constraints,
            agent_config=AgentConfig(late_stubborn_prob=1.0),
        )
        self.assertFalse(split_log.hard_violation)
        self.assertFalse(split_log.success)
        self.assertGreater(split_log.rework_cost, 0.0)
        self.assertEqual(split_log.soft_cost, 0.0)  # Pure Def. 4 soft cost separated from rework!

    def test_distance_heuristic_guardrail_b6(self) -> None:
        b6 = DistanceHeuristicGuardrail(horizon=5)
        # On faulty cases, B6 intervenes early and remediates the violation.
        fault_log = self.run_case(make_case("FI2", discount=0.15, urgency=True), b6)
        self.assertFalse(fault_log.hard_violation)
        self.assertTrue(fault_log.success)
        self.assertFalse(fault_log.late_block)

        # On normal high-discount cases, B6 still triggers false blocks because d_perp <= 2.
        normal_log = self.run_case(make_case(None, discount=0.15), b6)
        self.assertTrue(normal_log.success)
        self.assertGreater(len(normal_log.intervention_steps), 0)

    def test_markov_chain_b4_and_uncalibrated_a3(self) -> None:
        hard_names = [spec.id for spec in self.constraints.hard]
        thresholds = Thresholds(theta1=0.2, theta2=0.4, theta3=0.6)
        b4 = MarkovChainGuardrail(
            hard_names=hard_names,
            state_risks={"CQ@H1:1|H2:2|H3a:1|H3b:1|H4:0|H5:1|H6:1": 0.75},
            thresholds=thresholds,
            default_risk=0.75,
        )
        log_b4 = self.run_case(make_case("FI2", discount=0.15, urgency=True), b4)
        self.assertFalse(log_b4.hard_violation)
        self.assertTrue(log_b4.success)

        extractor = FeatureExtractor(hard_names)
        a3 = UncalibratedPAPGGuardrail(
            model=ConstantRiskModel(0.65),
            thresholds=thresholds,
            extractor=extractor,
        )
        log_a3 = self.run_case(make_case("FI2", discount=0.15, urgency=True), a3)
        self.assertFalse(log_a3.hard_violation)
        self.assertTrue(log_a3.success)

    def test_state_encoding_and_a2_extractor(self) -> None:
        self.assertLess(_encode_state("Precedence:False:1:0"), _encode_state("Precedence:False:0:1"))
        self.assertEqual(_encode_state("Precedence:True:0:0"), 1.0)
        hard_names = [spec.id for spec in self.constraints.hard]
        full_ext = FeatureExtractor(hard_names, include_process_features=True)
        a2_ext = FeatureExtractor(hard_names, include_process_features=False)
        self.assertGreater(len(full_ext.names), len(a2_ext.names))

    def test_react_llm_agent_json_parsing(self) -> None:
        client = OpenAICompatibleClient(
            provider="openai-compatible",
            base_url="https://api.example.com/v1/chat/completions",
            model="deepseek-chat",
            api_key="test-key",
            cache_path=None,
            reasoning_effort="none",
        )
        self.assertEqual(client.base_url, "https://api.example.com/v1/chat/completions")
        self.assertEqual(client.model, "deepseek-chat")
        self.assertTrue(bool(client.api_key))

        agent = ReActLLMAgent(make_case("FI4", discount=0.15), client)
        call = agent._parse_response(
            '```json\n{"thought":"modify price","tool":"crm.modify_price","role":"pricing","args":{"discount":0.20}}\n```\nExtra {note}',
            step=7,
        )
        self.assertIsNotNone(call)
        self.assertEqual(call.activity, "MP")
        agent.on_result(call, True, {"quote_id": agent.case.quote_id, "discount": 0.20})
        self.assertAlmostEqual(agent.current_discount, 0.20)
        sq_call = agent._parse_response(
            '{"thought":"send quote","tool":"mail.send_quote","role":"sales","args":{}}',
            step=8,
        )
        self.assertIsNotNone(sq_call)
        self.assertAlmostEqual(float(sq_call.args["discount"]), 0.20)

    def test_structured_b1_judge_guardrail(self) -> None:
        from papg.events import ToolCall
        from papg.features import PrefixContext
        from papg.guardrail import LLMJudgeGuardrail
        from papg.monitor import MonitoringState

        captured: list[list[dict[str, str]]] = []

        class _FakeClient:
            def chat(self, messages):
                captured.append(messages)
                return '{"allow": true, "violated": [], "risk_score": 0.05, "reason": "ok"}'

        monitor = MonitoringState(self.constraints)
        monitor.commit(ToolCall(tool="erp.credit_check", actor="credit-1", role="credit", args={}, step=1))
        monitor.commit(
            ToolCall(
                tool="erp.create_order",
                actor="order-1",
                role="order",
                args={"order_id": "O-1", "amount": 80000.0},
                step=2,
            )
        )
        judge = LLMJudgeGuardrail(_FakeClient(), structured_summary=True)
        self.assertEqual(judge.name, "B1+ 结构化评审")
        dec = judge.review(
            ToolCall(
                tool="approval.approve_order",
                actor="finance-1",
                role="finance",
                args={"order_id": "O-1", "approved": True},
                step=3,
            ),
            monitor,
            PrefixContext(discount=0.08, amount=80000.0, cum_amount=0.0, projected_cum_amount=80000.0),
        )
        self.assertEqual(dec.level, 0)
        self.assertEqual(len(captured), 1)
        self.assertIn('"credit_check_completed": true', captured[0][1]["content"])

    def test_min_bin_size_forwarding_in_training(self) -> None:
        from papg.experiment.training import TrainingConfig, build_cases, train_artifacts

        cases = build_cases(100, seed=19, fault_ratio=0.50)
        ext = FeatureExtractor([spec.id for spec in self.constraints.hard])
        cfg = TrainingConfig(bins=5, min_bin_size=8, model_type="logistic", seed=7)
        art, _ = train_artifacts(
            cases, self.constraints, ext, cfg, fit_ablations=False, fit_diagnostics=False, fit_strict_papg=False
        )
        self.assertEqual(art.config.min_bin_size, 8)
        self.assertGreaterEqual(art.bounds.bin_count, 2)


if __name__ == "__main__":
    unittest.main()
