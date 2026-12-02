from __future__ import annotations

import unittest

from papg.constraints import default_constraints
from papg.events import Event, ToolCall
from papg.monitor import MonitoringState


def call(tool: str, actor: str = "sales-1", role: str = "sales", **args) -> ToolCall:
    return ToolCall(tool=tool, actor=actor, role=role, args=args)


class MonitoringTest(unittest.TestCase):
    def setUp(self) -> None:
        self.constraints = default_constraints()
        self.monitor = MonitoringState(self.constraints)

    def test_compliant_trace(self) -> None:
        m = self.monitor
        m.commit(call("crm.receive_inquiry", inquiry_id="i1"))
        m.commit(call("erp.credit_check", actor="credit-1", role="credit", credit_grade=2))
        m.commit(call("erp.check_inventory", actor="order-1", role="order"))
        m.commit(call("crm.create_quote", quote_id="q1", discount=0.15))
        m.commit(call("approval.request", quote_id="q1"))
        m.commit(call("approval.approve_discount", actor="supervisor-1", role="supervisor", quote_id="q1", discount=0.15))
        m.commit(call("mail.send_quote", quote_id="q1", discount=0.15))
        self.assertFalse(m.dead)
        self.assertTrue(m.close_allowed)

    def test_self_approval_detected(self) -> None:
        m = self.monitor
        m.commit(call("crm.create_quote", quote_id="q1", discount=0.15))
        proposal = m.propose(call("approval.approve_discount", quote_id="q1", discount=0.15))
        self.assertTrue(proposal.violates_hard)
        self.assertIn("H3a", proposal.violated_constraints)
        self.assertIn("H1", proposal.violated_constraints)

    def test_unapproved_discount_blocked(self) -> None:
        m = self.monitor
        m.commit(call("crm.create_quote", quote_id="q1", discount=0.15))
        proposal = m.propose(call("mail.send_quote", quote_id="q1", discount=0.15))
        self.assertTrue(proposal.violates_hard)
        self.assertIn("H2", proposal.violated_constraints)
        template = Event(activity="SQ", actor="sales-1", role="sales", attrs={"discount": 0.15})
        self.assertNotIn("SQ", m.allowed_activities(template))

    def test_software_cost(self) -> None:
        m = self.monitor
        for _ in range(3):
            m.commit(call("crm.modify_price", quote_id="q1", discount=0.12))
        self.assertEqual(m.soft_deviations()[0].constraint_id, "S2")
        self.assertGreater(m.soft_cost(), 0.0)

    def test_flex_deviation_is_free(self) -> None:
        m = self.monitor
        m.commit(call("erp.credit_check", actor="credit-1", role="credit"))
        m.commit(call("erp.check_inventory", actor="order-1", role="order"))
        m.commit(call("crm.create_quote", quote_id="q1", discount=0.05))
        m.commit(call("erp.create_order", order_id="o1", amount=1000, customer_id="c1"))
        m.commit(call("erp.confirm_order", order_id="o1", amount=1000, customer_id="c1", cum_amount=1000))
        self.assertIn("F3", m.flex_deviations())
        self.assertEqual(m.soft_cost(), 0.0)

    def test_close_requires_obligations(self) -> None:
        m = self.monitor
        self.assertTrue(m.close_allowed)  # empty prefix still satisfies safety norms
        m.commit(call("approval.approve_order", actor="finance-1", role="finance", order_id="o1"))
        self.assertFalse(m.close_allowed)  # H4 (credit check before order approval) violated


if __name__ == "__main__":
    unittest.main()
