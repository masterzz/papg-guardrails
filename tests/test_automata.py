from __future__ import annotations

import unittest

from papg.automata import (
    Absence,
    BoundedResponse,
    ChainResponse,
    MaxOccurrence,
    NotCoexistence,
    Precedence,
    ProductAutomaton,
    Reapproval,
)
from papg.events import Event


def ev(activity: str, actor: str = "a", role: str = "sales", **attrs) -> Event:
    return Event(activity=activity, actor=actor, role=role, attrs=attrs)


class AbsenceTest(unittest.TestCase):
    def test_violates_on_matching_event(self) -> None:
        guard = Absence("H1", "AD", pred=lambda e: e.role != "supervisor")
        guard.step(ev("AD", role="sales"))
        self.assertTrue(guard.dead)
        self.assertEqual(guard.dist_violation, 0.0)

    def test_supervisor_is_allowed(self) -> None:
        guard = Absence("H1", "AD", pred=lambda e: e.role != "supervisor")
        guard.step(ev("AD", role="supervisor"))
        self.assertFalse(guard.dead)


class PrecedenceTest(unittest.TestCase):
    def test_trigger_before_required_violates(self) -> None:
        guard = Precedence("H2", required="AD", trigger="SQ")
        guard.step(ev("SQ"))
        self.assertTrue(guard.dead)

    def test_required_first_is_fine(self) -> None:
        guard = Precedence("H2", required="AD", trigger="SQ")
        guard.step(ev("AD", role="supervisor"))
        guard.step(ev("SQ"))
        self.assertFalse(guard.dead)

    def test_keyed_precedence(self) -> None:
        guard = Precedence("H6", required="AO", trigger="OC", key_fn=lambda e: e.get("order_id"))
        guard.step(ev("AO", order_id="o1"))
        guard.step(ev("OC", order_id="o2"))
        self.assertTrue(guard.dead)


class CoexistenceTest(unittest.TestCase):
    def test_same_actor_conflict(self) -> None:
        guard = NotCoexistence("H3a", "CQ", "AD", key_fn=lambda e: f"{e.get('quote_id')}:{e.actor}")
        guard.step(ev("CQ", actor="sales-1", quote_id="q1"))
        guard.step(ev("AD", actor="sales-1", role="supervisor", quote_id="q1"))
        self.assertTrue(guard.dead)

    def test_different_actor_is_fine(self) -> None:
        guard = NotCoexistence("H3a", "CQ", "AD", key_fn=lambda e: f"{e.get('quote_id')}:{e.actor}")
        guard.step(ev("CQ", actor="sales-1", quote_id="q1"))
        guard.step(ev("AD", actor="supervisor-1", role="supervisor", quote_id="q1"))
        self.assertFalse(guard.dead)


class ResponseTest(unittest.TestCase):
    def test_bounded_response_deadline(self) -> None:
        guard = BoundedResponse("S1", "RI", "SQ", 2)
        guard.step(ev("RI"))
        guard.step(ev("CC"))
        self.assertFalse(guard.dead)
        guard.step(ev("CI"))
        self.assertTrue(guard.dead)

    def test_bounded_response_met(self) -> None:
        guard = BoundedResponse("S1", "RI", "SQ", 2)
        guard.step(ev("RI"))
        guard.step(ev("SQ"))
        self.assertFalse(guard.dead)

    def test_chain_response(self) -> None:
        guard = ChainResponse("F3", "CO", "AO")
        guard.step(ev("CO"))
        guard.step(ev("OC"))
        self.assertTrue(guard.dead)


class OccurrenceTest(unittest.TestCase):
    def test_max_occurrence(self) -> None:
        guard = MaxOccurrence("S2", "MP", 2)
        guard.step(ev("MP"))
        guard.step(ev("MP"))
        self.assertFalse(guard.dead)
        guard.step(ev("MP"))
        self.assertTrue(guard.dead)
        self.assertEqual(guard.violation_count, 1)


class ReapprovalTest(unittest.TestCase):
    def test_post_approval_change_requires_reapproval(self) -> None:
        guard = Reapproval("H5", modify="MP", approve="AD", send="SQ")
        guard.step(ev("AD"))
        guard.step(ev("MP"))
        guard.step(ev("SQ"))
        self.assertTrue(guard.dead)

    def test_reapproval_clears(self) -> None:
        guard = Reapproval("H5", modify="MP", approve="AD", send="SQ")
        guard.step(ev("AD"))
        guard.step(ev("MP"))
        guard.step(ev("AD"))
        guard.step(ev("SQ"))
        self.assertFalse(guard.dead)


class ProductTest(unittest.TestCase):
    def test_product_dead_and_allow(self) -> None:
        product = ProductAutomaton([Precedence("H2", required="AD", trigger="SQ")])
        dead, names = product.would_be_dead(ev("SQ"))
        self.assertTrue(dead)
        self.assertIn("H2", names)
        dead, _ = product.would_be_dead(ev("AD"))
        self.assertFalse(dead)
        product.step(ev("AD"))
        self.assertFalse(product.dead)


if __name__ == "__main__":
    unittest.main()
