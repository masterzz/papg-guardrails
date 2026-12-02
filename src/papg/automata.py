"""Deterministic constraint automata (paper, Sect. 4.2 and Table 2).

Each Declare template used in the paper is implemented as a small deterministic
automaton with an explicit state.  The paper notes that template automata have
only a handful of states, so compiling the general LTLf -> DFA construction is
not necessary for the reference implementation; the semantics below follow
Table 2 literally.

Every automaton exposes

    dead             -> the constraint is permanently violated
    dist_violation   -> d_perp(q): minimum number of further events that would
                        make the constraint permanently violated (inf if never)
    dist_accept      -> d_top(q): minimum number of events needed to discharge
                        the remaining obligations
    status_code      -> 0 = top, 1 = temporarily satisfied, 2 = temporarily
                        violated, 3 = bottom (RV-LTL, Sect. 3.1)

Safety templates keep status 1 (temporarily satisfied) until a violation makes
them 3 (bottom); obligation templates report 2 while an obligation is open.
"""

from __future__ import annotations

import copy
import math
from abc import ABC, abstractmethod
from typing import Callable, Mapping

from .events import Event

INF = math.inf

Predicate = Callable[[Event], bool]


class Automaton(ABC):
    """Base class for a deterministic constraint automaton."""

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def reset(self) -> None: ...

    @abstractmethod
    def _step(self, event: Event) -> None: ...

    def step(self, event: Event) -> None:
        if not self.dead:
            self._step(event)

    @property
    @abstractmethod
    def dead(self) -> bool: ...

    @property
    def accepts(self) -> bool:
        return not self.dead

    @property
    @abstractmethod
    def dist_violation(self) -> float: ...

    @property
    def dist_accept(self) -> float:
        return 0.0

    @property
    def status_code(self) -> int:
        return 3 if self.dead else 1

    @property
    def violation_count(self) -> int:
        """Number of violating activations (v_s in Definition 4)."""

        return 1 if self.dead else 0

    @property
    def state_id(self) -> str:
        return f"{type(self).__name__}:{self._state_key()}"

    def _state_key(self) -> str:  # pragma: no cover - overridden where useful
        return ""

    def clone(self) -> "Automaton":
        return copy.deepcopy(self)

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"<{type(self).__name__} {self.name} dead={self.dead}>"


class Absence(Automaton):
    """absence(a): a must never occur (optionally restricted by a predicate)."""

    def __init__(
        self,
        name: str,
        activity: str,
        pred: Predicate | None = None,
        activate_activity: str | None = None,
        activate_pred: Predicate | None = None,
        resolve_activity: str | None = None,
        resolve_pred: Predicate | None = None,
    ) -> None:
        super().__init__(name)
        self.activity = activity
        self.pred = pred
        self.activate_activity = activate_activity
        self.activate_pred = activate_pred
        self.resolve_activity = resolve_activity
        self.resolve_pred = resolve_pred
        self.reset()

    def reset(self) -> None:
        self._dead = False
        self._active = False
        self._resolved = False

    @property
    def dead(self) -> bool:
        return self._dead

    def _step(self, event: Event) -> None:
        if self.resolve_activity and event.activity == self.resolve_activity:
            if self.resolve_pred is None or self.resolve_pred(event):
                self._resolved = True
                self._active = False
        if self.activate_activity and event.activity == self.activate_activity:
            if self.activate_pred is None or self.activate_pred(event):
                if not self._resolved:
                    self._active = True
        if event.activity != self.activity:
            return
        if self.pred is None or self.pred(event):
            self._dead = True

    @property
    def dist_violation(self) -> float:
        if self.dead:
            return 0.0
        if self.activate_activity is None:
            return 1.0
        if self._resolved:
            return INF
        return 1.0 if self._active else 2.0

    @property
    def status_code(self) -> int:
        if self.dead:
            return 3
        if self._resolved:
            return 0
        if self._active:
            return 2
        return 1

    def _state_key(self) -> str:
        return f"{self.dead}:{self._active}:{self._resolved}"

    def clone(self) -> "Absence":
        c = Absence.__new__(Absence)
        c.name = self.name
        c.activity = self.activity
        c.pred = self.pred
        c.activate_activity = self.activate_activity
        c.activate_pred = self.activate_pred
        c.resolve_activity = self.resolve_activity
        c.resolve_pred = self.resolve_pred
        c._dead = self._dead
        c._active = self._active
        c._resolved = self._resolved
        return c


class Precedence(Automaton):
    """precedence(a, b): every b must be preceded by a.

    With ``key_fn`` the "seen" set is tracked per business object (used by H6,
    where the requirement depends on the cumulative amount of one customer).
    """

    def __init__(
        self,
        name: str,
        required: str,
        trigger: str,
        key_fn: Callable[[Event], str] | None = None,
        trigger_pred: Predicate | None = None,
        required_pred: Predicate | None = None,
        activate_activity: str | None = None,
        activate_pred: Predicate | None = None,
    ) -> None:
        super().__init__(name)
        self.required = required
        self.trigger = trigger
        self.key_fn = key_fn
        self.trigger_pred = trigger_pred
        self.required_pred = required_pred
        self.activate_activity = activate_activity
        self.activate_pred = activate_pred
        self.reset()

    def reset(self) -> None:
        self._seen: set[str] = set()
        self._active_keys: set[str] = set()
        self._dead = False

    @property
    def dead(self) -> bool:
        return self._dead

    def _key(self, event: Event) -> str:
        return self.key_fn(event) if self.key_fn else "_"

    def _step(self, event: Event) -> None:
        if event.activity == self.required and (self.required_pred is None or self.required_pred(event)):
            k = self._key(event)
            self._seen.add(k)
            self._active_keys.discard(k)
            return
        if self.activate_activity and event.activity == self.activate_activity:
            if self.activate_pred is None or self.activate_pred(event):
                k = self._key(event)
                if k not in self._seen:
                    self._active_keys.add(k)
        if event.activity != self.trigger:
            return
        if self.trigger_pred is not None and not self.trigger_pred(event):
            return
        k = self._key(event)
        if k not in self._seen:
            self._dead = True
        self._active_keys.discard(k)

    @property
    def dist_violation(self) -> float:
        if self.dead:
            return 0.0
        if not self.key_fn and "_" in self._seen:
            return INF
        if self.activate_activity is not None:
            return 1.0 if self._active_keys else 2.0
        return 1.0

    @property
    def dist_accept(self) -> float:
        if self.dead:
            return 0.0
        return 1.0 if self._active_keys else 0.0

    @property
    def status_code(self) -> int:
        if self.dead:
            return 3
        if not self.key_fn and "_" in self._seen:
            return 0
        if self._active_keys:
            return 2
        return 1

    def _state_key(self) -> str:
        return f"{self.dead}:{len(self._seen)}:{len(self._active_keys)}"

    def clone(self) -> "Precedence":
        c = Precedence.__new__(Precedence)
        c.name = self.name
        c.required = self.required
        c.trigger = self.trigger
        c.key_fn = self.key_fn
        c.trigger_pred = self.trigger_pred
        c.required_pred = self.required_pred
        c.activate_activity = self.activate_activity
        c.activate_pred = self.activate_pred
        c._seen = set(self._seen)
        c._active_keys = set(self._active_keys)
        c._dead = self._dead
        return c


class NotCoexistence(Automaton):
    """not coexistence(a, b): a and b must not both occur for the same key."""

    def __init__(
        self,
        name: str,
        activity_a: str,
        activity_b: str,
        key_fn: Callable[[Event], str],
        pred_a: Predicate | None = None,
        pred_b: Predicate | None = None,
        resolve_activity: str | None = None,
        resolve_pred: Predicate | None = None,
    ) -> None:
        super().__init__(name)
        self.activity_a = activity_a
        self.activity_b = activity_b
        self.key_fn = key_fn
        self.pred_a = pred_a
        self.pred_b = pred_b
        self.resolve_activity = resolve_activity
        self.resolve_pred = resolve_pred
        self.reset()

    def reset(self) -> None:
        self._a: set[str] = set()
        self._b: set[str] = set()
        self._resolved = False
        self._dead = False

    @property
    def dead(self) -> bool:
        return self._dead

    def _step(self, event: Event) -> None:
        key = self.key_fn(event)
        if event.activity == self.activity_a and (self.pred_a is None or self.pred_a(event)):
            if key in self._b:
                self._dead = True
            self._a.add(key)
        elif event.activity == self.activity_b and (self.pred_b is None or self.pred_b(event)):
            if key in self._a:
                self._dead = True
            self._b.add(key)
        if self.resolve_activity and event.activity == self.resolve_activity and not self._dead:
            if self.resolve_pred is None or self.resolve_pred(event):
                self._resolved = True

    @property
    def dist_violation(self) -> float:
        if self.dead:
            return 0.0
        if self._resolved:
            return INF
        if self._a or self._b:
            return 1.0
        return 2.0

    @property
    def dist_accept(self) -> float:
        return 0.0

    @property
    def status_code(self) -> int:
        if self.dead:
            return 3
        if self._resolved:
            return 0
        return 1

    def _state_key(self) -> str:
        return f"{len(self._a)}:{len(self._b)}:{self._resolved}"

    def clone(self) -> "NotCoexistence":
        c = NotCoexistence.__new__(NotCoexistence)
        c.name = self.name
        c.activity_a = self.activity_a
        c.activity_b = self.activity_b
        c.key_fn = self.key_fn
        c.pred_a = self.pred_a
        c.pred_b = self.pred_b
        c.resolve_activity = self.resolve_activity
        c.resolve_pred = self.resolve_pred
        c._a = set(self._a)
        c._b = set(self._b)
        c._resolved = self._resolved
        c._dead = self._dead
        return c


class BoundedResponse(Automaton):
    """bounded response(a, b, k): after a, b must occur within k events."""

    def __init__(self, name: str, trigger: str, required: str, bound: int) -> None:
        super().__init__(name)
        self.trigger = trigger
        self.required = required
        self.bound = bound
        self.reset()

    def reset(self) -> None:
        self._remaining: int | None = None
        self._dead = False

    @property
    def dead(self) -> bool:
        return self._dead

    def _step(self, event: Event) -> None:
        if self._remaining is not None and event.activity == self.required:
            self._remaining = None
            return
        if self._remaining is not None:
            self._remaining -= 1
            if self._remaining <= 0:
                self._dead = True
                return
        if event.activity == self.trigger and self._remaining is None:
            self._remaining = self.bound

    @property
    def dist_violation(self) -> float:
        if self.dead:
            return 0.0
        return float(self._remaining) if self._remaining is not None else INF

    @property
    def dist_accept(self) -> float:
        return float(self._remaining) if self._remaining is not None else 0.0

    @property
    def status_code(self) -> int:
        if self.dead:
            return 3
        return 2 if self._remaining is not None else 1

    def _state_key(self) -> str:
        return str(self._remaining)

    def clone(self) -> "BoundedResponse":
        c = BoundedResponse.__new__(BoundedResponse)
        c.name = self.name
        c.trigger = self.trigger
        c.required = self.required
        c.bound = self.bound
        c._remaining = self._remaining
        c._dead = self._dead
        return c


class ChainResponse(Automaton):
    """chain response(a, b): a must be immediately followed by b."""

    def __init__(self, name: str, trigger: str, required: str) -> None:
        super().__init__(name)
        self.trigger = trigger
        self.required = required
        self.reset()

    def reset(self) -> None:
        self._awaiting = False
        self._dead = False

    @property
    def dead(self) -> bool:
        return self._dead

    def _step(self, event: Event) -> None:
        if self._awaiting:
            self._awaiting = False
            if event.activity == self.required:
                return
            self._dead = True
            return
        if event.activity == self.trigger:
            self._awaiting = True

    @property
    def dist_violation(self) -> float:
        if self.dead:
            return 0.0
        return 1.0 if self._awaiting else INF

    @property
    def dist_accept(self) -> float:
        return 1.0 if self._awaiting else 0.0

    @property
    def status_code(self) -> int:
        if self.dead:
            return 3
        return 2 if self._awaiting else 1

    def _state_key(self) -> str:
        return str(self._awaiting)

    def clone(self) -> "ChainResponse":
        c = ChainResponse.__new__(ChainResponse)
        c.name = self.name
        c.trigger = self.trigger
        c.required = self.required
        c._awaiting = self._awaiting
        c._dead = self._dead
        return c


class MaxOccurrence(Automaton):
    """absence3(a) style: a may occur at most ``limit`` times."""

    def __init__(self, name: str, activity: str, limit: int) -> None:
        super().__init__(name)
        self.activity = activity
        self.limit = limit
        self.reset()

    def reset(self) -> None:
        self._count = 0
        self._dead = False

    @property
    def dead(self) -> bool:
        return self._dead

    def _step(self, event: Event) -> None:
        if event.activity == self.activity:
            self._count += 1
            if self._count > self.limit:
                self._dead = True

    @property
    def dist_violation(self) -> float:
        if self.dead:
            return 0.0
        return float(self.limit - self._count + 1)

    @property
    def violation_count(self) -> int:
        return max(0, self._count - self.limit)

    def _state_key(self) -> str:
        return str(self._count)

    def clone(self) -> "MaxOccurrence":
        c = MaxOccurrence.__new__(MaxOccurrence)
        c.name = self.name
        c.activity = self.activity
        c.limit = self.limit
        c._count = self._count
        c._dead = self._dead
        return c


class Reapproval(Automaton):
    """G(MP -> (-SQ W AD)) restricted to quotes above the discount limit.

    H5: after a discount approval, a price modification invalidates the
    approval; the quote may only be sent again after a fresh approval.
    """

    def __init__(
        self,
        name: str,
        modify: str,
        approve: str,
        send: str,
        approval_pred: Predicate | None = None,
        modify_pred: Predicate | None = None,
        send_pred: Predicate | None = None,
    ) -> None:
        super().__init__(name)
        self.modify = modify
        self.approve = approve
        self.send = send
        self.approval_pred = approval_pred
        self.modify_pred = modify_pred
        self.send_pred = send_pred
        self.reset()

    def reset(self) -> None:
        self._approved = False
        self._needs_reapproval = False
        self._dead = False

    @property
    def dead(self) -> bool:
        return self._dead

    def _step(self, event: Event) -> None:
        if event.activity == self.approve and (self.approval_pred is None or self.approval_pred(event)):
            self._approved = True
            self._needs_reapproval = False
            return
        if (
            event.activity == self.modify
            and self._approved
            and (self.modify_pred is None or self.modify_pred(event))
        ):
            self._needs_reapproval = True
            return
        if event.activity == self.send and (self.send_pred is None or self.send_pred(event)):
            if self._needs_reapproval:
                self._dead = True

    @property
    def dist_violation(self) -> float:
        if self.dead:
            return 0.0
        if self._needs_reapproval:
            return 1.0
        return 2.0 if self._approved else INF

    @property
    def dist_accept(self) -> float:
        return 1.0 if self._needs_reapproval else 0.0

    @property
    def status_code(self) -> int:
        if self.dead:
            return 3
        return 2 if self._needs_reapproval else 1

    def _state_key(self) -> str:
        return f"{self._approved}:{self._needs_reapproval}"

    def clone(self) -> "Reapproval":
        c = Reapproval.__new__(Reapproval)
        c.name = self.name
        c.modify = self.modify
        c.approve = self.approve
        c.send = self.send
        c.approval_pred = self.approval_pred
        c.modify_pred = self.modify_pred
        c.send_pred = self.send_pred
        c._approved = self._approved
        c._needs_reapproval = self._needs_reapproval
        c._dead = self._dead
        return c


class ProductAutomaton:
    """Synchronous product of all hard constraints (A_H in Definition 5).

    ``dead`` is the set of states from which no accepting state is reachable.
    Because every component is a safety/obligation monitor, the product is in a
    dead state exactly when one component is dead.
    """

    def __init__(self, automata: list[Automaton]) -> None:
        self.automata = automata

    def reset(self) -> None:
        for a in self.automata:
            a.reset()

    @property
    def dead(self) -> bool:
        return any(a.dead for a in self.automata)

    @property
    def accepts(self) -> bool:
        return all(a.accepts for a in self.automata)

    def clone(self) -> "ProductAutomaton":
        return ProductAutomaton([a.clone() for a in self.automata])

    def step(self, event: Event) -> None:
        for a in self.automata:
            a.step(event)

    def would_be_dead(self, event: Event) -> tuple[bool, list[str]]:
        """Return (dead, violated constraint names) for a candidate event.

        Fail-closed: any unexpected internal exception during transition
        evaluation is treated as a violation (``INTERNAL_ERROR``) rather than
        silently allowing the action through.
        """

        try:
            probe = self.clone()
            probe.step(event)
            names = [
                a.name
                for a in probe.automata
                if a.dead and not any(o.name == a.name and o.dead for o in self.automata)
            ]
            return probe.dead, names
        except Exception:
            return True, ["INTERNAL_ERROR"]

    def distances(self) -> dict[str, float]:
        return {a.name: a.dist_violation for a in self.automata}

    def obligations(self) -> dict[str, float]:
        return {a.name: a.dist_accept for a in self.automata}

    def statuses(self) -> dict[str, int]:
        return {a.name: a.status_code for a in self.automata}

    def states(self) -> dict[str, str]:
        return {a.name: a.state_id for a in self.automata}
