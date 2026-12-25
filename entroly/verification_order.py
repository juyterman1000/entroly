"""Session-only scheduling of independent checks. No influence on acceptance."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations

from .rsi_modes import RSIMode, resolve_mode

# Stable, finite operators. Rotate a particular probe family to the front.
FAMILIES = ("threshold", "below", "endpoints", "transitions")
BASE = tuple(range(len(FAMILIES)))
ORDERS = tuple((i,) + tuple(j for j in BASE if i != j) for i in BASE)
RESEARCH_ORDERS = tuple(permutations(BASE))
WINDOW = 8


def _cost(order, row):
    """Checks through first counterexample. Zero marks a passing probe."""
    return next(
        (
            i
            for i, failure in enumerate(
                (bit for family in order for bit in row[family]), 1
            )
            if failure
        ),
        sum(map(len, row)),
    )


def _delta(old, new, row):
    return _cost(old, row) - _cost(new, row)


@dataclass
class CheckOrder:
    """Select on one prefix. Evaluate on later distinct failing tariff tables.

    All probes run. A paired saving measures time to *locate* the first
    violation in check units only. No decision or skipped-work credit.
    """

    mode: RSIMode = RSIMode.OBSERVE
    families: tuple[str, ...] = FAMILIES
    order: tuple = BASE
    seen: set = field(default_factory=set)
    screen: list = field(default_factory=list)
    candidate: tuple | None = None
    forward: list = field(default_factory=list)
    protected: list = field(default_factory=list)
    quarantined: set = field(default_factory=set)
    generations: int = 0
    rollbacks: int = 0
    last: str = "collecting"
    comparison: dict = field(default_factory=dict)

    def __post_init__(self):
        self.mode = resolve_mode(self.mode)
        if len(self.families) != len(FAMILIES):
            raise ValueError("CheckOrder requires exactly 4 probe families")

    @property
    def serving_order(self):
        # Shadow orders, including all research permutations, are never served.
        return self.order if self.mode.serves else BASE

    def status(self):
        return dict(
            mode=self.mode.value,
            enabled=self.mode.serves,
            observing=True,
            candidate_limit=self.mode.candidate_limit,
            shadow_order=[self.families[i] for i in self.order],
            serving_generations=self.generations if self.mode.serves else 0,
            observations=len(self.seen),
            order=[self.families[i] for i in self.serving_order],
            screening=len(self.screen),
            holdout=len(self.forward),
            generations=self.generations,
            comparison=dict(self.comparison),
            rollbacks=self.rollbacks,
            last=self.last,
            extra_model_calls=0,
        )

    def observe(self, key, row):
        if not any(map(any, row)):
            return
        # Safety still applies after the bounded training ledger fills.
        if _delta(BASE, self.order, row) < 0:
            self.quarantined.add(self.order)
            self.order = BASE
            self.rollbacks += 1
            self.last = "rolled_back" if self.mode.serves else "shadow_revoked"
            self._reset()
        if key in self.seen or len(self.seen) >= 128:
            return
        self.seen.add(key)
        if self.candidate is None:
            self.screen.append(row)
            if len(self.screen) < WINDOW:
                return
            pool = RESEARCH_ORDERS if self.mode is RSIMode.RESEARCH else ORDERS
            available = [o for o in pool if o not in self.quarantined]

            def score(o):
                return sum(_cost(o, r) for r in self.screen)

            best = min(available, key=score)
            if score(best) >= score(self.order):
                self.last = "no_gain"
                self._reset()
            else:
                self.candidate = best
                self.last = "frozen"
            return

        self.forward.append(row)
        if len(self.forward) < WINDOW:
            return
        new = self.candidate

        # Independently replay the frozen permutation against both controls.
        # Use a second computation of first failure, independent of _cost.
        def first(o, r):
            sequence = b"".join(r[i] for i in o)
            return sequence.index(1) + 1

        wins = 0
        safe = True
        for r in self.protected + self.forward:
            current = first(self.order, r)
            fixed = first(BASE, r)
            proposed = first(new, r)
            safe &= proposed <= min(current, fixed)
            safe &= current - proposed == _delta(self.order, new, r)
        for r in self.forward:
            wins += first(new, r) < min(first(BASE, r), first(self.order, r))
        self.comparison = dict(
            samples=len(self.forward),
            strict_wins=wins,
            no_regression=safe,
            first_failure_checks_fixed=sum(first(BASE, r) for r in self.forward),
            first_failure_checks_previous=sum(
                first(self.order, r) for r in self.forward
            ),
            first_failure_checks_candidate=sum(first(new, r) for r in self.forward),
        )
        if safe and wins >= 6:
            self.order = new
            self.protected.extend(self.forward)
            self.generations += 1
            self.last = "promoted" if self.mode.serves else "shadow_validated"
        else:
            self.last = "rejected"
        self._reset()

    def _reset(self):
        self.screen.clear()
        self.forward.clear()
        self.candidate = None
