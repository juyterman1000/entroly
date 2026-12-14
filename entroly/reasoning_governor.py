"""Stateless advisory governor for persistent agent execution.

Accepts only caller-owned, bounded numeric counters and three-state progress
signals. Never reads transcripts, hashes content, owns session state, performs
I/O, emits telemetry, or changes a provider request. Unknown is not zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

MAX_WINDOW = 32
_MAX_COUNT = 2**63 - 1


def _count(value: int | None) -> None:
    if value is not None and (type(value) is not int or not 0 <= value <= _MAX_COUNT):
        raise ValueError("counter must be a bounded nonnegative integer or None")


def _signal(value: bool | None) -> None:
    if value is not None and type(value) is not bool:
        raise ValueError("signal must be bool or None")


@dataclass(frozen=True, slots=True)
class ReasoningUsage:
    """Per completed observation, not cumulative streaming totals.

    Reasoning is a subset of total output, not an extra billed category.
    No provider/model/session identifiers are accepted.
    """

    uncached_input: int | None = None
    cached_input: int | None = None
    output: int | None = None
    reasoning: int | None = None

    def __post_init__(self) -> None:
        for value in (self.uncached_input, self.cached_input, self.output, self.reasoning):
            _count(value)
        if self.output is not None and self.reasoning is not None:
            if self.reasoning > self.output:
                raise ValueError("reasoning must be a subset of output")

    @classmethod
    def from_openai_counts(
        cls,
        *,
        input_tokens: int | None = None,
        cached_tokens: int | None = None,
        output_tokens: int | None = None,
        reasoning_tokens: int | None = None,
    ) -> ReasoningUsage:
        """Normalize explicit Responses-style counters, without a raw payload.

        Without the cached subset, uncached input is unknown. Without reported
        reasoning details, reasoning is unknown. Never infer hidden counts.
        """
        for value in (input_tokens, cached_tokens, output_tokens, reasoning_tokens):
            _count(value)
        uncached = None
        if input_tokens is not None and cached_tokens is not None:
            if cached_tokens > input_tokens:
                raise ValueError("cached input must be a subset of input")
            uncached = input_tokens - cached_tokens
        return cls(uncached, cached_tokens, output_tokens, reasoning_tokens)


@dataclass(frozen=True, slots=True)
class ReasoningObservation:
    """Host-certified signals only; the governor never sees the evidence.

    progress=True means externally verified progress, False means the host
    verified no progress, None means unknown. repeated=True means the host
    detected a repeated unsuccessful outcome or action cycle, not merely a
    repeated tool name. Polling or useful iterative work is not necessarily
    a repeated failure. One observation is one completed, deduplicated step.
    """

    usage: ReasoningUsage
    progress: bool | None = None
    repeated: bool | None = None

    def __post_init__(self) -> None:
        if type(self.usage) is not ReasoningUsage:
            raise ValueError("usage must be ReasoningUsage")
        _signal(self.progress)
        _signal(self.repeated)


class ReasoningAction(str, Enum):
    CONTINUE = "continue"
    OBSERVE = "observe"
    REVIEW = "review"


class ReasoningSignal(str, Enum):
    UNCACHED_SPIKE = "uncached_input_spike"
    REASONING_SPIKE = "reasoning_spike"
    STALLED_LOOP = "stalled_loop"
    BUDGET_EXHAUSTED = "budget_exhausted"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


@dataclass(frozen=True, slots=True)
class ReasoningDecision:
    """Only fixed categories, no input values or identity; never auto-stops."""

    action: ReasoningAction
    signals: tuple[ReasoningSignal, ...] = ()


def _spike(values: tuple[int | None, ...], floor: int, multiplier: int) -> bool | None:
    # Use a robust, strictly prior baseline. No floating point and no
    # substitution of missing usage by zero.
    latest = values[-1]
    prior = sorted(value for value in values[:-1] if value is not None)
    if latest is None or len(prior) < 3:
        return None
    mid = len(prior) // 2
    twice_median = 2 * prior[mid] if len(prior) % 2 else prior[mid - 1] + prior[mid]
    return latest >= floor and 2 * latest >= multiplier * max(2, twice_median)


def assess_persistent_reasoning(
    observations: tuple[ReasoningObservation, ...],
    *,
    uncached_floor: int = 4096,
    reasoning_floor: int = 4096,
    spike_multiplier: int = 3,
    loop_window: int = 3,
    budget_exhausted: bool | None = None,
) -> ReasoningDecision:
    """Evaluate a single caller-owned window; retain nothing between calls.

    Budget exhaustion is an explicit host signal, never a guessed provider
    quota. Spikes alone are observations, not waste. Only a repeated,
    externally verified stalled suffix or exhausted host budget merits review.
    Hosts decide what to do; we do not alter reasoning or continuation items.
    """
    if type(observations) is not tuple or len(observations) > MAX_WINDOW:
        raise ValueError("observations must be a tuple of at most 32 steps")
    if any(type(item) is not ReasoningObservation for item in observations):
        raise ValueError("observations must contain ReasoningObservation objects")
    for value in (uncached_floor, reasoning_floor):
        _count(value)
        if value is None or value < 1:
            raise ValueError("spike floors must be positive")
    if type(spike_multiplier) is not int or not 2 <= spike_multiplier <= 32:
        raise ValueError("spike multiplier must be between 2 and 32")
    if type(loop_window) is not int or not 2 <= loop_window <= MAX_WINDOW:
        raise ValueError("loop window must be between 2 and 32")
    _signal(budget_exhausted)

    signals: list[ReasoningSignal] = []
    if budget_exhausted is True:
        signals.append(ReasoningSignal.BUDGET_EXHAUSTED)
    if not observations:
        signals.append(ReasoningSignal.INSUFFICIENT_EVIDENCE)
        action = ReasoningAction.REVIEW if budget_exhausted is True else ReasoningAction.OBSERVE
        return ReasoningDecision(action, tuple(signals))

    uncached = _spike(tuple(item.usage.uncached_input for item in observations),
                      uncached_floor, spike_multiplier)
    reasoning = _spike(tuple(item.usage.reasoning for item in observations),
                       reasoning_floor, spike_multiplier)
    if uncached is True:
        signals.append(ReasoningSignal.UNCACHED_SPIKE)
    if reasoning is True:
        signals.append(ReasoningSignal.REASONING_SPIKE)

    suffix = observations[-loop_window:]
    loop = len(suffix) == loop_window and all(
        item.progress is False and item.repeated is True for item in suffix
    )
    if loop:
        signals.append(ReasoningSignal.STALLED_LOOP)
    if (uncached is None or reasoning is None or len(suffix) < loop_window
            or any(item.progress is None or item.repeated is None for item in suffix)):
        signals.append(ReasoningSignal.INSUFFICIENT_EVIDENCE)

    if loop or budget_exhausted is True:
        action = ReasoningAction.REVIEW
    elif signals:
        action = ReasoningAction.OBSERVE
    else:
        action = ReasoningAction.CONTINUE
    return ReasoningDecision(action, tuple(signals))
