"""Independent, closed-form replay of the preview's fixed promotion rules.

This verifier has no access to the learner, its logs or mutable configuration.
The evidence is a retrieval proxy, never a test of coding correctness.
"""

from math import fsum, isclose, isfinite

RATES = (0.0625, 0.25, 0.75)


def _fit(start, rate, support):
    # Expand the recurrence algebraically rather than replaying the learner.
    targets = []
    for votes, label in support:
        n = votes.count(label)
        if n:
            targets.append(tuple(0.02 + (0.92 / n if v == label else 0) for v in votes))
    decay = 1 - rate
    return tuple(
        start[j] * decay ** len(targets)
        + rate * fsum(row[j] * decay**i for i, row in enumerate(reversed(targets)))
        for j in range(4)
    )


def _hit(weights, row):
    votes, label = row
    scores = [0.0] * 10
    for i, vote in enumerate(votes):
        scores[vote] += weights[i]
    return scores.index(max(scores)) == label


def verify(start, rate, challenger, rows, proposed, anchors):
    """Verify the candidate on two disjoint, later exams and prior successes."""
    if (
        len(rows) != 32
        or len(anchors) > 64
        or rate not in RATES
        or challenger not in RATES
        or rate == challenger
    ):
        return False
    for weights in (start, proposed):
        if (
            len(weights) != 4
            or not all(isfinite(v) and 0.02 <= v <= 0.94 for v in weights)
            or not isclose(fsum(weights), 1.0, rel_tol=0, abs_tol=1e-12)
        ):
            return False
    for votes, label in (*rows, *anchors):
        if (
            len(votes) != 4
            or votes[0] != 0
            or any(type(v) is not int or not 0 <= v < 10 for v in (*votes, label))
        ):
            return False
    protected = set(anchors)
    wins = lift = 0
    for i, offset in enumerate((8, 20)):
        support = rows[offset : offset + 4]
        incumbent = _fit(start, rate, support)
        child = _fit(start, challenger, support)
        if i and not all(
            isclose(a, b, rel_tol=0, abs_tol=1e-12) for a, b in zip(proposed, child)
        ):
            return False
        scores = [0] * 5
        for row in rows[offset + 4 : offset + 12]:
            fixed = row[1] == 0
            old, current, new, final = (
                _hit(w, row) for w in (start, incumbent, child, proposed)
            )
            if (fixed or old or current) and not (new and final):
                return False
            if final:
                protected.add(row)
            wins += int(new and not current)
            scores = [a + b for a, b in zip(scores, (fixed, old, current, new, final))]
        base, static, control, candidate, actual = scores
        best = max(base, static, control)
        if candidate <= max(static, control) or actual <= best:
            return False
        lift += actual - best
    return (
        wins >= 6
        and lift >= 6
        and len(protected) <= 64
        and all(_hit(proposed, row) for row in anchors)
    )
