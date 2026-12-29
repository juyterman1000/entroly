"""Score the five-word JSON example offline with Python 3.10+.

Pass the original reply without editing it. For example, from the repo root:

    printf '%s' '{"0":475,"6249":475,"6250":0,"6251":0}' | python examples/five_word_scorer.py

Prints 4/4. No Entroly installation, provider credentials, or network access
is needed, and no copy of the input is saved.
"""

import json
import sys

EXPECTED = {"0": 475, "6249": 475, "6250": 0, "6251": 0}


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError("non-JSON constant")


def score_reply(reply: str) -> int:
    """Return the number of correct integer values (0–4).

    Invalid JSON, duplicate keys, a non-object, or a different set of keys
    yields zero. Values must be integers; booleans and floats do not count.

    Example: score_reply('{"0":475,"6249":475,"6250":0,"6251":0}') == 4.
    """
    try:
        result = json.loads(
            reply, object_pairs_hook=_unique_object, parse_constant=_reject_constant
        )
    except (ValueError, RecursionError):
        return 0

    if not isinstance(result, dict) or result.keys() != EXPECTED.keys():
        return 0

    return sum(
        type(result[key]) is int and result[key] == expected
        for key, expected in EXPECTED.items()
    )


if __name__ == "__main__":
    print(f"{score_reply(sys.stdin.read())}/4")
