"""Offline mechanism benchmark. Run python -m benchmarks.closed_rsi_preview.

The streams deliberately exercise transfer, abstention, and drift. File choices
are scripted. A hit predicts a read, not a solved task. No prompts or API keys
are needed. Timings are excluded from deterministic output.
"""

from __future__ import annotations

import json

from entroly.closed_rsi import Preview


def _slate(term, split):
    return [
        {"source": "file:initial.py", "content": "def unrelated(): pass"},
        {
            "source": f"file:{term}.py",
            "content": "pass" if split else f"def {term}(): pass",
        },
        {
            "source": "file:last.py",
            "content": f"def {term}(): pass" if split else "pass",
        },
    ]


def _events(preview, prefix, labels, *, split):
    before = preview.status()
    for i, label in enumerate(labels):
        term = f"{prefix}{i}"
        files = _slate(term, split)
        request_id = f"request-{term}"
        preview.prepare(request_id, term, files)
        preview.read(request_id, files[label]["source"][5:])
        preview.settle(request_id, True)
    after = preview.status()
    return {
        "phase": prefix,
        "examples": after["examples"] - before["examples"],
        "fixed_hits": after["fixed_hits"] - before["fixed_hits"],
        "shadow_hits": after["shadow_hits"] - before["shadow_hits"],
        "rate": after["learning_rate"],
        "last_decision": after["last_decision"],
    }


def benchmark():
    preview = Preview()
    # Original order is always correct on the separate negative control.
    control = _events(Preview(), "control", [0] * 32, split=False)
    # A fast rule wins when path, symbol and body agree. Later, the final
    # support row is misleading. The slower rule must independently qualify.
    window = [1, 1, 1, 2] + [1] * 8
    stream = [
        _events(preview, "agreement", [1] * 32, split=False),
        _events(preview, "conflict", [1] * 8 + window * 2, split=True),
        _events(preview, "future", [1] * 8, split=True),
        _events(preview, "drift", [2], split=True),
    ]
    status = preview.status()
    return {
        "workload": "scripted_first_read_v1",
        "baseline": "first_distinct_file_in_delivered_order",
        "negative_control": control,
        "phases": stream,
        "shadow_promotions": status["shadow_promotions"],
        "rollbacks": status["rollbacks"],
        "extra_model_calls": status["extra_model_calls"],
        "production_applied": status["production_applied"],
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(), sort_keys=True, indent=2))
