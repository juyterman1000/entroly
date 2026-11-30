"""Run the frozen local RNR diagnostic with an optional historical analyzer."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

from entroly.esg import compute_tension
from entroly.rnr import RNRAnalyzer
from entroly.tokens import count_tokens


def fixture():
    items = []
    for index in range(24):
        evidence = f"Worker {index:02d} keeps {index + 10:02d} snapshots before restarting its local queue."
        items.extend([
            (evidence, f"Worker {index:02d} keeps {index + 10:02d} snapshots.", 0),
            (evidence, f"Worker {index:02d} keeps {index + 11:02d} snapshots.", 1),
        ])
    return items


def measure(analyzer, items, scorer):
    owners = {claim: evidence for evidence, claim, _ in items}
    observed = []

    def recorded(evidence, claim):
        value = scorer(evidence, claim)
        observed.append((evidence, claim, value))
        return value

    result = analyzer(recorded, seed=42).compute(items, n_shuffles=5)
    null = observed[len(items):]
    scores = [value for _, _, value in observed[:len(items)]]
    return {
        **result.as_dict(),
        "same_content_pairs": sum(evidence == owners[claim] for evidence, claim, _ in null),
        "observed_null_calls": len(null),
        "real_accuracy_at_half": sum(
            (score >= 0.5) == bool(label) for score, (_, _, label) in zip(scores, items)
        ) / len(items),
        "missing_evidence_mean": sum(scorer("", claim) for _, claim, _ in items) / len(items),
        "scores_real": scores,
        "scores_null": [value for _, _, value in null],
    }


def control_regressions(analyzer):
    items = [("a", "a", 0), ("a", "b", 1), ("b", "c", 0), ("b", "d", 1)]
    calls = []

    def constant(evidence, claim):
        calls.append((evidence, claim))
        return 0.5

    analyzer(constant, seed=0).compute(items)
    owners = {claim: evidence for evidence, claim, _ in items}
    same = sum(evidence == owners[claim] for evidence, claim in calls[4:])
    calls.clear()

    def alternating(evidence, claim):
        value = 0.5 if evidence == claim else float((len(calls) // 2) % 2)
        calls.append(value)
        return value

    result = analyzer(alternating).compute([("a", "a", 0), ("b", "b", 1)], n_shuffles=4)
    return {"same_content_pairs_of_four": same, "alternating_null_mi": result.mutual_information}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Historical entroly/rnr.py")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("entroly._historical_rnr", args.baseline)
    module = importlib.util.module_from_spec(spec)
    # Dataclasses look up their defining module.
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    items = fixture()
    labels = {claim: label for _, claim, label in items}
    owners = {claim: evidence for evidence, claim, _ in items}
    scorers = {
        "evidence_sensitive": lambda evidence, claim: float(labels[claim]) if evidence == owners[claim] else 0.5,
        "claim_only": lambda evidence, claim: float(labels[claim]),
        "direction_reversed": lambda evidence, claim: float(1 - labels[claim]) if evidence == owners[claim] else 0.5,
        "esg": compute_tension,
    }
    token_counts = [count_tokens(evidence) for evidence, _, _ in items]
    assert len(set(token_counts)) == 1, "fixture requires equal-size evidence"
    report = {
        "protocol": "benchmarks/protocols/rnr_control_integrity.json",
        "baseline_source_sha256": hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
        "candidate_source_sha256": hashlib.sha256(
            Path(__file__).parents[1].joinpath("entroly/rnr.py").read_bytes()
        ).hexdigest(),
        "fixture_sha256": hashlib.sha256(json.dumps(items).encode()).hexdigest(),
        "evidence_tokens_per_item": token_counts[0],
        "token_accounting": "entroly.tokens.count_tokens",
        "items": len(items),
        "results": {
            name: {
                "baseline": measure(module.RNRAnalyzer, items, scorer),
                "candidate": measure(RNRAnalyzer, items, scorer),
            }
            for name, scorer in scorers.items()
        },
        "supplementary_regressions_after_protocol": {
            "baseline": control_regressions(module.RNRAnalyzer),
            "candidate": control_regressions(RNRAnalyzer),
        },
        "scope": "Synthetic estimator diagnostic. Task success and provider cost unmeasured.",
    }
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
