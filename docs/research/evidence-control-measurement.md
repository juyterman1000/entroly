# Evidence sensitivity measurement

The January 2026 paper on information gradients studies optimization of
stochastic communication and sensing DAGs. Applying it to a discrete context
selector requires a defined objective and validated estimator. Entroly's
existing RNR analyzer provides a smaller test of whether evidence affects
verification. [Paper](https://arxiv.org/abs/2601.01789)

## Decision and implementation

The downstream maintainer needs a trustworthy measure of whether supplied
evidence affects a verifier. The benchmark reviewer requires a content-changing
control and accuracy alongside sensitivity. The implementation therefore
corrects the analyzer before any selector tuning.

The version 2 analyzer preserves the evidence multiset while preventing
identical-content control pairs. If one evidence text occupies more than
half the pool, such a permutation is impossible and the analyzer raises
before invoking the scorer. A random ordering of content blocks followed
by a circular shift generates valid controls. The distribution of these
controls differs from uniform sampling over all valid permutations.

Mutual information now bins every null observation. Necessity counts each
real/null comparison. AUROC continues to use the mean null score per claim.
Results include an estimator version so historical measurements can be
identified. Invalid shuffle counts, labels and scores raise an error.

## Measured results

The protocol was committed before the analyzer change. It uses 48 synthetic
claims with equal evidence size, 16 tokens under Entroly's token counter,
and five control permutations. Synthetic reference scorers use the fixture's
known labels to exercise measurement behavior. The production ESG verifier
also runs locally on the same fixture. [Protocol](../../benchmarks/protocols/rnr_control_integrity.json)

| Scorer | Baseline MI | Version 2 MI | Accuracy at 0.5 |
| --- | --- | --- | --- |
| Evidence-sensitive reference | 0.693147 | 0.693147 | 100% |
| Claim-only reference | 0 | 0 | 100% |
| Reversed-direction reference | 0.693147 | 0.693147 | 0% |
| Entroly ESG | 0.693147 | 0.669998 | 50% |

Both ESG versions had real-evidence AUROC 1.0 on this fixture. Its ranking
and its fixed-threshold decisions give different results. Maximizing MI
alone would also reward the reversed-direction reference.

Two supplementary regressions were added after the frozen protocol. A
four-item duplicate-content pool produced two unchanged control pairs in
the baseline at seed 0 and zero in version 2. Alternating null scores of
zero and one against real scores of 0.5 yielded MI zero after averaging
in the baseline and 0.693147 with observation-level binning.

These are estimator diagnostics. The measured scope covers control integrity
and sensitivity on the fixture. Selection quality, task completion and provider
cost need a held-out task experiment. The two-bit shared-memory ambiguity
margin inspired by XferAgent requires a separate evaluation.
[Recorded scores and source hashes](../../benchmarks/results/rnr_control_integrity.json)

## Reproduction

Run from this branch with an environment containing Entroly's dependencies.
The baseline is pinned to the main commit used when the protocol was frozen.

```bash
git show a000aaed233240ae26c55bed04eb5c5c8f718dd7:entroly/rnr.py > /tmp/entroly-rnr-baseline.py
python -m benchmarks.rnr_control_integrity --baseline /tmp/entroly-rnr-baseline.py --out /tmp/entroly-rnr-results.json
pytest tests/test_rnr_controls.py tests/test_auroc_tie_correction.py -q
```
