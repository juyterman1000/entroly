# Can you get back the code your agent didn't see?

> Historical benchmark of release 1.0.93. This protocol depends on a temporary recovery store; it is not evidence for the zero-retention implementation under development in #690. Do not enable historical storage to reproduce this measurement on the privacy-remediation branch.

We gave Entroly 1.0.93 a 256-token selection budget per file, saved the
receipt and recovery bundle, then asked for every omitted chunk by ID. For
each response we compared the returned bytes with the original Git blob.

**The native SDK recovered 9,469 of 9,469 omitted chunks exactly.**
Of those, 3,371 were outside the receipt's short list. You need the chunk
ID and the saved bundle to request one of those spans. The benchmark knew
the IDs. It did not test whether a model would ask for the right code.

| Measurement | Native SDK | Python fallback |
|---|---:|---:|
| Source files | 340 | 340 |
| Chunks in the original index | 9,818 | 11,973 |
| Chunks initially selected | 349 | 350 |
| Files with no initial selection | 120 | 140 |
| Omissions visible in the short list | 6,098 | 6,341 |
| Omissions beyond the short list | 3,371 | 5,282 |
| Exact recoveries / all omissions | **9,469 / 9,469** | **11,623 / 11,623** |
| Changed fragments marked unverified | 340 / 340 | 340 / 340 |
| Missing stores reported unavailable | 340 / 340 | 340 / 340 |
| Serialized receipts and bundles | 24,637,190 bytes | 26,047,266 bytes |

The two backends split the same 4,848,096 input bytes differently. Keep the
denominators separate. These are dependent chunks of one repository, with
no population error estimate. Initial selection could be empty even when
recovery worked. The saved JSON took about **5.1 times** the source size on
the native path and **5.4 times** on the fallback. These totals exclude file
system overhead and include both receipts and bundles across all files.

## Where the numbers come from

[Native rows](../../benchmarks/results/source_recovery.json) ·
[Python rows](../../benchmarks/results/source_recovery_python.json) ·
[Runner](../../benchmarks/source_recovery.py) ·
[Tests](../../tests/test_source_recovery_benchmark.py)

1. Read Git blobs at [9a9c7723](https://github.com/juyterman1000/entroly/tree/9a9c77236148b2c39010df3943358032c297cae9).
   Include every `.py`, `.rs` and `.ts` path under `entroly/`,
   `entroly-core/src/` and `extensions/vscode/src/` from 4,096 through
   32,768 bytes inclusive. Of 463 matching paths, 340 met the size rule.
2. Use one file per receipt, query “How does this module handle errors?”,
   `chunk_tokens=128`, `overlap_tokens=0`, `budget=256` and
   `recoverable=True`. Use a fresh temporary store per file.
3. Derive the omissions from the full input index minus selected IDs.
   The summary has a 20-entry limit. Ask `recover_receipt_omission` for
   each omitted ID individually. Require a verified exact UTF-8 response,
   matching path, offsets, source and fragment SHA-256 digests and byte
   equality against the original range. Gaps outside indexed spans are
   outside this measurement. The receipt and source index share a chunker.
4. Change one stored fragment per file and recompute its bundle fragment
   digest, leaving the receipt intact. Require `recovered_unverified`.
   **Check the verified flag before using text** because an unverified
   result may still carry text. Request the same ID against an empty store
   and require `unavailable` with no text. These are two specific failure
   cases. They do not cover arbitrary changes to the receipt and store.

## Replay the measurement

Use a checkout containing this benchmark and the pinned Git history.
The recorded run used Python 3.10, Entroly and entroly-core 1.0.93,
tiktoken 0.9.0 and a locally cached `o200k_base` encoding. Run from the
repository root with the default chunking settings. No model or provider
credentials are needed. The replay stops if the tokenizer is unavailable.

```sh
python -m benchmarks.source_recovery
python -m benchmarks.source_recovery --python-only
```

Each command recomputes every row and compares it with the committed result.
Use `--out new-result.json` to record a different configuration separately.
Protect the local store as you would the original source.

This measures exact recovery with known IDs. It does not measure coding
success, model quality, cost savings or standing against another product.
[See the broader evidence and limitations](../BENCHMARKS.md).
