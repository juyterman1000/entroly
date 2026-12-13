"""Replay every omitted source chunk in a pinned, size-bounded Git corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.receipt_fragment_fidelity import (
    artifact_checksum_matches,
    baseline_paths,
    portable_text_sha256,
    read_baseline_blobs,
    write_artifact,
)
from entroly import __version__, sdk, tokens
from entroly.context_receipts import _rust_core, ingest_documents
from entroly.context_receipts.recover import recovery_path

REF = "9a9c77236148b2c39010df3943358032c297cae9"
ROOTS = ("entroly/", "entroly-core/src/", "extensions/vscode/src/")
SUFFIXES = (".py", ".rs", ".ts")
BUDGET = 256
CHUNKING = dict(chunk_tokens=128, overlap_tokens=0)
QUERY = "How does this module handle errors?"
RESULT = Path(__file__).parent / "results" / "source_recovery.json"


def digest(raw: bytes) -> str:
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def exact(row: dict, chunk: dict, raw: bytes) -> bool:
    start, end = chunk["byte_start"], chunk["byte_end"]
    span = raw[start:end]
    return (
        0 <= start < end <= len(raw)
        and row["verified"] is True
        and row["verification_level"] == "exact_utf8_bytes"
        and row["status"] == "recovered"
        and row["chunk_id"] == chunk["chunk_id"]
        and row["source_path"] == chunk["source_path"]
        and row["byte_start"] == start
        and row["byte_end"] == end
        and row["source_sha256"] == digest(raw)
        and row["fragment_sha256"] == digest(span)
        and row["text"].encode("utf-8") == span
    )


def measure(path: str, raw: bytes, *, prefer_rust: bool) -> dict:
    chunking = dict(**CHUNKING, prefer_rust=prefer_rust)
    docs = [(path, raw.decode("utf-8"))]
    # Enumerate the entire input index independently of the bounded receipt list.
    chunks = ingest_documents(docs, **chunking)["chunks"]
    index = {c["chunk_id"]: c for c in chunks}
    with TemporaryDirectory() as store:
        receipt = sdk.create_context_receipt(
            docs,
            query=QUERY,
            budget=BUDGET,
            recoverable=True,
            store_dir=store,
            **chunking,
        )
        selected = {r["chunk_id"] for r in receipt["selected_context"]}
        listed = {r["chunk_id"] for r in receipt["omitted_context"]}
        omitted = sorted(index.keys() - selected)
        if (
            len(index) != len(chunks)
            or not selected <= index.keys()
            or not listed <= set(omitted)
            or set(receipt["source_fingerprints"]["fragment_bytes"]) != index.keys()
        ):
            raise RuntimeError(f"inconsistent chunk inventory for {path}")
        stored = sum(f.stat().st_size for f in Path(store).rglob("*") if f.is_file())
        matches = 0
        for cid in omitted:
            (row,) = sdk.recover_receipt_omission(receipt, cid, store_dir=store)
            matches += int(exact(row, index[cid], raw))

        # One changed fragment per nonempty omission set. Change its own digest
        # too, so the independent receipt must catch the inconsistent bytes.
        rejected = unavailable = 0
        if omitted:
            target = omitted[0]
            bundle_path = recovery_path(receipt["receipt_id"], store)
            bundle = json.loads(bundle_path.read_bytes())
            item = bundle["chunks"][target]
            item["text"] += "!"
            item["fragment_sha256"] = digest(item["text"].encode())
            bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
            (changed,) = sdk.recover_receipt_omission(receipt, target, store_dir=store)
            rejected = int(
                changed["verified"] is False
                and changed["status"] == "recovered_unverified"
            )
            with TemporaryDirectory() as empty:
                (missing,) = sdk.recover_receipt_omission(
                    receipt, target, store_dir=empty
                )
            unavailable = int(
                missing["status"] == "unavailable"
                and missing["verified"] is False
                and missing["text"] is None
            )
    return dict(
        path=path,
        sha256=digest(raw),
        source_bytes=len(raw),
        store_bytes=stored,
        chunks=len(chunks),
        selected=len(selected),
        listed=len(listed),
        omitted=len(omitted),
        exact=matches,
        controls=int(bool(omitted)),
        changed_unverified=rejected,
        missing_unavailable=unavailable,
    )


def run(*, prefer_rust: bool) -> dict:
    if (
        prefer_rust
        and _rust_core("context_receipts_ingest", "context_receipts_select") is None
    ):
        raise RuntimeError("Default replay needs the native receipt backend.")
    if not tokens.tokenizer_is_exact():
        raise RuntimeError("This protocol needs a locally cached o200k_base tokenizer.")
    candidates = [
        p for p in baseline_paths(REF) if p.startswith(ROOTS) and p.endswith(SUFFIXES)
    ]
    blobs = read_baseline_blobs(REF, candidates)
    if not candidates or blobs.keys() != set(candidates):
        raise RuntimeError("missing pinned Git inputs")
    rows = [
        measure(p, blobs[p], prefer_rust=prefer_rust)
        for p in candidates
        if 4096 <= len(blobs[p]) <= 32768
    ]
    if not rows:
        raise RuntimeError("empty workload")
    totals = {
        k: sum(row[k] for row in rows) for k in rows[0] if k not in ("path", "sha256")
    }
    name = "source_recovery.json" if prefer_rust else "source_recovery_python.json"
    flag = "" if prefer_rust else " --python-only"
    return dict(
        benchmark_module="benchmarks/source_recovery.py",
        harness_sha256=portable_text_sha256(Path(__file__)),
        implementation=dict(commit=REF, backend="native" if prefer_rust else "python"),
        sample_size=dict(files=len(rows), omitted=totals["omitted"]),
        claim_scope="Exact recovery of omitted chunks by known ID on one pinned repository.",
        headline_eligible=bool(
            prefer_rust
            and totals["omitted"]
            and totals["exact"] == totals["omitted"]
            and totals["controls"]
            == totals["changed_unverified"]
            == totals["missing_unavailable"]
            == len(rows)
        ),
        reproduction_command=f"python -m benchmarks.source_recovery{flag} --verify benchmarks/results/{name}",
        limitations=[
            "One size-bounded repository snapshot. Chunks within files are dependent.",
            "Recovery requires a saved bundle and a known chunk ID.",
            "No generated answers, task success, cost savings or competitive ranking measured.",
        ],
        schema="entroly.source-recovery.v1",
        corpus=REF,
        entroly=__version__,
        tiktoken=version("tiktoken"),
        native=version("entroly-core") if prefer_rust else None,
        query=QUERY,
        budget=BUDGET,
        chunking=dict(**CHUNKING, prefer_rust=prefer_rust),
        candidates=len(candidates),
        files=len(rows),
        totals=totals,
        results=rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        help="Write a new result instead of verifying the committed one",
    )
    parser.add_argument(
        "--python-only", action="store_true", help="Check the fallback separately"
    )
    parser.add_argument(
        "--verify", type=Path, help="Check a specific report and checksum"
    )
    args = parser.parse_args()
    if args.verify and args.out:
        parser.error("Use either --verify or --out")
    artifact = RESULT
    if args.python_only:
        artifact = RESULT.with_name("source_recovery_python.json")
    artifact = args.verify or artifact
    report = run(prefer_rust=not args.python_only)
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))
    if args.out:
        if (
            args.out.exists()
            or args.out.with_suffix(args.out.suffix + ".sha256").exists()
        ):
            parser.error("Choose a new output filename")
        write_artifact(args.out, report)
    elif not artifact_checksum_matches(artifact) or report != json.loads(
        artifact.read_bytes()
    ):
        raise SystemExit(
            "Replay differs from the recorded result. Inspect a new --out file."
        )
    else:
        print("Verified all recorded file rows.")


if __name__ == "__main__":
    main()
