"""Test the source recovery benchmark's oracle, denominator and checked-in rows."""

import json
from pathlib import Path

import pytest

from benchmarks import source_recovery as bench


def test_oracle_requires_original_utf8_range_even_if_sdk_verifies():
    raw = "x\r\n\u03c0\r\n".encode()
    chunk = dict(chunk_id="abc", source_path="demo.py", byte_start=3, byte_end=5)
    row = dict(
        **chunk,
        verified=True,
        verification_level="exact_utf8_bytes",
        status="recovered",
        source_sha256=bench.digest(raw),
        fragment_sha256=bench.digest(raw[3:5]),
        text="\u03c0",
    )
    assert bench.exact(row, chunk, raw)
    for key, value in [
        ("text", "x"),
        ("byte_end", 4),
        ("verified", False),
        ("verification_level", "legacy_normalized_text"),
        ("source_path", "other.py"),
    ]:
        assert not bench.exact({**row, key: value}, chunk, raw)


def test_real_sdk_counts_beyond_listing_and_checks_negative_controls():
    source = "".join(f"def f_{i}():\n    return {i}\n\n" for i in range(600))
    row = bench.measure("example.py", source.encode(), prefer_rust=False)
    assert row["omitted"] > row["listed"] > 0
    assert row["exact"] == row["omitted"] == row["chunks"] - row["selected"]
    assert row["changed_unverified"] == row["missing_unavailable"] == 1


@pytest.mark.parametrize(
    "native,omitted,listed,empty", [(True, 9469, 6098, 120), (False, 11623, 6341, 140)]
)
def test_published_numbers_match_file_rows(native, omitted, listed, empty):
    path = (
        bench.RESULT
        if native
        else bench.RESULT.with_name("source_recovery_python.json")
    )
    assert bench.artifact_checksum_matches(path)
    report = json.loads(path.read_bytes())
    assert report["headline_eligible"] is native
    assert report["harness_sha256"] == bench.portable_text_sha256(Path(bench.__file__))
    rows = report["results"]
    assert report["corpus"] == bench.REF
    assert report["chunking"] == dict(**bench.CHUNKING, prefer_rust=native)
    assert report["budget"] == bench.BUDGET and report["query"] == bench.QUERY
    assert len({r["path"] for r in rows}) == len(rows) == report["files"] == 340
    assert sum(not r["selected"] for r in rows) == empty
    for row in rows:
        assert row["path"].startswith(bench.ROOTS) and row["path"].endswith(
            bench.SUFFIXES
        )
        assert 4096 <= row["source_bytes"] <= 32768
        assert 0 < row["listed"] <= row["omitted"]
        assert row["omitted"] == row["chunks"] - row["selected"] == row["exact"]
        assert (
            row["controls"]
            == row["changed_unverified"]
            == row["missing_unavailable"]
            == 1
        )
    totals = report["totals"]
    assert all(sum(r[k] for r in rows) == v for k, v in totals.items())
    assert totals["exact"] == omitted and totals["listed"] == listed
    assert totals["store_bytes"] == (24637190 if native else 26047266)
    assert totals["source_bytes"] == 4848096
