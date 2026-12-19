"""A query-conditioned excerpt must not be labelled as a whole file.

QCCR returns one synthetic fragment per file holding the sentences it judged
relevant. It drops lines even when the file fits the budget -- here the
closing braces of `withRetry` and the `dbUrl` assignment -- yet the proxy's
context report called every such fragment "(Full)", so the model was told it
had complete files.
"""

from __future__ import annotations

import pytest

pytest.importorskip("entroly_core")

from entroly.proxy_transform import build_context_report, format_context_block  # noqa: E402
from entroly.qccr import select  # noqa: E402

APP_JS = (
    "// Express-like retry handler\n"
    "const RETRY_LIMIT = 3;\n"
    'const dbUrl = "postgres://app:[REDACTED:url_password]@db.internal:5432/app";\n'
    "export function withRetry(fn) {\n"
    "  return async (...args) => {\n"
    "    for (let i = 0; i < RETRY_LIMIT; i++) {\n"
    "      try { return await fn(...args); } catch (e) { if (i === RETRY_LIMIT - 1) throw e; }\n"
    "    }\n"
    "  };\n"
    "}\n"
)


def _selected():
    fragments = [
        {"source": "file:web/app.js", "content": APP_JS, "token_count": 90},
        {"source": "file:src/auth.py", "content": "import hashlib\n\ndef verify(pw):\n    return pw\n", "token_count": 20},
    ]
    return select(fragments, 2000, "where is the payment retry logic")


def test_qccr_marks_fragments_that_drop_source_lines():
    selected = _selected()
    by_source = {f["source"]: f for f in selected}
    app = by_source["file:web/app.js"]
    kept = {line.strip() for line in app["content"].splitlines() if line.strip()}
    original = {line.strip() for line in APP_JS.splitlines() if line.strip()}
    assert app["excerpt"] is (not original <= kept)
    for fragment in selected:
        assert isinstance(fragment["excerpt"], bool)


def test_report_and_headings_say_excerpt_instead_of_full():
    selected = _selected()
    excerpts = [f for f in selected if f["excerpt"]]
    if not excerpts:
        pytest.skip("this engine build kept every line; nothing to label")
    name = excerpts[0]["source"].rsplit("/", 1)[-1]
    report = build_context_report(selected, None)
    assert f"{name} (Excerpt)" in report
    assert f"{name} (Full)" not in report
    block = format_context_block(selected, [], [], None)
    assert "excerpt: lines omitted" in block


def test_whole_fragments_keep_the_full_label():
    fragment = {"source": "file:src/x.py", "content": "def x():\n    return 1\n", "token_count": 5, "excerpt": False}
    assert "x.py (Full)" in build_context_report([fragment], None)
