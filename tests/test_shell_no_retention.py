"""Shell projection preserves unknown evidence and never reads/writes a store."""
from pathlib import Path

import pytest

from entroly.shell_hook import compress_shell_output, recover_shell_output


def test_unknown_middle_evidence_and_exact_line_endings_survive():
    text = "\r\n".join([f"record {i}" for i in range(100)]) + "\r\n"
    result, original, kept, handle = compress_shell_output(text, max_lines=5)
    assert result == text and original == kept == 100 and handle is None


def test_progress_reduction_is_disclosed_and_does_not_use_files(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("unexpected storage access")
    text = "".join(f"Receiving objects: {i}% ({i}/100), 2.00 MiB\n" for i in range(1, 100))
    text += "fatal: middle evidence\nReceiving objects: 100% (100/100), done.\n"
    with monkeypatch.context() as mp:
        for method in ("mkdir", "open", "read_text", "write_text", "exists"):
            mp.setattr(Path, method, deny)
        result, original, kept, handle = compress_shell_output(text, max_lines=5)
        assert recover_shell_output("../old") is None
    assert "fatal: middle evidence" in result
    assert "100% (100/100), done." in result
    assert "no stored copy" in result
    assert original > kept and handle is None
