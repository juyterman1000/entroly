"""Credentials never reach an agent's prompt, an index, or a receipt.

Before this guard, the prompt hook selected a tracked ``config.py`` and
injected its API key, AWS key, GitHub token and database password into the
agent's context, which the agent sends to its model provider.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from entroly.auto_index import _read_index_file, discover_project_files
from entroly.context_receipts.ingest import read_documents_from_path
from entroly.secret_guard import is_secret_filename, redact_secrets

CANARY = "SECRETCANARY"
SECRETS = {
    "anthropic_key": 'K = "sk-ant-api03-' + CANARY + 'abcdefghijklmnopqrstuvwxyz0123"',
    "openai_key": 'K = "sk-proj-' + CANARY + 'abcdefghijklmnopqrstuvwxyz0123456789"',
    "aws_access_key": 'K = "AKIA' + "SECRETCANARY1234"[:16] + '"',
    "github_token": 'K = "ghp_' + CANARY + '0123456789abcdefghijklmnopq"',
    "stripe_key": "K = 'sk_live_" + CANARY + "1234567890'",
    "slack_token": 'K = "xoxb-' + CANARY + '-123456789"',
    "url_password": 'DB = "postgres://admin:' + CANARY + 'pw@db.internal:5432/prod"',
    "private_key": "-----BEGIN RSA PRIVATE KEY-----\nMII" + CANARY + "\n-----END RSA PRIVATE KEY-----",
    "credential_literal": 'db_password = "' + CANARY + 'hunter2"',
}


@pytest.mark.parametrize("kind", sorted(SECRETS))
def test_each_known_secret_format_is_replaced(kind):
    redacted, summary = redact_secrets(SECRETS[kind] + "\n")
    assert CANARY not in redacted and "SECRETCANARY1234"[:16] not in redacted
    assert dict(summary.counts).get(kind, 0) >= 1


@pytest.mark.parametrize(
    "line",
    [
        'tokenizer = "o200k_base_tokenizer"',
        'max_tokens = "4096abcdef"',
        'tokens_used = "1234567890"',
        'password = input("Password: ")',
        'token = request.headers["Authorization"]',
        'api_key = "your-api-key-here"',
        'API_KEY = "${API_KEY}"',
        'passwordHint = "remember the dog"',
        "def retry(limit=5):\n    return limit",
        # Each of these was redacted by an earlier draft, measured on this repo.
        '"token_accounting": "entroly.tokens.count_tokens"',
        '"api_key_env": "ANTHROPIC_API_KEY"',
        "credentials: 'same-origin'",
        "        token_budget=token_budget,",
        "CONTROL_TOKEN = _load_control_token()",
        'SIGNING_KEY_ENV = "ENTROLY_PROOF_SIGNING_KEY"',
        '"token_count_source": "caller_supplied_unverified"',
        "PASS=$((PASS+1))",
        'url = "http://localhost:11434@example.com"',
        'url = "https://user:pass@host"',
        'aws_key = "AKIAIOSFODNN7EXAMPLE"',
        "bypass = 'abcdef123456'",
    ],
)
def test_ordinary_code_is_left_alone(line):
    redacted, summary = redact_secrets(line)
    assert redacted == line
    assert summary.total == 0


def test_summary_never_carries_the_secret():
    _, summary = redact_secrets(SECRETS["anthropic_key"])
    assert CANARY not in repr(summary)


@pytest.mark.parametrize(
    ("name", "secret"),
    [
        (".env", True), (".env.local", True), (".env.example", False),
        ("server.pem", True), ("id_rsa", True), ("config/.npmrc", True),
        ("credentials.json", True), ("config.py", False), ("README.md", False),
    ],
)
def test_credential_filenames(name, secret):
    assert is_secret_filename(name) is secret


def _project(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "config.py").write_text(
        "\n".join(SECRETS[k] for k in ("anthropic_key", "aws_access_key", "url_password"))
        + "\nRETRY_LIMIT = 5\n",
        encoding="utf-8",
    )
    (root / "payments.py").write_text("def retry():\n    return 1\n", encoding="utf-8")
    (root / ".env").write_text("STRIPE_SECRET_KEY=sk_live_" + CANARY + "1234567890\n", encoding="utf-8")
    return root


def test_auto_index_never_reads_credential_files_or_secret_values(tmp_path):
    root = _project(tmp_path)
    files, _ = discover_project_files(str(root))
    assert ".env" not in files
    content, _, reason = _read_index_file(str(root), "config.py")
    assert reason is None
    assert CANARY not in content and "RETRY_LIMIT = 5" in content
    assert _read_index_file(str(root), ".env")[2] == "credential_file"


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_git_discovery_drops_untracked_credential_files(tmp_path):
    root = _project(tmp_path)
    subprocess.run(["git", "-C", str(root), "init", "-q"], check=True)
    files, how = discover_project_files(str(root))
    assert how == "git"
    assert ".env" not in files and "config.py" in files


def test_receipt_ingest_replaces_secret_values(tmp_path):
    root = _project(tmp_path)
    documents = dict(read_documents_from_path(root))
    assert all(CANARY not in text for text in documents.values())
    assert not any(Path(name).name == ".env" for name in documents)


def test_prompt_hook_never_injects_secrets(tmp_path, monkeypatch):
    pytest.importorskip("entroly_core")
    from entroly.agent_activation import run_hook

    root = _project(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ENTROLY_NO_DOCKER", "1")
    out = run_hook(
        {
            "session_id": "s",
            "transcript_path": str(tmp_path / "t.jsonl"),
            "cwd": str(root),
            "hook_event_name": "UserPromptSubmit",
            "prompt": "where is the api key and retry limit configured?",
        },
        host="claude",
        state_dir=tmp_path / "state",
    )
    assert CANARY not in out["hookSpecificOutput"]["additionalContext"]
    for path in tmp_path.rglob("*"):
        if path.is_file() and path.parent.name != "proj":
            assert CANARY not in path.read_text(encoding="utf-8", errors="ignore"), path


@pytest.mark.parametrize(
    "text",
    [
        "DB_PASSWORD=Sup3rS3cretValue",
        "export GITHUB_TOKEN=abcdefgh12345678",
        "database:\n  password: Sup3rS3cretValue\n",
        'api_key: str = "Sup3rS3cretValue"',
        "authToken: 'Sup3rS3cretValue'",
        'AWS_SECRET_ACCESS_KEY = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYzz1234"',
        "postgres://admin:s3cr3tpw@db.internal:5432/prod",
    ],
)
def test_config_and_env_style_secrets_are_replaced(text):
    redacted, summary = redact_secrets(text)
    assert summary.total >= 1
    assert "Sup3rS3cretValue" not in redacted and "s3cr3tpw" not in redacted
    assert "abcdefgh12345678" not in redacted and "wJalrXUtnFEMI" not in redacted


@pytest.mark.parametrize(
    "text",
    [
        "a" * 200_000 + "!",
        "a." * 100_000,
        "ab+" * 50_000 + "://",
        ('x = "' + "a" * 600) * 300,
        "token:" * 50_000,
        "password" + " " * 100_000 + "x",
        "-----BEGIN RSA PRIVATE KEY-----" + "A" * 200_000,
    ],
)
def test_redaction_time_is_linear_on_hostile_input(text):
    # An earlier draft nested one repetition inside another and needed seconds
    # for a 26-character identifier; indexing runs this on every file.
    import time

    started = time.perf_counter()
    redact_secrets(text)
    assert time.perf_counter() - started < 2.0


@pytest.mark.parametrize("kind", sorted(SECRETS))
def test_redaction_is_idempotent(kind):
    once, _ = redact_secrets(SECRETS[kind])
    twice, summary = redact_secrets(once)
    assert twice == once
    assert summary.total == 0
