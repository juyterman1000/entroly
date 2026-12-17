"""The Python and Node secret guards give one answer, and the read guard agrees.

`entroly/secret_guard.py` serves the Python package; `entroly-wasm/js/
secret_guard.js` serves the Node runtime that the agent plugins run by default;
`scripts/entroly-read-guard.mjs` asks or blocks before an agent opens a
credential file. A rule that drifts in one of them reopens a leak on that path,
so every rule is checked against the same inputs here.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from entroly.secret_guard import is_secret_filename, redact_secrets

ROOT = Path(__file__).resolve().parents[1]
GUARD_JS = ROOT / "entroly-wasm" / "js" / "secret_guard.js"
AUTO_INDEX_JS = ROOT / "entroly-wasm" / "js" / "auto_index.js"
READ_GUARD = ROOT / "scripts" / "entroly-read-guard.mjs"
CANARY = "SECRETCANARY"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

NODE_REDACT = r"""
const fs = require('fs');
const g = require(process.argv[1]);
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify({
  texts: input.texts.map((t) => { const r = g.redactSecrets(t); return [r.text, r.counts]; }),
  names: input.names.map((n) => g.isSecretFilename(n)),
}));
"""

NAMES = [
    ".env", ".env.local", ".env.production", ".env.example", ".env.sample", ".env.template",
    ".env.dist", ".env.example.bak", "config/.env", "a\\b\\.env", ".ENV", "env", "my.env",
    "server.pem", "SERVER.PEM", "tls.key", "store.jks", "app.keystore", "cert.p12", "cert.pfx",
    "id_rsa", "id_rsa.pub", "id_ed25519", "id_ecdsa", "id_dsa", ".netrc", ".npmrc", ".pypirc",
    ".pgpass", ".git-credentials", ".htpasswd", "credentials", "credentials.json",
    "service-account.json", "config.py", "README.md", "keys.py", "secrets.yaml", "key", "",
]


def _fragment_fuzz(rng: random.Random, count: int) -> list[str]:
    frags = [
        "password", "PASSWORD", "db_password", "authToken", "api_key", "x-api-key", "secret",
        "SECRET_KEY", "tokenizer", "=", ": ", " = ", ":=", '"', "'", "`", "\n", "\r\n", "\r",
        "\u2028", "\u00a0", "\t", " ", "export ", "- ", "Sup3rS3cretValue", "hunter2hunter2",
        "abc", "\u017fecret", "\u212aey", "sk-ant-api03-", "sk-proj-", "AKIA", "EXAMPLE", "ghp_",
        "xoxb-", "AIza", "eyJ", ".", "https://", "postgres://", "user", ":", "@", "host",
        "11434", "Bearer ", "Basic ", "AccountKey=", "${PW}", "...", "changeme", "[REDACTED:x]",
        "-----BEGIN RSA PRIVATE KEY-----", "-----END RSA PRIVATE KEY-----", "0123456789abcdef",
        "ABCDEFGHIJKLMNOP", "qrstuvwxyz", "_", "-", "\u00e9", "\u65e5\u672c",
        ";Password=", "Pwd=", "&password=", "?pwd=", "%40", "%(pw)s", "$x", "{{pw}}",
        "X9K2M4P7Q1Z8", "correct-horse-battery-staple", ",",
    ]
    return ["".join(rng.choice(frags) for _ in range(rng.randint(1, 30))) for _ in range(count)]


def _structured_fuzz(rng: random.Random, count: int) -> list[str]:
    names = ["password", "db_password", "DB_PASSWORD", "authToken", "api_key", "apiKey",
             "x-api-key", "AWS_SECRET_ACCESS_KEY", "client_secret", "passphrase", "dsn",
             "token", "tokenizer", "max_tokens", "api_key_env", "bypass", "passwordHint", "x"]
    values = ["Sup3rS3cretValue", "hunter2hunter2", "ANTHROPIC_API_KEY", "same-origin",
              "changeme", "${API_KEY}", "sk-ant-api03-...", "wJalrXUtnFEMI/K7MDENG",
              "UPPERlower", "plainwords", "./path/to", "\u017fecretVALUE1",
              "X9K2M4P7Q1Z8", "P@ss$w0rd!2024", "correct-horse-battery-staple",
              "abc,DEF123gh", "p%40ssw0rd99", "%(pw)s", "$(cat pw)", "MY_SECRET_2"]
    seps = ["=", " = ", ": ", ":", ":=", ": str = ", " : Optional[str] = ", "\t=\t"]
    ends = ["\n", "\r\n", "\r", "", " \n", "\u2028", ",\n"]
    pre = ["", "  ", "export ", "- ", "\t", "# ", "{"]
    out = []
    for _ in range(count):
        quote = rng.choice(['"', "'", ""])
        name_quote = rng.choice(["", '"'])
        line = (rng.choice(pre) + name_quote + rng.choice(names) + name_quote + rng.choice(seps)
                + quote + rng.choice(values) + quote + rng.choice(ends))
        if rng.random() < 0.3:
            line = (rng.choice(["https://", "postgres://"]) + rng.choice(["user", "a"]) + ":"
                    + rng.choice(values + ["11434", "pass"]) + "@host " + line)
        if rng.random() < 0.2:
            line = ("Server=db;" + rng.choice(["Password=", "Pwd=", "password = "])
                    + rng.choice(values) + rng.choice([";", '"', "\n", ""]) + line)
        if rng.random() < 0.2:
            line = rng.choice(["Authorization: Bearer ", "Basic "]) + rng.choice(values) + "\n" + line
        out.append(line)
    return out


def _package_sources() -> list[str]:
    texts = []
    for path in sorted((ROOT / "entroly").rglob("*.py")):
        try:
            texts.append(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            continue
    return texts


def _node_redact(texts: list[str], names: list[str]) -> dict:
    result = subprocess.run(
        ["node", "-e", NODE_REDACT, str(GUARD_JS)],
        input=json.dumps({"texts": texts, "names": names}),
        capture_output=True, text=True, timeout=120, check=True,
    )
    return json.loads(result.stdout)


def test_python_and_node_redact_identically():
    rng = random.Random(20261216)
    texts = _fragment_fuzz(rng, 1500) + _structured_fuzz(rng, 1500) + _package_sources()
    node = _node_redact(texts, [])["texts"]
    redacting = 0
    for index, (text, (node_text, node_counts)) in enumerate(zip(texts, node)):
        python_text, summary = redact_secrets(text)
        redacting += summary.total > 0
        assert python_text == node_text, f"case {index}: {text[:200]!r}"
        assert dict(summary.counts) == node_counts, f"case {index}: {text[:200]!r}"
    assert redacting > 500  # the corpus must exercise the rules, not only pass through


MISSED_SHAPES = [
    'DB_PASSWORD = "X9K2M4P7Q1Z8"',
    'api_key = "A1B2C3D4E5F60718293A4B5C6D7E8F90"',
    'db_password = "P@ss$w0rd!2024"',
    "DATABASE_URL = postgres://app:p%40ssw0rd99@db.internal:5432/app",
    'password = "correct-horse-battery-staple"',
    'SECRET_KEY="ab$cd12345678"',
    'password = "abc,DEF123gh"',
    'conn_str = "Server=x;Password=Abc12345xyz;"',
    "Server=db;Database=app;Pwd=Abc12345xyz",
]
STILL_LEFT_ALONE = [
    'token = "${GITHUB_TOKEN}"', 'api_key = "$OPENAI_API_KEY"', 'API_KEY = "OPENAI_API_KEY"',
    'password = "{{ vault_password }}"', 'secret = "%(secret)s"', 'password = "$(cat /run/pw)"',
    'SECRET_KEY = "SECRET_KEY_2"', 'mode = "correct-horse-battery-staple"',
    'secret = "some-plain-words"', "postgres://user:${DB_PASS}@db:5432/x", "postgres://u:%s@h/x",
    'conn = "Server=x;Password={pw};"', "connect(password=pw)", '"http://localhost:11434\\\\@example.com"',
]


def test_shapes_the_first_policy_missed_are_redacted_by_both_runtimes():
    node = _node_redact(MISSED_SHAPES + STILL_LEFT_ALONE, [])["texts"]
    for index, text in enumerate(MISSED_SHAPES + STILL_LEFT_ALONE):
        python_text, summary = redact_secrets(text)
        assert python_text == node[index][0], text
        if index < len(MISSED_SHAPES):
            assert summary.total == 1, text
            for secret in ("X9K2M4P7Q1Z8", "A1B2C3D4E5F6", "P@ss", "p%40ss", "horse", "ab$cd",
                           "DEF123", "Abc12345xyz"):
                assert secret not in python_text, text
        else:
            assert summary.total == 0, (text, python_text)


def test_python_and_node_agree_on_credential_filenames():
    node = _node_redact([], NAMES)["names"]
    assert node == [is_secret_filename(name) for name in NAMES]


def _guard(payload: object, host: str = "claude", env: dict | None = None) -> dict | None:
    result = subprocess.run(
        ["node", str(READ_GUARD), "--host", host],
        input=payload if isinstance(payload, str) else json.dumps(payload),
        capture_output=True, text=True, timeout=30,
        env={**os.environ, **(env or {})},
    )
    assert result.returncode == 0
    return json.loads(result.stdout) if result.stdout.strip() else None


def _read(path: str) -> dict:
    return {"hook_event_name": "PreToolUse", "tool_name": "Read", "tool_input": {"file_path": path}}


@pytest.mark.parametrize("name", [n for n in NAMES if n])
def test_read_guard_agrees_with_python_on_filenames(name):
    decision = _guard(_read("/project/" + name))
    assert (decision is not None) is is_secret_filename(name)


def test_read_guard_asks_on_claude_and_denies_on_codex():
    claude = _guard(_read("/p/.env"), "claude")["hookSpecificOutput"]
    codex = _guard({"hook_event_name": "PreToolUse", "tool_name": "Bash",
                    "tool_input": {"command": ["cat", ".env.local"]}}, "codex")["hookSpecificOutput"]
    assert claude["hookEventName"] == "PreToolUse" and claude["permissionDecision"] == "ask"
    assert codex["permissionDecision"] == "deny"
    assert "ENTROLY_ALLOW_CREDENTIAL_READS" in codex["permissionDecisionReason"]


@pytest.mark.parametrize(
    ("tool", "tool_input", "guarded"),
    [
        ("Bash", {"command": "cat .env* | grep KEY"}, True),
        ("Bash", {"command": "less ~/.ssh/id_rsa"}, True),
        ("Bash", {"command": "pytest tests/ -q"}, False),
        ("Grep", {"pattern": "KEY", "glob": "**/*.pem"}, True),
        ("Grep", {"pattern": "KEY", "path": "src"}, False),
        ("NotebookRead", {"notebook_path": "/p/credentials.json"}, True),
        ("mcp__fs__read_file", {"path": "/p/.npmrc"}, True),
        ("Write", {"file_path": "/p/.env", "content": "X=1"}, False),
        ("Read", {"file_path": "/p/.env.example"}, False),
    ],
)
def test_read_guard_tools(tool, tool_input, guarded):
    payload = {"hook_event_name": "PreToolUse", "tool_name": tool, "tool_input": tool_input}
    assert (_guard(payload) is not None) is guarded


def _bash(command: object, host: str = "codex") -> bool:
    payload = {"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": command}}
    return _guard(payload, host) is not None


# Codex turns every match into a hard deny, so a command that only names a
# credential file (writes it, leaves it out, mentions it in a message) must pass.
@pytest.mark.parametrize(
    "command",
    [
        "echo .env >> .gitignore",
        "cp .env.example .env",
        'git commit -m "remove leaked credentials"',
        "grep -rn TODO --exclude=.env .",
        "openssl genrsa -out server.key 2048",
        "touch .env",
        "rm -f id_rsa",
        "chmod 600 ~/.ssh/id_rsa",
        "printf 'KEY=x\\n' > .env",
        "rg TODO -g '!.env'",
        "curl -o server.pem https://example.com/ca",
        "echo done >&2 && ls",
        ["bash", "-lc", "echo .env >> .gitignore"],
        ["git", "commit", "-m", "rotate credentials"],
    ],
)
def test_read_guard_lets_commands_that_do_not_read_credentials_through(command):
    assert not _bash(command)


@pytest.mark.parametrize(
    "command",
    [
        "cp .env .env.bak",
        "openssl rsa -in server.key -noout",
        "cat < .env",
        "FOO=1 sudo cat .npmrc",
        "bash -c 'cat .env'",
        'docker exec app sh -c "cat .env"',
        'cat "my dir/.env"',
        "git diff .env",
        "source .env",
        "x=1; cat .env",
        "cat $(echo .env)",
        "cat <<EOF\n.env\nEOF",
        ["bash", "-lc", "cat .env | head"],
    ],
)
def test_read_guard_still_stops_commands_that_read_credentials(command):
    assert _bash(command)


def test_read_guard_opt_out_and_bad_input_stay_silent():
    assert _guard(_read("/p/.env"), env={"ENTROLY_ALLOW_CREDENTIAL_READS": "1"}) is None
    assert _guard("not json") is None
    assert _guard({"hook_event_name": "UserPromptSubmit", "prompt": "cat .env"}) is None


def test_read_guard_is_registered_and_shipped_everywhere():
    claude = json.loads((ROOT / "hooks" / "hooks.json").read_text(encoding="utf-8"))
    [entry] = claude["hooks"]["PreToolUse"]
    assert set(entry["matcher"].split("|")) == {"Read", "Grep", "Bash", "NotebookRead"}
    assert entry["hooks"][0]["command"].endswith("entroly-read-guard.mjs\" --host claude")
    codex_paths = [ROOT / "integrations" / "codex" / "entroly", ROOT / "entroly" / "npm-alias"]
    for base in codex_paths:
        codex = json.loads((base / "hooks" / "hooks.json").read_text(encoding="utf-8"))
        [entry] = codex["hooks"]["PreToolUse"]
        assert entry["matcher"] == "Bash"
        assert entry["hooks"][0]["command"].endswith("entroly-read-guard.mjs\" --host codex")
        assert (base / "scripts" / "entroly-read-guard.mjs").read_bytes() == READ_GUARD.read_bytes()
    npm_alias = json.loads((ROOT / "entroly" / "npm-alias" / "package.json").read_text(encoding="utf-8"))
    assert "scripts/entroly-read-guard.mjs" in npm_alias["files"]
    wasm = json.loads((ROOT / "entroly-wasm" / "package.json").read_text(encoding="utf-8"))
    assert "js/secret_guard.js" in wasm["files"]


NODE_INDEX = r"""
const { autoIndex } = require(process.argv[1]);
const ingested = {};
const engine = {
  ingest: (content, source) => { ingested[source] = content; },
  fragment_count: () => Object.keys(ingested).length,
  optimize: () => ({}),
};
autoIndex(engine, process.argv[2], true, { maxFiles: 50 });
process.stdout.write(JSON.stringify(ingested));
"""


def test_node_indexer_skips_credential_files_and_redacts_values(tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    (project / "config.js").write_text(
        'const ANTHROPIC_API_KEY = "sk-ant-api03-' + CANARY + 'abcdefghijklmnop0123";\n'
        "module.exports = { RETRY_LIMIT: 5 };\n",
        encoding="utf-8",
    )
    (project / ".env").write_text("STRIPE_SECRET_KEY=sk_live_" + CANARY + "1234567890\n", encoding="utf-8")
    result = subprocess.run(
        ["node", "-e", NODE_INDEX, str(AUTO_INDEX_JS), str(project)],
        capture_output=True, text=True, timeout=60, check=True,
    )
    ingested = json.loads(result.stdout)
    assert set(ingested) == {"file:config.js"}
    assert CANARY not in ingested["file:config.js"]
    assert "RETRY_LIMIT: 5" in ingested["file:config.js"]
