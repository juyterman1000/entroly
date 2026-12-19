"""Keep credentials out of anything Entroly reads from a project.

Entroly reads project files and hands selected text to coding agents, which
send it to a model provider. A tracked ``config.py`` holding an API key used to
reach the provider verbatim through the prompt hook. This module is the one
place that decides:

* which files are never read, because by convention they hold credentials;
* which values inside an otherwise ordinary file are replaced before indexing.

Redaction is deliberately conservative about *what counts as a secret value*
(known token formats, private-key blocks, URL passwords, authorization headers,
connection-string passwords,
and values assigned to credential-named variables) so ordinary code keeps its
meaning. It is a pattern match, not a proof: a secret in an unrecognised format
can pass. Matched text is never logged or stored; only the kind and a count are
kept.

``entroly-wasm/js/secret_guard.js`` implements the same rules for the Node
runtime. The patterns avoid ``\\s``, ``\\w``, ``\\d`` and ``\\b`` and compile
with ``re.ASCII``, because those differ between Python and JavaScript;
``tests/test_secret_guard_cross_runtime.py`` requires identical output.

Every pattern is linear in its input: no repetition is nested inside another
and every free-running repetition is bounded. Redaction runs on every indexed
file, so a backtracking blow-up would hang indexing.

Change ``REDACTION_POLICY`` whenever the rules change. Persisted indexes are
stamped with it, and an index built under another policy is discarded instead
of being served.
"""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

REDACTION_POLICY = "entroly.secret-guard.v2"

SECRET_FILENAMES = frozenset({
    ".netrc",
    ".npmrc",
    ".pgpass",
    ".pypirc",
    ".git-credentials",
    ".htpasswd",
    "credentials",
    "credentials.json",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    "id_rsa",
    "service-account.json",
})
SECRET_SUFFIXES = (".jks", ".key", ".keystore", ".p12", ".pem", ".pfx")
TEMPLATE_SUFFIXES = (".example", ".sample", ".template", ".dist")


def is_secret_filename(name: str) -> bool:
    """Return True for files that hold credentials by convention."""
    base = name.replace("\\", "/").rsplit("/", 1)[-1].lower()
    if base in SECRET_FILENAMES or base.endswith(SECRET_SUFFIXES):
        return True
    # .env, .env.local, .env.production -- but not .env.example templates.
    if base == ".env" or base.startswith(".env."):
        return not base.endswith(TEMPLATE_SUFFIXES)
    return False


_F = re.ASCII
_W = r"A-Za-z0-9_"            # an ASCII word character
_SP = r" \t\r\n\f\v"          # ASCII whitespace
_START = r"(?<![" + _W + r"])"  # replaces \b before a token
_END = r"(?![" + _W + r"])"     # replaces \b after a token
# Line boundaries that treat \n and \r alike in both runtimes, so CRLF files
# match too. Python's MULTILINE $ ignores a \r; JavaScript's m flag does not.
_LINE_START = r"(?<![^\r\n])"
_LINE_END = r"(?=[\r\n]|(?![\s\S]))"

# Known credential formats. Each is anchored on a literal prefix.
_TOKEN_RULES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (kind, re.compile(pattern, _F | flags))
    for kind, pattern, flags in (
        ("private_key",
         r"-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]{0,40}PRIVATE KEY-----", 0),
        ("anthropic_key", _START + r"sk-ant-[A-Za-z0-9_\-]{20,512}", 0),
        ("openai_key", _START + r"sk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{32,512}", 0),
        ("stripe_key", _START + r"(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,256}", 0),
        ("stripe_webhook_secret", _START + r"whsec_[A-Za-z0-9]{24,128}", 0),
        # AWS documentation keys end in EXAMPLE and are left as written.
        ("aws_access_key", _START + r"(?:AKIA|ASIA)(?![0-9A-Z]{9}EXAMPLE" + _END + r")[0-9A-Z]{16}" + _END, 0),
        ("github_token", _START + r"(?:gh[pousr]_[A-Za-z0-9]{30,255}|github_pat_[A-Za-z0-9_]{40,255})", 0),
        ("gitlab_token", _START + r"gl(?:pat|ptt|dt|rt)-[A-Za-z0-9_\-]{20,255}", 0),
        ("slack_token", _START + r"xox[abprs]-[A-Za-z0-9\-]{10,255}", 0),
        ("slack_token", _START + r"xapp-[0-9]-[A-Za-z0-9\-]{10,255}", 0),
        ("slack_webhook", r"hooks\.slack\.com/services/[A-Za-z0-9_/]{20,128}", 0),
        ("discord_webhook", r"discord(?:app)?\.com/api/webhooks/[0-9]{5,32}/[A-Za-z0-9_\-]{20,128}", 0),
        ("google_api_key", _START + r"AIza[0-9A-Za-z_\-]{35}" + _END, 0),
        ("google_oauth_secret", _START + r"GOCSPX-[A-Za-z0-9_\-]{20,64}", 0),
        ("huggingface_token", _START + r"hf_[A-Za-z0-9]{30,255}" + _END, 0),
        ("npm_token", _START + r"npm_[A-Za-z0-9]{36}" + _END, 0),
        ("pypi_token", _START + r"pypi-AgEIcHlwaS5vcmc[A-Za-z0-9_\-]{50,512}", 0),
        ("sendgrid_key", _START + r"SG\.[A-Za-z0-9_\-]{20,24}\.[A-Za-z0-9_\-]{40,50}", 0),
        ("twilio_key", _START + r"SK[0-9a-f]{32}" + _END, 0),
        ("mailgun_key", _START + r"key-[0-9a-zA-Z]{32}" + _END, 0),
        ("digitalocean_token", _START + r"do[opr]_v1_[a-f0-9]{64}" + _END, 0),
        ("shopify_token", _START + r"shp(?:at|ca|pa|ss)_[a-fA-F0-9]{32}" + _END, 0),
        ("groq_key", _START + r"gsk_[A-Za-z0-9]{40,128}" + _END, 0),
        ("xai_key", _START + r"xai-[A-Za-z0-9]{40,128}" + _END, 0),
        ("perplexity_key", _START + r"pplx-[A-Za-z0-9]{40,128}" + _END, 0),
        ("replicate_token", _START + r"r8_[A-Za-z0-9]{37}" + _END, 0),
        ("linear_key", _START + r"lin_api_[A-Za-z0-9]{40}" + _END, 0),
        ("notion_token", _START + r"(?:secret_[A-Za-z0-9]{43}|ntn_[A-Za-z0-9]{40,64})" + _END, 0),
        ("postman_key", _START + r"PMAK-[a-f0-9]{24}-[a-f0-9]{34}" + _END, 0),
        ("databricks_token", _START + r"dapi[a-f0-9]{32}(?:-[0-9])?" + _END, 0),
        ("grafana_token", _START + r"(?:glsa_[A-Za-z0-9]{32}_[A-Fa-f0-9]{8}|glc_[A-Za-z0-9+/]{32,400}={0,2})", 0),
        ("supabase_token", _START + r"sbp_[a-f0-9]{40}" + _END, 0),
        ("vault_token", _START + r"hvs\.[A-Za-z0-9_\-]{24,255}", 0),
        ("age_secret_key", _START + r"AGE-SECRET-KEY-1[0-9A-Z]{58}" + _END, 0),
        ("doppler_token", _START + r"dp\.pt\.[A-Za-z0-9]{40,64}" + _END, 0),
        ("newrelic_key", _START + r"NRAK-[A-Z0-9]{27}" + _END, 0),
        ("jwt", _START + r"eyJ[A-Za-z0-9_\-]{10,4096}\.eyJ[A-Za-z0-9_\-]{10,8192}\.[A-Za-z0-9_\-]{10,4096}", 0),
    )
)

# Rules whose captured group (not the whole match) is the secret.
_URL_PASSWORD = re.compile(
    _START + r"[a-z][a-z0-9+.\-]{0,15}://[^" + _SP + r":/@'\"]{1,128}:([^" + _SP + r"@/'\"]{4,256})@",
    _F,
)
_AUTH_HEADER = re.compile(
    _START + r"(?:[Bb]earer|BEARER|[Bb]asic|BASIC)[ \t]{1,4}([A-Za-z0-9._~+/\-]{16,512}={0,2})" + _END,
    _F,
)
_AZURE_ACCOUNT_KEY = re.compile(r"AccountKey=([A-Za-z0-9+/]{40,128}={0,2})", _F)
# Password=...; / Pwd=... inside a connection string or query string. The key
# must follow a separator or start a line, and the value must end at one, so
# ``f(password=pw)`` and ``password=input()`` are never touched.
_CONN_PASSWORD = re.compile(
    r"(?:(?<=[;\"'&?])|" + _LINE_START + r")[ \t]{0,4}"
    r"(?:[Pp][Aa][Ss][Ss][Ww][Oo][Rr][Dd]|[Pp][Ww][Dd])[ \t]{0,4}=[ \t]{0,4}"
    r"([^;&'\"" + _SP + r"(){}<>\[\]]{4,256})(?=[;&'\"\r\n]|(?![\s\S]))",
    _F,
)

# A name starts after a non-name character, so a long identifier is scanned once.
_NAME = r"(?<![A-Za-z0-9_\-])([A-Za-z_][A-Za-z0-9_\-]{0,63})(?![A-Za-z0-9_\-])"
# name = "literal" / name: str = "literal" / "name": "literal" -- quoted only, so
# `password = input()` and `token = request.headers[...]` are never touched.
_ASSIGNED_LITERAL = re.compile(
    r"[\"']?" + _NAME + r"[\"']?"
    r"([ \t]{0,8}(?::[ \t]{0,8}[A-Za-z_][A-Za-z0-9_\[\].,| ]{0,80}?=|:=|=|:)[ \t]{0,8})"
    r"([\"'])([^\"'" + _SP + r"]{8,512})\3",
    _F,
)
# Dotenv/shell lines: UPPER_NAME=value, no spaces around "=".
_ENV_LINE = re.compile(
    _LINE_START + r"([ \t]{0,16}(?:export[ \t]{1,8})?)([A-Z_][A-Z0-9_]{0,63})="
    r"([^" + _SP + r"#'\"$`]{8,512})[ \t]*" + _LINE_END,
    _F,
)
# YAML/INI lines: name: value or name = value, alone on its line, unquoted.
_CONFIG_LINE = re.compile(
    _LINE_START + r"([ \t]{0,32}(?:-[ \t]{1,8})?)([A-Za-z_][A-Za-z0-9_\-]{0,63})"
    r"([ \t]{0,8}[:=][ \t]{1,8})([^" + _SP + r"#'\"]{8,512})[ \t]*" + _LINE_END,
    _F,
)

# The credential word must END the name at a word boundary: ``db_password``,
# ``authToken``, ``AWS_SECRET_ACCESS_KEY`` and ``client_secret`` qualify;
# ``tokenizer``, ``max_tokens``, ``token_budget``, ``api_key_env`` and
# ``bypass`` do not.
_CREDENTIAL_WORD = re.compile(
    r"(?:pass(?:word|wd|phrase)?|secret|token|api[_\-]?key|apikey|access[_\-]?key|"
    r"secret[_\-]?key|private[_\-]?key|client[_\-]?secret|auth[_\-]?key|"
    r"credentials?|signing[_\-]?key|encryption[_\-]?key|master[_\-]?key|"
    r"connection[_\-]?string|conn[_\-]?str|dsn)$",
    _F | re.IGNORECASE,
)
_UPPER = re.compile(r"[A-Z]", _F)
_LOWER = re.compile(r"[a-z]", _F)
_DIGIT = re.compile(r"[0-9]", _F)


def _is_credential_name(name: str) -> bool:
    match = _CREDENTIAL_WORD.search(name)
    if match is None:
        return False
    start = match.start()
    if start == 0:
        return True
    before, first = name[start - 1], name[start]
    return before in "_-" or (
        (_LOWER.match(before) is not None or _DIGIT.match(before) is not None)
        and _UPPER.match(first) is not None
    )


_PLACEHOLDER = re.compile(
    r"^(?:x{3,}|\*{3,}|changeme|change[_\-]?me|replace[_\-]?me[\s\S]*|your[_\-][\s\S]*|"
    r"example[\s\S]*|dummy[\s\S]*|placeholder[\s\S]*|redacted[\s\S]*|secret|password|"
    r"passwd|pass|none|null|true|false|undefined|todo|tbd)$",
    _F | re.IGNORECASE,
)
_IDENTIFIER_LIKE = tuple(
    re.compile(pattern, _F)
    for pattern in (
        # ENV_VAR_NAME reference: capitals with no digits, or with an underscore.
        # "X9K2M4P7Q1Z8" has digits and no underscore, so it is a value.
        r"^(?:[A-Z][A-Z_]*|[A-Z][A-Z0-9]*_[A-Z0-9_]*)$",
        r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+$",  # dotted.module.path
        r"^[a-z]+(?:[_\-][a-z]+)*$",                        # plain-words / snake_case
        r"^(?:https?|wss?|file)://",                        # a URL
        r"^\.{0,2}/",                                       # a filesystem path
    )
)
_FORBIDDEN_IN_SECRET = frozenset("()[]{}<>`;,")
# "$" and "%" are common in real passwords; only template references are code.
_TEMPLATE = re.compile(r"^\$[A-Za-z_]|\$[{(]|\{\{|%\(|^%[sd]$", _F)
_PLAIN_WORDS = re.compile(r"^[a-z]+(?:[_\-][a-z]+)*$", _F)
# A words-only value under a password name is a passphrase, not an identifier.
_PASSWORD_NAME = re.compile(r"(?:pass|password|passwd|passphrase)$", _F | re.IGNORECASE)


def _looks_secret(value: str, name: str = "", quoted: bool = False) -> bool:
    """Accept only values shaped like a credential, not like code or prose."""
    if len(value) < 8 or _PLACEHOLDER.match(value) or value.startswith("[REDACTED:"):
        return False
    if "..." in value:  # "sk-ant-api03-...", "AIzaSy..." are elided examples
        return False
    # Inside quotes a comma belongs to the value; unquoted it starts a list.
    forbidden = _FORBIDDEN_IN_SECRET - {","} if quoted else _FORBIDDEN_IN_SECRET
    if any(ch in forbidden for ch in value) or _TEMPLATE.search(value):
        return False
    if (
        _PLAIN_WORDS.match(value)
        and _PASSWORD_NAME.search(name)
        and len(re.findall(r"[_\-]", value, _F)) >= 2
    ):
        return True  # "correct-horse-battery-staple"
    if any(pattern.match(value) for pattern in _IDENTIFIER_LIKE):
        return False
    has_digit = _DIGIT.search(value) is not None
    has_upper = _UPPER.search(value) is not None
    has_lower = _LOWER.search(value) is not None
    return has_digit or (has_upper and has_lower)


@dataclass(frozen=True, slots=True)
class RedactionSummary:
    """What was replaced, without the replaced values."""

    counts: tuple[tuple[str, int], ...] = ()

    @property
    def total(self) -> int:
        return sum(count for _, count in self.counts)


def redact_secrets(text: str) -> tuple[str, RedactionSummary]:
    """Replace credential values in ``text`` with ``[REDACTED:<kind>]``."""
    if not text:
        return text, RedactionSummary()
    counts: dict[str, int] = {}

    def bump(kind: str) -> str:
        counts[kind] = counts.get(kind, 0) + 1
        return f"[REDACTED:{kind}]"

    def replace_group(match: re.Match[str], group: int, kind: str) -> str:
        whole, base = match.group(0), match.start()
        start, end = match.span(group)
        return whole[: start - base] + bump(kind) + whole[end - base:]

    for kind, pattern in _TOKEN_RULES:
        text = pattern.sub(lambda m, k=kind: bump(k), text)

    def url_password(match: re.Match[str]) -> str:
        value = match.group(1)
        # host:port@ is not a password; neither is user:pass@ or user:${PW}@.
        if re.fullmatch(r"[0-9]{1,5}\\*", value, _F) or _PLACEHOLDER.match(value):
            return match.group(0)
        if value.startswith("[REDACTED:") or any(c in value for c in "${}<>()"):
            return match.group(0)
        # A percent-encoded password (p%40ss) is still a password; a bare "%"
        # that is not an escape belongs to a template.
        if re.search(r"%(?![0-9A-Fa-f]{2})", value, _F):
            return match.group(0)
        return replace_group(match, 1, "url_password")

    text = _URL_PASSWORD.sub(url_password, text)

    def auth_header(match: re.Match[str]) -> str:
        if not _looks_secret(match.group(1)):
            return match.group(0)
        return replace_group(match, 1, "authorization_header")

    text = _AUTH_HEADER.sub(auth_header, text)
    text = _AZURE_ACCOUNT_KEY.sub(lambda m: replace_group(m, 1, "azure_account_key"), text)

    def conn_password(match: re.Match[str]) -> str:
        if not _looks_secret(match.group(1), "password"):
            return match.group(0)
        return replace_group(match, 1, "connection_string_password")

    text = _CONN_PASSWORD.sub(conn_password, text)

    def assigned(match: re.Match[str]) -> str:
        # groups: 1 name, 2 separator, 3 quote, 4 value
        name = match.group(1)
        if not (_is_credential_name(name) and _looks_secret(match.group(4), name, quoted=True)):
            return match.group(0)
        return replace_group(match, 4, "credential_literal")

    text = _ASSIGNED_LITERAL.sub(assigned, text)

    def env_line(match: re.Match[str]) -> str:
        name = match.group(2)
        if not (_is_credential_name(name) and _looks_secret(match.group(3), name)):
            return match.group(0)
        return replace_group(match, 3, "credential_literal")

    text = _ENV_LINE.sub(env_line, text)

    def config_line(match: re.Match[str]) -> str:
        name = match.group(2)
        if not (_is_credential_name(name) and _looks_secret(match.group(4), name)):
            return match.group(0)
        return replace_group(match, 4, "credential_literal")

    text = _CONFIG_LINE.sub(config_line, text)
    return text, RedactionSummary(tuple(sorted(counts.items())))


def redact_files_in_place(directory: str | os.PathLike[str], suffixes: tuple[str, ...] = (".md",)) -> int:
    """Redact credential values in text artifacts another component already wrote.

    The native belief compiler reads source files and writes signatures and
    docstrings itself, so a credential written as a default argument reached
    the vault. Its output is redacted here, atomically and with its mode kept.
    Returns the number of files changed.
    """
    root = Path(directory)
    if not root.is_dir():
        return 0
    changed = 0
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file() or path.suffix not in suffixes:
            continue
        try:
            text = path.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        redacted, summary = redact_secrets(text)
        if not summary.total:
            continue
        mode = path.stat().st_mode & 0o777
        descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(redacted.encode("utf-8"))
            os.chmod(temporary, mode)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        changed += 1
    return changed


__all__ = [
    "REDACTION_POLICY",
    "RedactionSummary",
    "SECRET_FILENAMES",
    "SECRET_SUFFIXES",
    "is_secret_filename",
    "redact_files_in_place",
    "redact_secrets",
]
