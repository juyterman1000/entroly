"""Keep credentials out of anything Entroly reads from a project.

Entroly reads project files and hands selected text to coding agents, which
send it to a model provider. A tracked ``config.py`` holding an API key used to
reach the provider verbatim through the prompt hook. This module is the one
place that decides:

* which files are never read, because by convention they hold credentials;
* which values inside an otherwise ordinary file are replaced before indexing.

Redaction is deliberately conservative about *what counts as a secret value*
(known token formats, private-key blocks, URL passwords, and quoted literals
assigned to credential-named variables) so ordinary code keeps its meaning. It
is a pattern match, not a proof: a secret in an unrecognised format can pass.
Matched text is never logged or stored; only the kind and a count are kept.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SECRET_FILENAMES = frozenset({
    ".netrc",
    ".npmrc",
    ".pgpass",
    ".pypirc",
    "credentials",
    "credentials.json",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    "id_rsa",
    "service-account.json",
})
SECRET_SUFFIXES = (".jks", ".key", ".keystore", ".p12", ".pem", ".pfx")


def is_secret_filename(name: str) -> bool:
    """Return True for files that hold credentials by convention."""
    lowered = name.rsplit("/", 1)[-1].rsplit("\\", 1)[-1].lower()
    if lowered in SECRET_FILENAMES or lowered.endswith(SECRET_SUFFIXES):
        return True
    # .env, .env.local, .env.production -- but not .env.example templates.
    if lowered == ".env" or lowered.startswith(".env."):
        return not lowered.endswith((".example", ".sample", ".template", ".dist"))
    return False


# Every pattern below is linear in the input: no repetition is nested inside
# another, and each free-running repetition is bounded, because this runs on
# every file Entroly indexes and a backtracking blow-up would hang indexing.
_TOKEN_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key", re.compile(
        r"-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY-----.*?-----END [A-Z0-9 ]{0,40}PRIVATE KEY-----",
        re.DOTALL,
    )),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,512}")),
    ("openai_key", re.compile(r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{32,512}")),
    ("stripe_key", re.compile(r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,256}")),
    # AWS documentation keys end in EXAMPLE and are left as written.
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)(?![0-9A-Z]{9}EXAMPLE\b)[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,255}|github_pat_[A-Za-z0-9_]{40,255})")),
    ("gitlab_token", re.compile(r"\bglpat-[A-Za-z0-9_\-]{20,255}")),
    ("slack_token", re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,255}")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{30,255}\b")),
    ("jwt", re.compile(
        r"\beyJ[A-Za-z0-9_\-]{10,4096}\.eyJ[A-Za-z0-9_\-]{10,8192}\.[A-Za-z0-9_\-]{10,4096}"
    )),
)

# scheme://user:PASSWORD@host
_URL_PASSWORD = re.compile(
    r"\b[a-z][a-z0-9+.\-]{0,15}://[^\s:/@'\"]{1,128}:([^\s@/'\"]{4,256})@"
)

# A name starts after a non-name character, so a long identifier is scanned once.
_NAME = r"(?<![A-Za-z0-9_\-])([A-Za-z_][A-Za-z0-9_\-]{0,63})(?![A-Za-z0-9_\-])"
# name = "literal" / name: str = "literal" / "name": "literal" -- quoted only, so
# `password = input()` and `token = request.headers[...]` are never touched.
_ASSIGNED_LITERAL = re.compile(
    r"[\"']?" + _NAME + r"[\"']?"
    r"([ \t]{0,8}(?::[ \t]{0,8}[A-Za-z_][\w\[\].,| ]{0,80}?=|:=|=|:)[ \t]{0,8})"
    r"([\"'])([^\"'\s]{8,512})\3"
)
# Dotenv/shell lines: UPPER_NAME=value, no spaces around "=".
_ENV_LINE = re.compile(
    r"(?m)^([ \t]{0,16}(?:export[ \t]{1,8})?)([A-Z_][A-Z0-9_]{0,63})=([^\s#'\"$`]{8,512})[ \t]*$"
)
# YAML/INI lines: name: value or name = value, alone on its line, unquoted.
_CONFIG_LINE = re.compile(
    r"(?m)^([ \t]{0,32}(?:-[ \t]{1,8})?)([A-Za-z_][A-Za-z0-9_\-]{0,63})"
    r"([ \t]{0,8}[:=][ \t]{1,8})([^\s#'\"]{8,512})[ \t]*$"
)

# The credential word must END the name at a word boundary: ``db_password``,
# ``authToken``, ``AWS_SECRET_ACCESS_KEY`` and ``client_secret`` qualify;
# ``tokenizer``, ``max_tokens``, ``token_budget``, ``api_key_env`` and
# ``bypass`` do not.
_CREDENTIAL_WORD = re.compile(
    r"(?:pass(?:word|wd)?|secret|token|api[_\-]?key|apikey|access[_\-]?key|"
    r"secret[_\-]?key|private[_\-]?key|client[_\-]?secret|auth[_\-]?key|"
    r"credentials?|signing[_\-]?key)$",
    re.IGNORECASE,
)


def _is_credential_name(name: str) -> bool:
    match = _CREDENTIAL_WORD.search(name)
    if match is None:
        return False
    start = match.start()
    if start == 0:
        return True
    before, first = name[start - 1], name[start]
    return before in "_-" or ((before.islower() or before.isdigit()) and first.isupper())


_PLACEHOLDER = re.compile(
    r"(?i)^(?:x{3,}|\*{3,}|changeme|change[_\-]?me|replace[_\-]?me.*|your[_\-].*|"
    r"example.*|dummy.*|placeholder.*|redacted.*|secret|password|passwd|pass|"
    r"none|null|true|false|undefined|todo|tbd)$"
)
_IDENTIFIER_LIKE = (
    re.compile(r"^[A-Z][A-Z0-9_]*$"),                       # ENV_VAR_NAME reference
    re.compile(r"^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+$"),        # dotted.module.path
    re.compile(r"^[a-z]+(?:[_\-][a-z]+)*$"),                 # plain-words / snake_case
    re.compile(r"^(?:https?|wss?|file)://"),                  # a URL
    re.compile(r"^\.{0,2}/"),                                # a filesystem path
)


def _looks_secret(value: str) -> bool:
    """Accept only values shaped like a credential, not like code or prose."""
    if len(value) < 8 or _PLACEHOLDER.match(value) or value.startswith("[REDACTED:"):
        return False
    if "..." in value:  # "sk-ant-api03-...", "AIzaSy..." are elided examples
        return False
    if any(ch in value for ch in "()[]{}<>$%`;,"):
        return False
    if any(pattern.match(value) for pattern in _IDENTIFIER_LIKE):
        return False
    has_digit = any(ch.isdigit() for ch in value)
    has_upper = any(ch.isupper() for ch in value)
    has_lower = any(ch.islower() for ch in value)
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

    for kind, pattern in _TOKEN_RULES:
        text = pattern.sub(lambda m, k=kind: bump(k), text)

    def url_password(match: re.Match[str]) -> str:
        value = match.group(1)
        # host:port@ is not a password; neither is user:pass@ or user:${PW}@.
        if value.rstrip("\\").isdigit() or _PLACEHOLDER.match(value) or any(c in value for c in "${}<>%"):
            return match.group(0)
        if value.startswith("[REDACTED:"):
            return match.group(0)  # already redacted; redaction is idempotent
        start, end = match.span(1)
        whole, base = match.group(0), match.start()
        return whole[: start - base] + bump("url_password") + whole[end - base:]

    text = _URL_PASSWORD.sub(url_password, text)

    def assigned(match: re.Match[str]) -> str:
        # groups: 1 name, 2 separator, 3 quote, 4 value
        if not (_is_credential_name(match.group(1)) and _looks_secret(match.group(4))):
            return match.group(0)
        whole, base = match.group(0), match.start()
        start, end = match.span(4)
        return whole[: start - base] + bump("credential_literal") + whole[end - base:]

    text = _ASSIGNED_LITERAL.sub(assigned, text)

    def env_line(match: re.Match[str]) -> str:
        if not (_is_credential_name(match.group(2)) and _looks_secret(match.group(3))):
            return match.group(0)
        return f"{match.group(1)}{match.group(2)}={bump('credential_literal')}"

    text = _ENV_LINE.sub(env_line, text)

    def config_line(match: re.Match[str]) -> str:
        if not (_is_credential_name(match.group(2)) and _looks_secret(match.group(4))):
            return match.group(0)
        return f"{match.group(1)}{match.group(2)}{match.group(3)}{bump('credential_literal')}"

    text = _CONFIG_LINE.sub(config_line, text)
    return text, RedactionSummary(tuple(sorted(counts.items())))


__all__ = [
    "RedactionSummary",
    "SECRET_FILENAMES",
    "SECRET_SUFFIXES",
    "is_secret_filename",
    "redact_secrets",
]
