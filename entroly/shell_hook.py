"""
Shell hook — transparent CLI output compression.

Intercepts command output (git, npm, cargo, docker, pytest, kubectl, terraform)
before it reaches the LLM and compresses it using command-specific patterns that
preserve errors, warnings, and salient information while stripping progress bars,
verbose logs, and repeated boilerplate.

Compression runs through `entroly shrink -- <command>`, which applies the
conservative progress filtering below without storing the output.

`entroly hook install` used to append a shell block that compressed nothing
(see `install_hook`); it now changes nothing and says so.
    entroly hook uninstall   # removes a block an earlier version installed
    entroly hook status      # shows which shell configs still contain one
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Compression patterns per command
# ---------------------------------------------------------------------------

@dataclass
class CompressionPattern:
    """A pattern for compressing specific command output."""
    command: str
    description: str
    strip_patterns: list[re.Pattern]
    preserve_patterns: list[re.Pattern]
    max_lines: int = 50
    summary_template: str = ""


# Git patterns
_GIT_STRIP = [
    re.compile(r"^\s*$"),  # blank lines
    re.compile(r"^remote:\s*$"),  # empty remote lines
    re.compile(r"^remote: Counting objects:.*"),
    re.compile(r"^remote: Compressing objects:.*"),
    re.compile(r"^Receiving objects:.*"),
    re.compile(r"^Resolving deltas:.*"),
    re.compile(r"^Unpacking objects:.*"),
    re.compile(r"^remote: Total \d+.*"),
    re.compile(r"^Already up to date\.$"),
    re.compile(r"^\s*create mode \d+"),
    re.compile(r"^\s*delete mode \d+"),
]

_GIT_PRESERVE = [
    re.compile(r"(?:error|fatal|CONFLICT|warning|hint):"),
    re.compile(r"^(?:CONFLICT|Merge conflict)"),
    re.compile(r"^\+\+\+|^---"),
    re.compile(r"^@@"),
    re.compile(r"^[A-Z]\t"),  # status lines (M, A, D, R)
    re.compile(r"^(?:On branch|Your branch|Changes|Untracked)"),
    re.compile(r"^(?:merge|rebase|cherry-pick)"),
]

# npm patterns
_NPM_STRIP = [
    re.compile(r"^npm warn"),
    re.compile(r"^\s*$"),
    re.compile(r"^npm notice"),
    re.compile(r"^⸩.*$"),  # progress bars
    re.compile(r"^\[.*\] \.{3,}"),
    re.compile(r"^idealTree:.*"),
    re.compile(r"^reify:.*"),
    re.compile(r"packages are looking for funding"),
    re.compile(r"run .npm fund"),
]

_NPM_PRESERVE = [
    re.compile(r"(?:ERR!|error|Error|WARN)"),
    re.compile(r"^npm ERR!"),
    re.compile(r"vulnerabilit"),
    re.compile(r"(?:FAIL|PASS|✓|✗|×)"),
    re.compile(r"^added \d+ packages"),
]

# Cargo patterns
_CARGO_STRIP = [
    re.compile(r"^\s*Compiling "),
    re.compile(r"^\s*Downloading "),
    re.compile(r"^\s*Downloaded "),
    re.compile(r"^\s*Updating "),
    re.compile(r"^\s*Blocking "),
    re.compile(r"^\s*Locking "),
    re.compile(r"^\s*Fresh "),
    re.compile(r"^\s*$"),
]

_CARGO_PRESERVE = [
    re.compile(r"^\s*error"),
    re.compile(r"^\s*warning"),
    re.compile(r"^error\[E\d+\]"),
    re.compile(r"^\s*-->"),
    re.compile(r"^\s*\|"),
    re.compile(r"(?:FAIL|PASS|test result)"),
    re.compile(r"^\s*Finished"),
]

# Docker patterns
_DOCKER_STRIP = [
    re.compile(r"^(?:Step \d+/\d+ :)?\s*---?>"),
    re.compile(r"^Sending build context"),
    re.compile(r"^(?:[a-f0-9]{12}: (?:Pulling|Waiting|Downloading|Extracting|Pull complete|Verifying))"),
    re.compile(r"^Digest: sha256:"),
    re.compile(r"^Status: Downloaded"),
    re.compile(r"^\s*$"),
]

_DOCKER_PRESERVE = [
    re.compile(r"(?:ERROR|error|Error|FATAL|fatal)"),
    re.compile(r"^Step \d+/\d+"),
    re.compile(r"^Successfully (?:built|tagged)"),
    re.compile(r"^COPY|^RUN|^FROM|^WORKDIR|^ENV"),
]

# Pytest patterns
_PYTEST_STRIP = [
    re.compile(r"^=+ test session starts =+"),
    re.compile(r"^platform "),
    re.compile(r"^rootdir:"),
    re.compile(r"^configfile:"),
    re.compile(r"^plugins:"),
    re.compile(r"^collected \d+ items"),
    re.compile(r"^\s*$"),
    re.compile(r"^(?:tests/\S+ \.+)$"),  # passing test dots
]

_PYTEST_PRESERVE = [
    re.compile(r"(?:FAILED|ERROR|ERRORS)"),
    re.compile(r"^(?:FAILED|ERROR|E |>)"),
    re.compile(r"^=+ (?:FAILURES|ERRORS|short test summary)"),
    re.compile(r"^=+ \d+ (?:failed|error|passed)"),
    re.compile(r"(?:AssertionError|TypeError|ValueError|ImportError)"),
    re.compile(r"^\s+(?:assert|raise|File )"),
]

# kubectl patterns
_KUBECTL_STRIP = [
    re.compile(r"^\s*$"),
    re.compile(r"^Warning: .*using insecure"),
]

_KUBECTL_PRESERVE = [
    re.compile(r"(?:Error|error|CrashLoopBackOff|OOMKilled|ImagePullBackOff)"),
    re.compile(r"^NAME\s"),
    re.compile(r"(?:Running|Pending|Failed|Succeeded|Unknown|Terminating)"),
]

# Terraform patterns
_TERRAFORM_STRIP = [
    re.compile(r"^\s*$"),
    re.compile(r"^Initializing "),
    re.compile(r"^- Installed "),
    re.compile(r"^- Finding "),
    re.compile(r"^Terraform has been successfully"),
]

_TERRAFORM_PRESERVE = [
    re.compile(r"(?:Error|error|Warning|warning)"),
    re.compile(r"^Plan:"),
    re.compile(r"^(?:Apply|Destroy) complete"),
    re.compile(r"^\s*[+~-] "),  # resource changes
]

PATTERNS: dict[str, CompressionPattern] = {
    "git": CompressionPattern("git", "Git operations", _GIT_STRIP, _GIT_PRESERVE),
    "npm": CompressionPattern("npm", "npm operations", _NPM_STRIP, _NPM_PRESERVE),
    "cargo": CompressionPattern("cargo", "Cargo operations", _CARGO_STRIP, _CARGO_PRESERVE),
    "docker": CompressionPattern("docker", "Docker operations", _DOCKER_STRIP, _DOCKER_PRESERVE),
    "pytest": CompressionPattern("pytest", "Pytest output", _PYTEST_STRIP, _PYTEST_PRESERVE),
    "kubectl": CompressionPattern("kubectl", "kubectl output", _KUBECTL_STRIP, _KUBECTL_PRESERVE),
    "terraform": CompressionPattern("terraform", "Terraform output", _TERRAFORM_STRIP, _TERRAFORM_PRESERVE),
}


# ---------------------------------------------------------------------------
# Compression engine
# ---------------------------------------------------------------------------

def detect_command(text: str) -> str | None:
    """Detect which command produced the output based on content patterns."""
    first_lines = text[:2000].lower()
    if "git" in first_lines and any(
        kw in first_lines for kw in ["commit", "branch", "merge", "diff", "remote"]
    ):
        return "git"
    if "npm" in first_lines:
        return "npm"
    if any(kw in first_lines for kw in ["compiling", "cargo", "rustc"]):
        return "cargo"
    if any(kw in first_lines for kw in ["docker", "container", "image"]):
        return "docker"
    if any(kw in first_lines for kw in ["pytest", "test session", "passed", "failed"]):
        return "pytest"
    if "kubectl" in first_lines or "namespace" in first_lines:
        return "kubectl"
    if "terraform" in first_lines:
        return "terraform"
    return None


# Deliberately narrow: do not discard arbitrary middle lines, file changes,
# warnings or unknown output to hit a cosmetic line target.
_PROGRESS_ONLY = re.compile(
    r"^(?:remote: (?:Counting|Compressing) objects:|"
    r"Receiving objects:|Resolving deltas:|Unpacking objects:)\s+"
    r"\d{1,3}%\s+\(\d+/\d+\)(?:,\s+[\d.]+\s+"
    r"(?:bytes|KiB|MiB|GiB)(?:\s+\|\s+[\d.]+\s+(?:KiB|MiB|GiB)/s)?)?"
    r"(?:,\s+done\.)?\s*$"
)


def compress_shell_output(
    text: str,
    command: str | None = None,
    max_lines: int = 50,
) -> tuple[str, int, int, str | None]:
    """Conservative local projection; never store output or issue a handle.

    Only recognized intermediate Git progress lines are removed. The final
    progress line, all diagnostics, and unknown output are preserved. The
    requested max_lines is a soft target, not authority to discard evidence.
    Exact historical recovery requires the caller to keep the original.
    """
    if type(max_lines) is not int or max_lines < 1:
        raise ValueError("max_lines must be a positive integer")
    if not text:
        return text, 0, 0, None
    lines = text.splitlines(keepends=True)
    # Preserve exact line endings and keep final progress reports.
    kept = [
        line for line in lines
        if not (_PROGRESS_ONLY.fullmatch(line.rstrip("\r\n"))
                and "100%" not in line and not line.rstrip().endswith("done."))
    ]
    if len(kept) == len(lines):
        return text, len(lines), len(lines), None
    # Explicitly disclose that progress lines were omitted; no recovery claim.
    notice = f"[{len(lines) - len(kept)} recognized progress lines omitted; no stored copy]\n"
    projected = notice + "".join(kept)
    if len(projected) >= len(text):
        return text, len(lines), len(lines), None
    return projected, len(lines), len(kept) + 1, None


def _apply_patterns(
    lines: list[str], pattern: CompressionPattern,
) -> list[str]:
    """Legacy explicit filtering helper; not used for safe shell projection."""
    return [
        line for line in lines
        if any(p.search(line) for p in pattern.preserve_patterns)
        or not any(p.search(line) for p in pattern.strip_patterns)
    ]


def _store_for_recovery(text: str) -> str:
    """Compatibility boundary; no historical storage."""
    raise RuntimeError("Shell recovery storage removed")


def recover_shell_output(handle: str) -> str | None:
    """Historical recovery is unavailable; never inspect old files."""
    return None


# ---------------------------------------------------------------------------
# Shell hook installer
# ---------------------------------------------------------------------------

BASH_HOOK = r'''
# Entroly shell hook — transparent CLI output compression
# Installed by: entroly hook install
entroly_preexec() {
    export ENTROLY_LAST_CMD="$1"
}
entroly_precmd() {
    if [ -n "$ENTROLY_LAST_CMD" ] && command -v entroly >/dev/null 2>&1; then
        # Only compress if output was captured (pipe or redirect)
        unset ENTROLY_LAST_CMD
    fi
}
if [[ -n "$BASH_VERSION" ]]; then
    trap 'entroly_preexec "$BASH_COMMAND"' DEBUG
    PROMPT_COMMAND="entroly_precmd;${PROMPT_COMMAND}"
fi
# End Entroly shell hook
'''

ZSH_HOOK = r'''
# Entroly shell hook — transparent CLI output compression
# Installed by: entroly hook install
entroly_preexec() {
    export ENTROLY_LAST_CMD="$1"
}
entroly_precmd() {
    if [[ -n "$ENTROLY_LAST_CMD" ]] && (( $+commands[entroly] )); then
        unset ENTROLY_LAST_CMD
    fi
}
autoload -Uz add-zsh-hook
add-zsh-hook preexec entroly_preexec
add-zsh-hook precmd entroly_precmd
# End Entroly shell hook
'''

FISH_HOOK = r'''
# Entroly shell hook — transparent CLI output compression
# Installed by: entroly hook install
function entroly_postexec --on-event fish_postexec
    if command -q entroly
        # Fish handles this via event system
    end
end
# End Entroly shell hook
'''

HOOK_MARKER_START = "# Entroly shell hook"
HOOK_MARKER_END = "# End Entroly shell hook"


def _detect_shell_configs() -> list[Path]:
    """Detect available shell config files."""
    shell_home = Path(os.environ.get("HOME", ""))
    home = shell_home if shell_home.is_absolute() else Path.home()
    candidates = [
        home / ".bashrc",
        home / ".bash_profile",
        home / ".zshrc",
        home / ".config" / "fish" / "config.fish",
    ]
    return [p for p in candidates if p.exists()]


def install_hook(shell: str | None = None) -> list[str]:
    """Install nothing, and return no modified files.

    The block this used to append only set and unset ``ENTROLY_LAST_CMD``,
    which nothing reads, so it compressed no output; and in bash it ran
    ``trap ... DEBUG``, replacing any DEBUG trap the user already had (the
    mechanism bash-preexec and similar tools rely on). Output compression is
    available through ``entroly shrink -- <command>``. Kept so callers of the
    old API get an empty result rather than an AttributeError.
    """
    del shell
    return []


def _shell_matches(config: Path, shell: str | None) -> bool:
    return shell is None or shell in config.name


def uninstall_hook(shell: str | None = None) -> list[str]:
    """Remove a previously installed hook. Returns the files modified.

    ``shell`` limits removal to that shell's config, as ``--shell`` does on
    the command line (the CLI passed it, and this function used to take no
    argument, so every uninstall failed). The exact text the old installer
    appended is removed first, which restores the file byte for byte; a
    block that was edited by hand is removed between its markers.
    """
    modified = []
    for config in _detect_shell_configs():
        if not _shell_matches(config, shell):
            continue
        content = config.read_bytes().decode("utf-8")
        if HOOK_MARKER_START not in content:
            continue

        new_content = None
        for hook in (BASH_HOOK, ZSH_HOOK, FISH_HOOK):
            appended = "\n" + hook
            for block in (appended, appended.replace("\n", "\r\n")):
                if block in content:
                    new_content = content.replace(block, "", 1)
                    break
            if new_content is not None:
                break
        if new_content is None:
            block = re.search(
                rf"(?ms)^{re.escape(HOOK_MARKER_START)}[^\r\n]*\r?\n"
                rf".*?^{re.escape(HOOK_MARKER_END)}[ \t]*(?:\r?\n|$)",
                content,
            )
            if block is None:
                continue
            new_content = content[:block.start()] + content[block.end():]
        config.write_bytes(new_content.encode("utf-8"))
        modified.append(str(config))

    return modified


def hook_status() -> dict[str, Any]:
    """Check hook installation status."""
    configs = _detect_shell_configs()
    installed = []
    available = []

    for config in configs:
        content = config.read_text(encoding="utf-8")
        info = {"file": str(config), "installed": HOOK_MARKER_START in content}
        if info["installed"]:
            installed.append(info)
        else:
            available.append(info)

    return {
        "installed": installed,
        "available": available,
        "any_installed": len(installed) > 0,
    }
