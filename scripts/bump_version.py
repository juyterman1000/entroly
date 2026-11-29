#!/usr/bin/env python3
"""Bump version across all Entroly manifests.

Usage: python scripts/bump_version.py <semver>
"""
from __future__ import annotations
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _release_artifacts import MCPB_MANIFEST, rebuild_mcpb  # noqa: E402

TARGETS = [
    ("pyproject.toml", r'^version\s*=\s*"[^"]+"', 'version = "{v}"'),
    ("pyproject.toml", r'entroly-core>=[0-9]+\.[0-9]+\.[0-9]+,<2', 'entroly-core>={v},<2'),
    ("entroly/pyproject.toml", r'^version\s*=\s*"[^"]+"', 'version = "{v}"'),
    ("entroly/pyproject.toml", r'entroly-core>=[0-9]+\.[0-9]+\.[0-9]+,<2', 'entroly-core>={v},<2'),
    ("entroly-core/pyproject.toml", r'^version\s*=\s*"[^"]+"', 'version = "{v}"'),
    ("entroly-core/Cargo.toml", r'^version\s*=\s*"[^"]+"', 'version = "{v}"'),
    ("entroly-core/Cargo.lock",
        r'(name\s*=\s*"entroly-core"\s*\nversion\s*=\s*)"[^"]+"', r'\g<1>"{v}"'),
    ("entroly-core/Cargo.lock",
        r'(name\s*=\s*"entroly-qccr"\s*\nversion\s*=\s*)"[^"]+"', r'\g<1>"{v}"'),
    ("entroly-core/Cargo.lock",
        r'(name\s*=\s*"entroly-engine"\s*\nversion\s*=\s*)"[^"]+"', r'\g<1>"{v}"'),
    ("entroly-core/README.md", r'entroly-core>=[0-9]+\.[0-9]+\.[0-9]+', 'entroly-core>={v}'),
    ("entroly-engine/Cargo.toml", r'^version\s*=\s*"[^"]+"', 'version = "{v}"'),
    ("entroly-engine/Cargo.lock",
        r'(name\s*=\s*"entroly-engine"\s*\nversion\s*=\s*)"[^"]+"', r'\g<1>"{v}"'),
    ("entroly-qccr/Cargo.toml", r'^version\s*=\s*"[^"]+"', 'version = "{v}"'),
    ("entroly-qccr/Cargo.lock",
        r'(name\s*=\s*"entroly-qccr"\s*\nversion\s*=\s*)"[^"]+"', r'\g<1>"{v}"'),
    ("entroly-wasm/Cargo.toml", r'^version\s*=\s*"[^"]+"', 'version = "{v}"'),
    ("entroly-wasm/Cargo.lock",
        r'(name\s*=\s*"entroly-wasm"\s*\nversion\s*=\s*)"[^"]+"', r'\g<1>"{v}"'),
    ("entroly-wasm/Cargo.lock",
        r'(name\s*=\s*"entroly-qccr"\s*\nversion\s*=\s*)"[^"]+"', r'\g<1>"{v}"'),
    ("entroly-wasm/Cargo.lock",
        r'(name\s*=\s*"entroly-engine"\s*\nversion\s*=\s*)"[^"]+"', r'\g<1>"{v}"'),
    ("entroly-wasm/package.json", r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    ("entroly-wasm/pkg/package.json", r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    ("entroly/npm/package.json", r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    ("entroly/npm-alias/package.json", r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    ("entroly/npm-alias/package.json", r'"entroly-wasm"\s*:\s*"[^"]+"', '"entroly-wasm": "{v}"'),
    ("entroly/npm-alias/plugin.json", r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    ("entroly/npm-alias/.codex-plugin/plugin.json",
        r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    ("entroly/npm-alias/skills/entroly-evidence-operations/entroly-bundle.json",
        r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    ("integrations/openclaw/package.json", r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    # Surfaces the 1.0.82 bump had to fix by hand. They were corrected in that
    # release but never added here, so the next bump would have left them
    # behind again -- which is exactly what the post-bump sweep reported.
    ("integrations/openclaw/bridge-client.js",
        r'entroly>=[0-9]+\.[0-9]+\.[0-9]+', 'entroly>={v}'),
    ("entroly/integrations/hermes_context_engine/plugin.yaml",
        r'^version:\s*[0-9]+\.[0-9]+\.[0-9]+', 'version: {v}'),
    ("entroly/integrations/hermes_context_engine/plugin.yaml",
        r'entroly>=[0-9]+\.[0-9]+\.[0-9]+', 'entroly>={v}'),
    # Benchmark results carry their own historical provenance. The root
    # benchmark now explicitly says that its engine version is unestablished,
    # so a release version must not be written into that evidence record.
    # A lockfile has two product identities; dependency package versions are
    # independent. Anchor both rules to the worker's root identity only.
    ("deploy/cloudflare-community-savings/package-lock.json",
        r'\A(\{\s*"name"\s*:\s*"entroly-community-savings-worker",\s*"version"\s*:\s*")[^"]+(\")',
        r'\g<1>{v}\g<2>'),
    ("deploy/cloudflare-community-savings/package-lock.json",
        r'("packages"\s*:\s*\{\s*""\s*:\s*\{\s*"name"\s*:\s*"entroly-community-savings-worker",\s*"version"\s*:\s*")[^"]+(\")',
        r'\g<1>{v}\g<2>'),
    ("deploy/cloudflare-community-savings/package.json",
        r'"version"\s*:\s*"[0-9]+\.[0-9]+\.[0-9]+"', '"version": "{v}"'),
    # Version examples shown to a human filling in a manual-dispatch field or an
    # issue form. They are not internal comments -- an operator reads them while
    # deciding what to type, and one had been offering 1.0.25.
    (".github/workflows/entroly-publish.yml",
        r'for example [0-9]+\.[0-9]+\.[0-9]+', 'for example {v}'),
    (".github/workflows/publish-mcp-registry.yml",
        r'for example [0-9]+\.[0-9]+\.[0-9]+', 'for example {v}'),
    (".github/workflows/publish-openclaw-clawhub.yml",
        r'for example [0-9]+\.[0-9]+\.[0-9]+', 'for example {v}'),
    (".github/ISSUE_TEMPLATE/independent-review.yml",
        r'Example: [0-9]+\.[0-9]+\.[0-9]+', 'Example: {v}'),
    (".github/workflows/round7-runtime-repair.yml",
        r'entroly-core>=[0-9]+\.[0-9]+\.[0-9]+', 'entroly-core>={v}'),
    ("integrations/openclaw/README.md",
        r'pip install "entroly>=[0-9]+\.[0-9]+\.[0-9]+"',
        'pip install "entroly>={v}"'),
    ("entroly/__init__.py", r'__version__\s*=\s*"[^"]+"', '__version__ = "{v}"'),
    ("entroly/native_status.py",
        r'MIN_ENTROLY_CORE_VERSION\s*=\s*"[^"]+"',
        'MIN_ENTROLY_CORE_VERSION = "{v}"'),
    ("entroly/cli.py", r'__version__\s*=\s*"[^"]+"', '__version__ = "{v}"'),
    ("entroly/cli.py", r'entroly-core>=[0-9]+\.[0-9]+\.[0-9]+', 'entroly-core>={v}'),
    ("entroly/server.py", r'_version\s*=\s*"[^"]+"', '_version = "{v}"'),
    (".claude-plugin/manifest.json", r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    # `plugin.json` sits beside `manifest.json` and was never listed, so it
    # lagged a release behind every bump that touched its neighbour.
    (".claude-plugin/plugin.json", r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    # The marketplace entry declares the plugin version to Claude Code's
    # install UI. It is a third `.claude-plugin` surface; the sweep below
    # would catch it, but catching it here means the bump never emits a
    # warning in the first place.
    (".claude-plugin/marketplace.json",
        r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    ("packaging/mcpb/manifest.json", r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    ("plugin.json", r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    ("gemini-extension.json", r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    (".agents/plugins/entroly/plugin.json",
        r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    ("lhm.plugin.json", r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    (".mcp.json", r'entroly-mcp@[0-9]+\.[0-9]+\.[0-9]+', 'entroly-mcp@{v}'),
    ("README.md", r'entroly-mcp@[0-9]+\.[0-9]+\.[0-9]+', 'entroly-mcp@{v}'),
    # The quickstart's pinned install. `check_version_staleness.py` already
    # matches this as an install pin, so without a rewrite target here the next
    # bump leaves it stale and then fails its own verification sweep.
    ("README.md", r'entroly==[0-9]+\.[0-9]+\.[0-9]+', 'entroly=={v}'),
    ("integrations/README.md",
        r'entroly-mcp@[0-9]+\.[0-9]+\.[0-9]+', 'entroly-mcp@{v}'),
    # Agent bundles and per-host extension manifests. Each declares the product
    # version to its host, and none of them was in this list -- a bump left
    # seven surfaces behind, which `tests/test_version_surfaces_are_complete.py`
    # now catches rather than the next release doing it.
    ("skills/entroly-evidence-operations/entroly-bundle.json",
        r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    ("integrations/codex/entroly/.codex-plugin/plugin.json",
        r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    ("integrations/codex/entroly/plugin.json",
        r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    ("integrations/codex/entroly/entroly-bundle.json",
        r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    ("integrations/codex/entroly/skills/entroly-evidence-operations/entroly-bundle.json",
        r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    ("integrations/gemini/entroly/entroly-bundle.json",
        r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    ("integrations/gemini/entroly/gemini-extension.json",
        r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    ("extensions/chrome/manifest.json", r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    ("extensions/firefox/manifest.json", r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    ("extensions/vscode/package.json", r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    ("extensions/vscode/package-lock.json",
        r'\A(\{\s*"name"\s*:\s*"entroly-vscode",\s*"version"\s*:\s*")[^"]+(")',
        r'\g<1>{v}\g<2>'),
    ("extensions/vscode/package-lock.json",
        r'("packages"\s*:\s*\{\s*""\s*:\s*\{\s*"name"\s*:\s*"entroly-vscode",\s*"version"\s*:\s*")[^"]+(")',
        r'\g<1>{v}\g<2>'),
    ("ui/desktop/Cargo.toml", r'^version\s*=\s*"[^"]+"', 'version = "{v}"'),
    ("ui/desktop/Cargo.lock",
        r'(name\s*=\s*"entroly-desktop"\s*\nversion\s*=\s*)"[^"]+"', r'\g<1>"{v}"'),
    # Runtime/UI strings are release surfaces too: users see these in the
    # dashboard, desktop CLI, installer, health endpoint, and architecture
    # explorer even though they are not conventional package manifests.
    ("ui/app.js",
        r'Entroly Core Engine v[0-9]+\.[0-9]+\.[0-9]+',
        'Entroly Core Engine v{v}'),
    ("ui/index.html",
        r'(class="version-tag">v)[0-9]+\.[0-9]+\.[0-9]+', r'\g<1>{v}'),
    ("ui/index.html",
        r'Entroly Core Engine v[0-9]+\.[0-9]+\.[0-9]+',
        'Entroly Core Engine v{v}'),
    ("ui/movie.html",
        r'(name = "entroly"\\nversion = ")[0-9]+\.[0-9]+\.[0-9]+', r'\g<1>{v}'),
    ("ui/desktop/src/main.rs",
        r'((?:Version |entroly version |entroly-core |v|\\"version\\":\\"))'
        r'[0-9]+\.[0-9]+\.[0-9]+', r'\g<1>{v}'),
    ("ui/desktop/src/installer.rs",
        r'(Version )[0-9]+\.[0-9]+\.[0-9]+', r'\g<1>{v}'),
    ("server.json", r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    ("CITATION.cff", r'^version:\s*[^\s]+\s*$', 'version: {v}'),
    ("codemeta.json", r'"version"\s*:\s*"[^"]+"', '"version": "{v}"'),
    ("entroly/daemon.py", r'version:\s*str\s*=\s*"[^"]+"', 'version: str = "{v}"'),
    ("tests/test_release_surface.py",
        r'RELEASE_VERSION\s*=\s*"[^"]+"',
        'RELEASE_VERSION = "{v}"'),
    ("tests/test_release_surface.py",
        r'def test_public_package_versions_are_[0-9]+_[0-9]+_[0-9]+\(\)',
        'def test_public_package_versions_are_{v_ident}()'),
    # Keep the canonical Homebrew formula on the last verified sdist until the
    # post-PyPI workflow can update its URL and checksum atomically. The release
    # runbook may still point at the version being prepared.
    ("packaging/homebrew/README.md",
        r'Current release example version: `[0-9]+\.[0-9]+\.[0-9]+`',
        'Current release example version: `{v}`'),
    ("packaging/homebrew/README.md",
        r'VER=[0-9]+\.[0-9]+\.[0-9]+', 'VER={v}'),
    ("packaging/homebrew/README.md",
        r'entroly-[0-9]+\.[0-9]+\.[0-9]+\.tar\.gz', 'entroly-{v}.tar.gz'),
]

_NUMERIC_ID = r"(?:0|[1-9][0-9]*)"
_PRERELEASE_ID = r"(?:0|[1-9][0-9]*|[0-9A-Za-z-]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
SEMVER = re.compile(
    rf"^{_NUMERIC_ID}\.{_NUMERIC_ID}\.{_NUMERIC_ID}"
    rf"(?:-{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*)?"
    rf"(?:\+{_BUILD_ID}(?:\.{_BUILD_ID})*)?$"
)


def _rewrite_cursor_links(text: str, new: str) -> tuple[str, int]:
    """Re-pin the Entroly versions inside base64 Cursor install-link configs.

    The pattern-based TARGETS cannot see a version inside an encoded config:
    README's "Add Entroly to Cursor" link was left behind at
    entroly-mcp@1.0.84 (stale for four releases) while the text around it was bumped.
    The encoding's alphabet and padding are kept as found.
    """
    import base64

    from check_version_staleness import CURSOR_DEEPLINK, decode_deeplink_config

    count = 0

    def repin(match: re.Match[str]) -> str:
        nonlocal count
        encoded = match.group(1)
        decoded = decode_deeplink_config(encoded)
        if decoded is None:
            return match.group(0)
        updated, n = re.subn(
            r"(entroly(?:-mcp|-wasm)?@)[0-9]+\.[0-9]+\.[0-9]+", rf"\g<1>{new}", decoded
        )
        if n == 0:
            return match.group(0)
        count += n
        standard = "+" in encoded or "/" in encoded
        encode = base64.b64encode if standard else base64.urlsafe_b64encode
        reencoded = encode(updated.encode("utf-8")).decode("ascii")
        if not encoded.endswith("="):
            reencoded = reencoded.rstrip("=")
        start, end = match.span(1)
        whole = match.group(0)
        offset = match.start(0)
        return whole[: start - offset] + reencoded + whole[end - offset:]

    return CURSOR_DEEPLINK.sub(repin, text), count


def main(argv: list[str]) -> int:
    if len(argv) != 2 or not SEMVER.match(argv[1]):
        print("usage: bump_version.py <semver>", file=sys.stderr)
        return 2
    new = argv[1]
    pending: dict[Path, str] = {}
    changed: list[str] = []
    replacement_count = 0
    for rel, pattern, template in TARGETS:
        path = ROOT / rel
        if not path.exists():
            print(f"  {rel} missing; skipping generated artifact")
            continue
        text = pending.get(path)
        if text is None:
            text = path.read_text(encoding="utf-8")
        updated, n = re.subn(
            pattern,
            template.format(v=new, v_ident=new.replace(".", "_")),
            text,
            flags=re.MULTILINE,
        )
        if n == 0:
            print(f"!! no match in {rel}", file=sys.stderr)
            return 1
        pending[path] = updated
        changed.append(rel)
        replacement_count += n

    for path, updated in list(pending.items()):
        repinned, n = _rewrite_cursor_links(updated, new)
        if n:
            pending[path] = repinned
            replacement_count += n

    for path, updated in pending.items():
        path.write_text(updated, encoding="utf-8")
    artifacts: list[str] = []
    if ROOT / MCPB_MANIFEST in pending:
        bundle = rebuild_mcpb(ROOT)
        artifacts.append(bundle.relative_to(ROOT).as_posix())
    for rel in dict.fromkeys(changed):
        print(f"  {rel} -> {new}")
    for rel in artifacts:
        print(f"  {rel} -> rebuilt")
    file_count = len(pending) + len(artifacts)
    print(f"bumped {replacement_count} target(s) across {file_count} file(s) to {new}")

    # TARGETS above is a hand-maintained list, so it cannot know about a version
    # surface added after it was last edited -- that is exactly how seven
    # manifests kept 1.0.81 through the 1.0.82 bump while everything beside them
    # moved. Sweeping the tree here means the person running the bump learns
    # immediately, instead of a release shipping with a manifest that tells its
    # host the wrong version.
    checker = ROOT / "scripts" / "check_version_staleness.py"
    if not (ROOT / ".git").exists():
        # A synthetic tree, not the repository -- `tests/test_bump_version.py`
        # points ROOT at a fixture directory to exercise the rewrite logic.
        # Sweeping it would report every unrelated fixture string. The sweep is
        # a property of the real repository, so it is skipped here rather than
        # failing a test that is not about it.
        return 0
    print()
    if not checker.exists():
        # Inside the real repository the sweep is not optional: without it a
        # bump can silently leave a manifest behind, which is the defect this
        # step exists to catch.
        print("!! check_version_staleness.py is missing; bump is UNVERIFIED",
              file=sys.stderr)
        return 1
    result = subprocess.run(
        [sys.executable, str(checker)], cwd=str(ROOT),
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    print(result.stdout.rstrip())
    if result.returncode != 0:
        print(
            "\n!! The bump left a version behind. Add each file above to TARGETS "
            "in this script, then re-run.",
            file=sys.stderr,
        )
        return result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
