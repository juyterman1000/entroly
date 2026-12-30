from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/juyterman1000/entroly"
HOMEPAGE = "https://juyterman1000.github.io/entroly/"
CATEGORY = "context engineering"
PRODUCT_IDENTITY = "context assurance"
PACKAGE_KEYWORDS = {
    "ai-agents",
    "ai-cost-optimization",
    "context-assurance",
    "context-engineering",
    "context-compression",
    "context-management",
    "context-optimization",
    "llm-cost-optimization",
    "mcp",
    "model-context-protocol",
    "reduce-ai-costs",
    "token-reduction",
}


def _text(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def _json(path: str) -> dict:
    return json.loads(_text(path))


def _toml_section(path: str, section: str) -> str:
    match = re.search(
        rf"(?ms)^\[{re.escape(section)}\]\s*(.*?)(?=^\[|\Z)",
        _text(path),
    )
    assert match is not None, f"{path} is missing [{section}]"
    return match.group(1)


def test_readme_first_folds_explain_their_supported_product_profiles() -> None:
    # The first two phrases are the frozen headline and promise. They are
    # pinned verbatim so the positioning cannot drift silently -- which is the
    # point of freezing it -- and so any deliberate change has to come here and
    # say so. Changing the README headline without this line is what makes the
    # discovery gate fail with a diff nobody reads.
    #
    # The remaining phrases are capability claims rather than wording, so they
    # survive a rewrite of the headline and are what actually keeps the first
    # fold explaining the product.
    readme_first_fold = _text("README.md")[:7_500].casefold()
    for phrase in (
        '<h1 align="center">entroly · the local-first ai verification and reliability layer</h1>',
        "select context for coding agents and llm apps, recover omitted evidence, check answers\n"
        "against source, and pick up work in another agent.",
        "content-addressed evidence",
        "recoverable context compression",
        "token-efficiency",
        "local-first",
    ):
        assert phrase in readme_first_fold, (
            f"the README first fold no longer contains {phrase!r}; if the "
            "positioning changed on purpose, update this list in the same commit"
        )
    for client in (
        "claude code",
        "codex",
        "openclaw",
        "github copilot",
        "mcp",
    ):
        assert client in readme_first_fold, f"README.md does not identify {client} above the fold"

    pypi_first_fold = _text("PYPI_README.md")[:7_500].casefold()
    for phrase in (
        "entroly — context assurance that helps lower ai costs",
        PRODUCT_IDENTITY,
        "unnecessary ai context",
        "recoverable",
        "no agent-architecture rewrite",
        "one-time setup",
    ):
        assert phrase in pypi_first_fold
    for client in (
        "claude code",
        "codex",
        "openclaw",
        "hermes agent",
        "opencode",
        "github copilot",
        "local models",
        "mcp",
    ):
        assert client in pypi_first_fold, f"PYPI_README.md does not identify {client} above the fold"


def test_readmes_keep_cost_and_quality_claims_bounded() -> None:
    combined = (_text("README.md") + _text("PYPI_README.md")).casefold()
    required = (
        "does not promise a universal compression percentage",
        "fixed-price subscription",
        "subscription price may not change",
        "not a provider invoice",
        "does not establish universal truth",
        "not shipped yet",
    )
    for phrase in required:
        assert phrase in combined

    forbidden = (
        "we guarantee savings",
        "guaranteed savings",
        "zero setup required",
        "works with every ai app",
    )
    for phrase in forbidden:
        assert phrase not in combined


def test_python_package_metadata_is_searchable_and_connected() -> None:
    pyproject = _text("pyproject.toml")
    project = _toml_section("pyproject.toml", "project")
    urls = _toml_section("pyproject.toml", "project.urls")
    assert "Context Assurance" in project
    assert "AI costs" in project or "AI cost" in project
    assert REPOSITORY in urls
    assert HOMEPAGE in urls
    for keyword in PACKAGE_KEYWORDS:
        assert f'"{keyword}"' in pyproject


def test_npm_packages_share_cost_discovery_terms_and_trust_links() -> None:
    # The published npm surfaces. There is no root package.json and no
    # entroly-mcp/ directory; these are the manifests the publish workflows
    # actually consume, so asserting against them checks what ships.
    for package_path in (
        "entroly/npm/package.json",
        "entroly/npm-alias/package.json",
        "entroly-wasm/package.json",
    ):
        package = _json(package_path)
        keywords = set(package.get("keywords", []))
        assert {
            "ai-cost-optimization",
            "context-assurance",
            "context-engineering",
        } <= keywords
        assert package["homepage"] == HOMEPAGE
        assert package["repository"]["url"].endswith("juyterman1000/entroly.git")


def test_mcp_and_docs_metadata_keep_the_verified_context_os_boundary() -> None:
    # `server.json` IS the MCP registry descriptor -- it is what
    # .github/workflows/publish-mcp-registry.yml publishes. There is no
    # separate mcp.json (.vscode/mcp.json is an editor server config, a
    # different artifact).
    server = _json("server.json")
    for payload in (server,):
        serialized = json.dumps(payload).casefold()
        assert CATEGORY in serialized
        assert PRODUCT_IDENTITY in serialized
        assert "ai cost" in serialized or "cost optimization" in serialized
        assert REPOSITORY in json.dumps(payload)


def test_openclaw_listing_names_its_category_without_provider_overclaims() -> None:
    # The committed OpenClaw descriptor. The clawhub-*.json files in
    # publish-openclaw-clawhub.yml are API responses from the
    # publish/validate/moderation calls, not source metadata.
    listing = _json("integrations/openclaw/openclaw.plugin.json")
    serialized = json.dumps(listing).casefold()
    assert CATEGORY in serialized
    assert PRODUCT_IDENTITY in serialized
    assert "provider authentication" in serialized
    assert "guaranteed" not in serialized
