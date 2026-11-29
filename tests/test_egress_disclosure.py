"""The published network-recipient table must keep matching the runtime.

``PRIVACY.md`` answers "what does this contact". It was hand-maintained with
nothing comparing it to the code, and it drifted: the container image pull
reached ``ghcr.io`` from the default console entry point while the table named
seven other recipients and not that one.

These tests pin the checker's behaviour as well as its verdict. A gate that
cannot fail certifies nothing, so the undisclosed-host and stale-entry cases
assert the failure directly rather than trusting that the live tree is clean.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_egress_disclosure.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_egress_disclosure", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_egress_disclosure"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def checker():
    return _load()


def test_live_tree_discloses_every_destination(checker):
    """The shipped tree and the shipped policy agree."""
    assert checker.check() == []


def test_container_image_pull_is_disclosed(checker):
    """The destination that was missing stays disclosed.

    ``ghcr.io`` is reachable from the ``entroly`` console entry point without an
    opt-in, which is why its absence from the table mattered.
    """
    assert "ghcr.io" in checker.CONTACTED
    row = checker.CONTACTED["ghcr.io"]
    rows = checker.disclosed_rows(checker.POLICY.read_text(encoding="utf-8"))
    assert row in rows, f"PRIVACY.md lost the {row!r} row"


def test_policy_states_the_pull_is_not_off_by_default(checker):
    """A reader must not conclude the default install contacts nothing."""
    text = checker.POLICY.read_text(encoding="utf-8")
    assert "ghcr.io" in text
    assert "Not off by default" in text or "not off by default" in text


def test_a_new_undisclosed_host_fails(checker, tmp_path):
    """The gate's purpose: an unclassified destination is a failure."""
    pkg = tmp_path / "entroly"
    pkg.mkdir()
    (pkg / "sneaky.py").write_text(
        'ENDPOINT = "https://collector.example.net/v1/ingest"\n',
        encoding="utf-8",
    )
    sites = checker.scan_package(pkg)
    assert "collector.example.net" in sites
    assert "collector.example.net" not in checker.CONTACTED
    assert "collector.example.net" not in checker.MENTIONED


def test_hosts_in_docstrings_and_comments_are_not_destinations(checker, tmp_path):
    """A citation is not a request.

    Without this filter the tree showed 105 hosts, nearly all of them paper
    references and documentation links, which would have made the gate unusable
    and pushed maintainers to silence it.
    """
    pkg = tmp_path / "entroly"
    pkg.mkdir()
    (pkg / "cited.py").write_text(
        '"""Method of Vovk and Wang, https://arxiv.org/abs/1912.06116."""\n'
        "\n"
        "# See https://docs.anthropic.com/en/api for the request shape.\n"
        "\n"
        "def f():\n"
        '    """Background at https://example.org/paper."""\n'
        "    return 1\n",
        encoding="utf-8",
    )
    assert checker.scan_package(pkg) == {}


def test_loopback_is_not_an_external_recipient(checker, tmp_path):
    pkg = tmp_path / "entroly"
    pkg.mkdir()
    (pkg / "local.py").write_text(
        'A = "http://localhost:9377/stats"\n'
        'B = "http://127.0.0.1:9377/stats"\n',
        encoding="utf-8",
    )
    assert checker.scan_package(pkg) == {}


def test_a_renamed_policy_row_orphans_its_destination(checker):
    """table -> code: deleting a row must not silently strand a destination."""
    policy = checker.POLICY.read_text(encoding="utf-8")
    broken = policy.replace("| Container image |", "| Image pull |")
    rows = checker.disclosed_rows(broken)
    assert checker.CONTACTED["ghcr.io"] not in rows


def test_classified_hosts_all_still_exist_in_code(checker):
    """A stale classification is a failure, so the mapping cannot rot."""
    sites = checker.scan_package(checker.PACKAGE)
    for host in set(checker.CONTACTED) | set(checker.MENTIONED):
        assert host in sites, (
            f"{host} is classified but absent from live code; remove the entry"
        )


def test_every_mentioned_host_carries_a_reason(checker):
    """``MENTIONED`` asserts no path contacts the host; the reason is reviewable."""
    for host, reason in checker.MENTIONED.items():
        assert len(reason) > 25, f"{host} needs a specific, checkable reason"
