from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "commit-identity-guard.yml"
DEPENDABOT = ROOT / ".github" / "dependabot.yml"
OWNER_EMAIL = "208309368+juyterman1000@users.noreply.github.com"
BOT_EMAIL = "41898282+github-actions[bot]@users.noreply.github.com"


def _guard_script() -> str:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    marker = "          python - <<'PY'\n"
    script = workflow.split(marker, 1)[1].split("\n          PY", 1)[0]
    return textwrap.dedent(script)


def _git(repo: Path, *args: str, env: dict[str, str] | None = None) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _identity_env(
    *, author_name: str, author_email: str, committer_name: str, committer_email: str
) -> dict[str, str]:
    return {
        **os.environ,
        "GIT_AUTHOR_NAME": author_name,
        "GIT_AUTHOR_EMAIL": author_email,
        "GIT_COMMITTER_NAME": committer_name,
        "GIT_COMMITTER_EMAIL": committer_email,
    }


def _write_release_files(repo: Path, version: str, sha256: str) -> None:
    formula = repo / "packaging" / "homebrew" / "entroly.rb"
    release_test = repo / "tests" / "test_release_surface.py"
    formula.parent.mkdir(parents=True, exist_ok=True)
    release_test.parent.mkdir(parents=True, exist_ok=True)
    formula.write_text(
        "\n".join(
            (
                "class Entroly < Formula",
                f'  url "https://files.pythonhosted.org/packages/source/e/entroly/entroly-{version}.tar.gz"',
                f'  sha256 "{sha256}"',
                "end",
                "",
            )
        ),
        encoding="utf-8",
    )
    release_test.write_text(
        "\n".join(
            (
                f'HOMEBREW_FORMULA_VERSION = "{version}"',
                f'HOMEBREW_FORMULA_SHA256 = "{sha256}"',
                "",
            )
        ),
        encoding="utf-8",
    )


def _init_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _write_release_files(repo, "1.0.60", "a" * 64)
    _git(repo, "add", ".")
    owner = _identity_env(
        author_name="juyterman1000",
        author_email=OWNER_EMAIL,
        committer_name="juyterman1000",
        committer_email=OWNER_EMAIL,
    )
    _git(repo, "commit", "-m", "Release baseline", env=owner)
    return repo, _git(repo, "rev-parse", "HEAD")


def _homebrew_bot_commit(
    repo: Path,
    *,
    include_owner_trailer: bool = True,
    include_unrelated_path: bool = False,
) -> str:
    _write_release_files(repo, "1.0.61", "b" * 64)
    if include_unrelated_path:
        (repo / "README.md").write_text("unexpected\n", encoding="utf-8")
    _git(repo, "add", ".")
    args = ["commit", "-m", "Update Homebrew formula for 1.0.61 (#141)"]
    if include_owner_trailer:
        args.extend(["-m", f"Co-authored-by: juyterman1000 <{OWNER_EMAIL}>"])
    bot = _identity_env(
        author_name="github-actions[bot]",
        author_email=BOT_EMAIL,
        committer_name="GitHub",
        committer_email="noreply@github.com",
    )
    _git(repo, *args, env=bot)
    return _git(repo, "rev-parse", "HEAD")


def _run_guard(
    repo: Path,
    tmp_path: Path,
    *,
    event_name: str,
    event: dict[str, object],
) -> subprocess.CompletedProcess[str]:
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps(event), encoding="utf-8")
    env = {
        **os.environ,
        "EXPECTED_LOGIN": "juyterman1000",
        "EXPECTED_NOREPLY_EMAIL": OWNER_EMAIL,
        "EXPECTED_ACCOUNT_EMAIL": "fastrunner10090@gmail.com",
        "GITHUB_EVENT_NAME": event_name,
        "GITHUB_EVENT_PATH": str(event_path),
    }
    return subprocess.run(
        [sys.executable, "-c", _guard_script()],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
    )


def _push_event(before: str, after: str, *, sender: str = "juyterman1000") -> dict[str, object]:
    return {
        "before": before,
        "after": after,
        "ref": "refs/heads/main",
        "sender": {"login": sender},
    }


def test_owner_merged_homebrew_automation_commit_is_allowed(tmp_path: Path) -> None:
    repo, before = _init_repo(tmp_path)
    after = _homebrew_bot_commit(repo)

    result = _run_guard(
        repo,
        tmp_path,
        event_name="push",
        event=_push_event(before, after),
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Commit identity OK" in result.stdout


def test_homebrew_automation_commit_cannot_change_an_unrelated_path(tmp_path: Path) -> None:
    repo, before = _init_repo(tmp_path)
    after = _homebrew_bot_commit(repo, include_unrelated_path=True)

    result = _run_guard(
        repo,
        tmp_path,
        event_name="push",
        event=_push_event(before, after),
    )

    assert result.returncode == 1
    assert "author is github-actions[bot]" in result.stdout


def test_homebrew_automation_commit_requires_owner_coauthor(tmp_path: Path) -> None:
    repo, before = _init_repo(tmp_path)
    after = _homebrew_bot_commit(repo, include_owner_trailer=False)

    result = _run_guard(
        repo,
        tmp_path,
        event_name="push",
        event=_push_event(before, after),
    )

    assert result.returncode == 1
    assert "author is github-actions[bot]" in result.stdout


def test_homebrew_automation_commit_requires_owner_triggered_main_push(tmp_path: Path) -> None:
    repo, before = _init_repo(tmp_path)
    after = _homebrew_bot_commit(repo)

    result = _run_guard(
        repo,
        tmp_path,
        event_name="push",
        event=_push_event(before, after, sender="github-actions[bot]"),
    )

    assert result.returncode == 1
    assert "author is github-actions[bot]" in result.stdout


def test_bot_author_exception_is_never_used_for_pull_requests(tmp_path: Path) -> None:
    repo, before = _init_repo(tmp_path)
    after = _homebrew_bot_commit(repo)
    event = {
        "pull_request": {
            "base": {"sha": before},
            "head": {"sha": after},
        }
    }

    result = _run_guard(
        repo,
        tmp_path,
        event_name="pull_request",
        event=event,
    )

    assert result.returncode == 1
    assert "author is github-actions[bot]" in result.stdout


DEPENDABOT_EMAIL = "49699333+dependabot[bot]@users.noreply.github.com"


def _dependabot_commit(
    repo: Path,
    *,
    subject: str,
    include_source_path: bool = False,
) -> str:
    """A Dependabot-authored commit, optionally reaching outside dependency files."""

    manifest = repo / "entroly-core"
    manifest.mkdir(exist_ok=True)
    (manifest / "Cargo.toml").write_text('ureq = "3"\n', encoding="utf-8")
    if include_source_path:
        src = manifest / "src"
        src.mkdir(exist_ok=True)
        (src / "proxy.rs").write_text("// hand-written migration\n", encoding="utf-8")
    _git(repo, "add", ".")
    bot = _identity_env(
        author_name="dependabot[bot]",
        author_email=DEPENDABOT_EMAIL,
        committer_name="GitHub",
        committer_email="noreply@github.com",
    )
    _git(repo, "commit", "-m", subject, env=bot)
    return _git(repo, "rev-parse", "HEAD")


def test_dependabot_chore_deps_subject_is_accepted(tmp_path: Path) -> None:
    """Dependabot derives its prefix from repository commit style.

    It moved from `build(deps)` to `chore(deps)`, which the guard's subject
    pattern did not accept -- so #326 and #328 both failed this guard on main
    for the wording of their subject alone.
    """

    repo, before = _init_repo(tmp_path)
    after = _dependabot_commit(
        repo, subject="chore(deps): bump ureq from 2.12.1 to 3.4.0 in /entroly-core (#326)"
    )

    result = _run_guard(repo, tmp_path, event_name="push", event=_push_event(before, after))

    assert result.returncode == 0, result.stdout + result.stderr


def test_dependabot_build_deps_subject_is_still_accepted(tmp_path: Path) -> None:
    """The older prefix is still in history and must keep passing."""

    repo, before = _init_repo(tmp_path)
    after = _dependabot_commit(
        repo, subject="build(deps-dev): update tiktoken requirement to >=0.9,<0.14 (#157)"
    )

    result = _run_guard(repo, tmp_path, event_name="push", event=_push_event(before, after))

    assert result.returncode == 0, result.stdout + result.stderr


def test_dependabot_commit_cannot_carry_hand_written_source(tmp_path: Path) -> None:
    """The path scope is the real boundary, and widening the subject keeps it.

    A maintainer who pushes a migration onto a Dependabot branch produces a
    squash commit authored by Dependabot over hand-written source. That must
    stay rejected regardless of how the subject is worded.
    """

    repo, before = _init_repo(tmp_path)
    after = _dependabot_commit(
        repo,
        subject="chore(deps): bump ureq from 2.12.1 to 3.4.0 in /entroly-core (#326)",
        include_source_path=True,
    )

    result = _run_guard(repo, tmp_path, event_name="push", event=_push_event(before, after))

    assert result.returncode == 1
    assert "author is dependabot[bot]" in result.stdout


# One representative manifest set per ecosystem Dependabot may be configured
# with. Keyed by the `package-ecosystem` value used in .github/dependabot.yml.
ECOSYSTEM_MANIFESTS = {
    "pip": ("pyproject.toml", "requirements.txt"),
    "cargo": ("Cargo.toml", "Cargo.lock"),
    "npm": ("package.json", "package-lock.json"),
    "docker": ("Dockerfile", "Dockerfile.entroly"),
    "github-actions": (".github/workflows/ci.yml",),
    "gradle": (
        "build.gradle.kts",
        "settings.gradle.kts",
        "gradlew",
        "gradlew.bat",
        "gradle/wrapper/gradle-wrapper.jar",
        "gradle/wrapper/gradle-wrapper.properties",
    ),
}


def _ecosystem_paths(ecosystem: str, directory: str) -> list[str]:
    """Repository-relative paths Dependabot rewrites for one configured update."""

    base = directory.strip("/")
    if ecosystem == "docker":
        manifests = [p.relative_to(ROOT).as_posix() for p in (ROOT / base).glob("Dockerfile*")
                     if p.name in ECOSYSTEM_MANIFESTS[ecosystem]]
        assert manifests, f"No Dockerfile tracked in {directory}"
        return manifests
    paths = []
    for name in ECOSYSTEM_MANIFESTS[ecosystem]:
        # Workflow bumps are written where the workflows live, not under the
        # configured directory.
        paths.append(name if name.startswith(".github/") else f"{base}/{name}" if base else name)
    return paths


def _dependabot_commit_touching(repo: Path, paths: list[str], *, subject: str) -> str:
    for path in paths:
        target = repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("bumped\n", encoding="utf-8")
    _git(repo, "add", ".")
    bot = _identity_env(
        author_name="dependabot[bot]",
        author_email=DEPENDABOT_EMAIL,
        committer_name="GitHub",
        committer_email="noreply@github.com",
    )
    _git(repo, "commit", "-m", subject, env=bot)
    return _git(repo, "rev-parse", "HEAD")


def test_every_configured_dependabot_ecosystem_has_trusted_paths(tmp_path: Path) -> None:
    """dependabot.yml and the guard's path scope are one change, not two.

    Enabling an ecosystem without listing the files it rewrites in
    dependency_path() fails silently: nothing reports a misconfiguration, and
    every pull request that ecosystem opens is rejected as an untrusted author
    instead. The Gradle entry shipped that way and #466 went red on this guard
    alone, with its build green.
    """

    updates = yaml.safe_load(DEPENDABOT.read_text(encoding="utf-8"))["updates"]

    configured = {update["package-ecosystem"] for update in updates}
    unrecorded = sorted(configured - set(ECOSYSTEM_MANIFESTS))
    assert not unrecorded, (
        f"No representative manifests recorded for {unrecorded}. Add them to "
        "ECOSYSTEM_MANIFESTS and make sure dependency_path() in "
        "commit-identity-guard.yml accepts them."
    )

    paths: list[str] = []
    for update in updates:
        directories = update.get("directories") or [update["directory"]]
        for directory in directories:
            paths.extend(_ecosystem_paths(update["package-ecosystem"], directory))

    repo, before = _init_repo(tmp_path)
    after = _dependabot_commit_touching(
        repo, paths, subject="chore(deps): bump every configured ecosystem (#1)"
    )

    result = _run_guard(repo, tmp_path, event_name="push", event=_push_event(before, after))

    assert result.returncode == 0, (
        "A path Dependabot is configured to rewrite is outside the guard's trust "
        f"scope.\n{result.stdout}{result.stderr}"
    )


def test_dependabot_gradle_wrapper_bump_is_accepted(tmp_path: Path) -> None:
    """The exact file set of #466, including the wrapper jar and launch scripts."""

    repo, before = _init_repo(tmp_path)
    after = _dependabot_commit_touching(
        repo,
        [
            "extensions/jetbrains/gradle/wrapper/gradle-wrapper.jar",
            "extensions/jetbrains/gradle/wrapper/gradle-wrapper.properties",
            "extensions/jetbrains/gradlew",
            "extensions/jetbrains/gradlew.bat",
        ],
        subject="chore(deps): bump gradle-wrapper from 9.5.0 to 9.7.1 (#466)",
    )

    result = _run_guard(repo, tmp_path, event_name="push", event=_push_event(before, after))

    assert result.returncode == 0, result.stdout + result.stderr


def test_wrapper_jar_is_only_trusted_inside_the_wrapper_directory(tmp_path: Path) -> None:
    """The jar is a binary, so its name alone must not buy trust anywhere.

    CI validates the checksum of a jar in the canonical wrapper location, and
    that validation is the reason the binary is accepted at all. A jar dropped
    somewhere else is never checked, so the guard must not accept it.
    """

    repo, before = _init_repo(tmp_path)
    after = _dependabot_commit_touching(
        repo,
        ["tools/gradle-wrapper.jar"],
        subject="chore(deps): bump gradle-wrapper from 9.5.0 to 9.7.1 (#466)",
    )

    result = _run_guard(repo, tmp_path, event_name="push", event=_push_event(before, after))

    assert result.returncode == 1
    assert "author is dependabot[bot]" in result.stdout


def test_rewind_push_does_not_treat_before_after_as_a_revision_range(
    tmp_path: Path,
) -> None:
    """A force-push to an existing ancestor introduces no new commits.

    Git rejects ``child..parent`` when the child is not an ancestor of the
    parent. The push payload still contains exactly that ordering for a rewind,
    so the guard must use a revision set that is valid for either direction.
    """

    repo, parent = _init_repo(tmp_path)
    (repo / "README.md").write_text("newer tip\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    owner = _identity_env(
        author_name="juyterman1000",
        author_email=OWNER_EMAIL,
        committer_name="juyterman1000",
        committer_email=OWNER_EMAIL,
    )
    _git(repo, "commit", "-m", "Temporary newer tip", env=owner)
    child = _git(repo, "rev-parse", "HEAD")

    result = _run_guard(
        repo,
        tmp_path,
        event_name="push",
        event=_push_event(child, parent),
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Commit identity OK" in result.stdout


def test_divergent_force_push_still_rejects_new_untrusted_commit(
    tmp_path: Path,
) -> None:
    """Handling a rewrite must not turn the identity guard into a bypass."""

    repo, base = _init_repo(tmp_path)
    (repo / "old.txt").write_text("old tip\n", encoding="utf-8")
    _git(repo, "add", "old.txt")
    owner = _identity_env(
        author_name="juyterman1000",
        author_email=OWNER_EMAIL,
        committer_name="juyterman1000",
        committer_email=OWNER_EMAIL,
    )
    _git(repo, "commit", "-m", "Old trusted tip", env=owner)
    before = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "--detach", base)
    (repo / "replacement.txt").write_text("replacement tip\n", encoding="utf-8")
    _git(repo, "add", "replacement.txt")
    untrusted = _identity_env(
        author_name="Untrusted Contributor",
        author_email="untrusted@example.com",
        committer_name="Untrusted Contributor",
        committer_email="untrusted@example.com",
    )
    _git(repo, "commit", "-m", "Replace main history", env=untrusted)
    after = _git(repo, "rev-parse", "HEAD")

    result = _run_guard(
        repo,
        tmp_path,
        event_name="push",
        event=_push_event(before, after),
    )

    assert result.returncode == 1
    assert "author is Untrusted Contributor" in result.stdout
