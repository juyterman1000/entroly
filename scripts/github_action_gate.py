"""Fail-closed runner for Entroly's root composite GitHub Action (action.yml).

Reads inputs exclusively from environment variables (never shell-interpolated
YAML expressions), executes ``entroly verify-claims`` and/or input-traced
``entroly-work evidence run`` with ``shell=False``, writes structured action
outputs to ``$GITHUB_OUTPUT``, and appends an auditable Markdown receipt table
to ``$GITHUB_STEP_SUMMARY``.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any


def _truthy(raw: str | None, *, default: bool = False) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _write_github_outputs(outputs: dict[str, str]) -> None:
    output_file = os.environ.get("GITHUB_OUTPUT", "").strip()
    if not output_file:
        return
    path = Path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for key, value in outputs.items():
            clean = str(value).replace("\r", " ").replace("\n", " ")
            handle.write(f"{key}={clean}\n")


def _append_step_summary(markdown: str) -> None:
    summary_file = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if not summary_file:
        return
    path = Path(summary_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(markdown)
        if not markdown.endswith("\n"):
            handle.write("\n")


def _split_command(raw_command: str) -> list[str]:
    text = raw_command.strip()
    if not text:
        return []
    argv = shlex.split(text, posix=True)
    if not argv:
        raise ValueError("verify-command produced an empty argv list")
    return argv


def _format_summary(receipt: dict[str, Any]) -> str:
    lines = [
        "## Entroly Verification Gate",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| **Overall Verdict** | `{receipt['verdict']}` |",
        f"| **Self-Check (`verify-claims`)** | `{receipt['self_check']}` |",
    ]
    if receipt.get("verify_command"):
        lines.extend(
            [
                f"| **Command** | `{receipt['verify_command']}` |",
                f"| **Exit Code** | `{receipt['exit_code']}` |",
                f"| **Evidence Record ID** | `{receipt.get('record_id') or 'n/a'}` |",
                f"| **Record Digest** | `{receipt.get('record_digest') or 'n/a'}` |",
                f"| **Input Trace Complete** | `{str(receipt.get('trace_complete', False)).lower()}` |",
            ]
        )
    lines.append("")
    lines.append(
        "_Local-first deterministic verification (`extra_model_calls = 0`). "
        "Verdicts reflect command exit status and traced repository inputs, not universal correctness proofs._"
    )
    return "\n".join(lines) + "\n"


def run_gate(env: dict[str, str] | None = None) -> tuple[int, dict[str, Any]]:
    cfg = dict(os.environ if env is None else env)
    working_dir = Path(cfg.get("INPUT_WORKING_DIRECTORY", ".") or ".").resolve()
    verify_command = (cfg.get("INPUT_VERIFY_COMMAND") or "").strip()
    check_name = (cfg.get("INPUT_CHECK_NAME") or "ci-verification").strip() or "ci-verification"
    run_self_check = _truthy(cfg.get("INPUT_SELF_CHECK"), default=True)
    timeout_raw = (cfg.get("INPUT_TIMEOUT_SECONDS") or "").strip()

    if not working_dir.is_dir():
        raise FileNotFoundError(f"working-directory does not exist: {working_dir}")

    if not run_self_check and not verify_command:
        raise ValueError(
            "Fail-closed configuration error: enable self-check or supply verify-command."
        )

    receipt: dict[str, Any] = {
        "schema_version": 1,
        "working_directory": str(working_dir),
        "self_check": "skipped",
        "verify_command": verify_command,
        "check_name": check_name,
        "verdict": "pass",
        "exit_code": 0,
        "record_id": "",
        "record_digest": "",
        "trace_complete": False,
    }

    child_env = {**cfg, "PYTHONIOENCODING": "utf-8", "ENTROLY_NO_DOCKER": "1"}

    if run_self_check:
        proc = subprocess.run(
            [sys.executable, "-m", "entroly.cli", "verify-claims"],
            cwd=str(working_dir),
            env=child_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.stdout:
            sys.stdout.write(proc.stdout)
        if proc.stderr:
            sys.stderr.write(proc.stderr)
        if proc.returncode != 0:
            receipt["self_check"] = "fail"
            receipt["verdict"] = "fail"
            receipt["exit_code"] = proc.returncode or 1
        else:
            receipt["self_check"] = "pass"

    if receipt["verdict"] == "pass" and verify_command:
        argv = _split_command(verify_command)
        cmd = [
            sys.executable,
            "-m",
            "entroly.work_graph_cli",
            "--project",
            str(working_dir),
            "--json",
            "evidence",
            "run",
            "--name",
            check_name,
            "--agent",
            "github-actions",
        ]
        if timeout_raw:
            float(timeout_raw)  # validate numeric before forwarding
            cmd.extend(["--timeout", timeout_raw])
        cmd.append("--")
        cmd.extend(argv)

        proc = subprocess.run(
            cmd,
            cwd=str(working_dir),
            env=child_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.stderr:
            sys.stderr.write(proc.stderr)

        payload: dict[str, Any] = {}
        raw_out = (proc.stdout or "").strip()
        if raw_out:
            try:
                payload = json.loads(raw_out)
            except json.JSONDecodeError:
                sys.stdout.write(raw_out + "\n")

        if not payload or payload.get("status") != "ok":
            receipt["verdict"] = "fail"
            receipt["exit_code"] = proc.returncode if proc.returncode != 0 else 1
            receipt["error"] = payload.get("detail") or "evidence run failed to produce a valid record"
        else:
            ev_verdict = str(payload.get("verdict") or "fail")
            ev_exit = int(payload.get("exit_code", 1))
            trace = payload.get("trace") if isinstance(payload.get("trace"), dict) else {}
            receipt["record_id"] = str(payload.get("record_id") or "")
            receipt["record_digest"] = str(payload.get("record_digest") or "")
            receipt["trace_complete"] = bool(trace.get("complete", False))
            receipt["inputs"] = payload.get("inputs") or {}
            receipt["exit_code"] = ev_exit
            if ev_verdict not in {"pass", "passed"} or ev_exit != 0:
                receipt["verdict"] = "fail"
                if receipt["exit_code"] == 0:
                    receipt["exit_code"] = 1
            output_preview = payload.get("output")
            if isinstance(output_preview, dict):
                for key_name, target in (
                    ("stdout", sys.stdout),
                    ("stdout_tail", sys.stdout),
                    ("stderr", sys.stderr),
                    ("stderr_tail", sys.stderr),
                ):
                    chunk = output_preview.get(key_name)
                    if isinstance(chunk, str) and chunk.strip():
                        target.write(chunk if chunk.endswith("\n") else chunk + "\n")

    receipt_dir = Path(
        cfg.get("INPUT_RECEIPT_DIR")
        or cfg.get("RUNNER_TEMP")
        or str(working_dir / ".entroly")
    ).resolve()
    receipt_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = receipt_dir / "entroly-ci-receipt.json"
    receipt_path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    receipt["receipt_path"] = str(receipt_path)

    return (0 if receipt["verdict"] == "pass" else int(receipt["exit_code"] or 1)), receipt


def main() -> int:
    try:
        exit_code, receipt = run_gate()
    except Exception as exc:  # noqa: BLE001 - fail closed on bad configuration
        _write_github_outputs(
            {
                "verdict": "fail",
                "exit-code": "2",
                "self-check": "error",
                "record-id": "",
                "record-digest": "",
                "trace-complete": "false",
                "receipt-path": "",
            }
        )
        _append_step_summary(
            f"## Entroly Verification Gate\n\n**Configuration Error:** `{exc}`\n"
        )
        print(f"Entroly verification gate failed closed: {exc}", file=sys.stderr)
        return 2

    _write_github_outputs(
        {
            "verdict": str(receipt["verdict"]),
            "exit-code": str(receipt["exit_code"]),
            "self-check": str(receipt["self_check"]),
            "record-id": str(receipt.get("record_id") or ""),
            "record-digest": str(receipt.get("record_digest") or ""),
            "trace-complete": "true" if receipt.get("trace_complete") else "false",
            "receipt-path": str(receipt.get("receipt_path") or ""),
        }
    )
    _append_step_summary(_format_summary(receipt))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
