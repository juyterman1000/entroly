"""Public package-registry distribution counts, never customer usage."""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from typing import Any


PYPI_RECENT_URL = "https://pypistats.org/api/packages/entroly/recent"
NPM_MONTH_URL = "https://api.npmjs.org/downloads/point/last-month/entroly"


def _fetch_json(url: str, *, timeout: float = 10.0) -> dict[str, Any]:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("report endpoints must be absolute HTTPS URLs")
    headers = {"Accept": "application/json", "User-Agent": "entroly-adoption-report/1"}
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read())
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object from {parsed.hostname}")
    return payload


def registry_downloads() -> dict[str, int]:
    pypi = _fetch_json(PYPI_RECENT_URL)
    npm = _fetch_json(NPM_MONTH_URL)
    pypi_month = int((pypi.get("data") or {}).get("last_month", 0) or 0)
    npm_month = int(npm.get("downloads", 0) or 0)
    return {
        "pypi_last_month": max(0, pypi_month),
        "npm_last_month": max(0, npm_month),
        "combined_last_month": max(0, pypi_month) + max(0, npm_month),
    }


def build_report() -> dict[str, Any]:
    return {
        "schema_version": "entroly.adoption-report.v2",
        "registry_downloads": registry_downloads(),
        "interpretation": {
            "actual_unique_user_adoption_rate_known": False,
            "downloads_are_unique_users": False,
            "money_savings_are_provider_verified": False,
            "reason": "Registry counts include repeat, CI, and automated downloads.",
        },
    }


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(build_report(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
