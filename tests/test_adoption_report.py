from scripts import adoption_report


def test_adoption_report_uses_only_public_registry_counts(monkeypatch):
    seen = []

    def fake_fetch(url):
        seen.append(url)
        if url == adoption_report.PYPI_RECENT_URL:
            return {"data": {"last_month": 800}}
        if url == adoption_report.NPM_MONTH_URL:
            return {"downloads": 200}
        raise AssertionError("unexpected endpoint")

    monkeypatch.setattr(adoption_report, "_fetch_json", fake_fetch)
    report = adoption_report.build_report()
    assert seen == [adoption_report.PYPI_RECENT_URL, adoption_report.NPM_MONTH_URL]
    assert report["registry_downloads"]["combined_last_month"] == 1000
    assert report["interpretation"]["actual_unique_user_adoption_rate_known"] is False
    assert report["interpretation"]["money_savings_are_provider_verified"] is False
    assert set(report) == {"schema_version", "registry_downloads", "interpretation"}
