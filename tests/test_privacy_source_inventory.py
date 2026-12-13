from scripts.audit_privacy_sources import inspect_source


def test_inventory_covers_every_line_without_copying_content():
    source = "import socket\n# harmless\nlogger.info('private-canary')\n"
    report = inspect_source("entroly/sample.py", source)
    assert report["lines"] == 3
    assert report["candidate_lines"] == [
        {"line": 1, "categories": ["network"]},
        {"line": 3, "categories": ["logging"]},
    ]
    assert "private-canary" not in repr(report)


def test_rust_inventory_flags_storage_and_network():
    report = inspect_source("entroly-core/src/sample.rs",
                            "use std::fs;\nlet f = File::create(path);\nlet s = TcpStream::connect(addr);\n")
    assert report["language"] == "rust"
    assert report["lines"] == 3
    assert len(report["candidate_lines"]) == 3
