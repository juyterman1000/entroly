from __future__ import annotations

import threading
import time
from pathlib import Path

from entroly import watch_mode


def test_watch_loop_does_not_retrigger_on_its_own_output(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (root / "a.py").write_text("x = 1\n", encoding="utf-8")
    output = root / "packed.md"
    calls: list[int] = []

    def pack() -> str:
        calls.append(1)
        return f"packed {len(calls)}\n"

    monkeypatch.setattr(watch_mode, "_try_watchdog_watcher", lambda *_args: False)
    worker = threading.Thread(
        target=watch_mode.run_watch_loop,
        args=(root, pack, output),
        kwargs={"interval": 0.1, "quiet": True},
        daemon=True,
    )
    worker.start()
    time.sleep(0.3)
    with open(root / "a.py", "a", encoding="utf-8") as handle:
        handle.write("y = 2\n")
    time.sleep(1.2)

    assert len(calls) == 2
    assert output.read_text(encoding="utf-8") == "packed 2\n"
