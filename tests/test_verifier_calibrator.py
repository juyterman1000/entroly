from __future__ import annotations

import threading

from entroly.verifiers.calibrator import LAMBDA_DEFAULT, Calibrator


def test_all_stats_does_not_deadlock(tmp_path) -> None:
    calibrator = Calibrator(tmp_path / "calibration.json")
    calibrator.get("python")
    result: dict = {}

    worker = threading.Thread(
        target=lambda: result.update(stats=calibrator.all_stats()), daemon=True
    )
    worker.start()
    worker.join(timeout=5)

    assert not worker.is_alive(), "all_stats() deadlocked on its own lock"
    assert result["stats"]["python"]["lambda_"] == LAMBDA_DEFAULT
