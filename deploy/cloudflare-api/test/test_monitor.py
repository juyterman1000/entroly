import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('monitor', Path(__file__).parents[1] / 'scripts/monitor.py')
monitor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(monitor)


class MonitorTests(unittest.TestCase):
    def test_healthy_and_missing_data_do_not_invent_burn(self):
        self.assertFalse(monitor.evaluate([], 10000)[0])
        self.assertFalse(monitor.evaluate([[10000 - i * 300, True, 200] for i in range(72)], 10000)[0])

    def test_fast_burn_needs_both_windows(self):
        samples = [[10000 - i * 300, i != 0, 200] for i in range(12)][::-1]
        self.assertTrue(monitor.evaluate(samples, 10000)[0])
        samples[-1][1] = True
        samples[-2][1] = False
        self.assertFalse(monitor.evaluate(samples, 10000)[0])

    def test_two_recent_failures_alert_without_a_fake_full_window(self):
        self.assertTrue(monitor.evaluate([[9700, False, 10000], [10000, False, 10000]], 10000)[0])
        self.assertFalse(monitor.evaluate([[1000, False, 10000], [10000, False, 10000]], 10000)[0])

    def test_latency_requires_sustained_sample_coverage(self):
        self.assertTrue(monitor.evaluate([[30000 - i * 300, True, 1200] for i in range(72)][::-1], 30000)[0])


if __name__ == '__main__':
    unittest.main()
