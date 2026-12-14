"""Synthetic trace parsing regressions: denial is not absence of an attempt."""
import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location(
    "privacy_runtime", Path(__file__).resolve().parents[1] / "scripts" / "verify_privacy_runtime.py"
)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


class RuntimeTraceParserTest(unittest.TestCase):
    def test_readonly_and_internal_ipc(self):
        self.assertEqual(mod.violations([
            '101 execve("/usr/bin/python", [], []) = 0',
            '101 openat(AT_FDCWD, "fixture", O_RDONLY|O_CLOEXEC) = 3',
            '101 socketpair(AF_UNIX, SOCK_STREAM, 0, [3, 4]) = 0',
        ]), {})

    def test_denied_attempts_are_not_passes(self):
        result = mod.violations([
            '101 execve("/usr/bin/python", [], []) = 0',
            '101 openat(AT_FDCWD, "synthetic", O_WRONLY|O_CREAT, 0600) = -1 EACCES',
            '102 connect(3, {sa_family=AF_INET}, 16) = -1 ENETUNREACH',
            '102 mkdir("state", 0700) = -1 EACCES',
            '102 execve("/usr/bin/true", [], []) = 0',
            '102 io_uring_setup(2, {}) = -1 EPERM',
        ])
        self.assertEqual(result, {"filesystem_mutation": 2, "network_attempt": 1,
                                  "additional_process_execution": 1, "uninspected_async_io": 1})

    def test_node_control_ring_must_be_provably_blocked(self):
        start = 'execve("/usr/bin/node", [], []) = 0'
        denied = 'io_uring_setup(256, 0xabc) = -1 ENOSYS (Function not implemented) (INJECTED)'
        self.assertEqual(mod.inspect_trace([start, denied], restrict_node=True), ({}, 1))
        self.assertIn("uninspected_async_io", mod.violations([start, denied]))
        self.assertIn("missing_control_ring_denial",
                      mod.inspect_trace([start], restrict_node=True)[0])
        for other in (
            denied.replace(" (INJECTED)", ""),
            denied.replace("256", "64"),
            "io_uring_setup(256, {}) = 4",
            "io_uring_enter(4, 1, 0, 0, NULL, 0) = 1",
            "io_uring_register(4, 0, NULL, 0) = 0",
        ):
            findings, blocked = mod.inspect_trace([start, denied, other], restrict_node=True)
            self.assertEqual(blocked, 1)
            self.assertEqual(findings, {"uninspected_async_io": 1})

    def test_empty_trace_is_not_a_pass(self):
        self.assertEqual(mod.violations([]), {"missing_execution_trace": 1})


if __name__ == "__main__":
    unittest.main()
