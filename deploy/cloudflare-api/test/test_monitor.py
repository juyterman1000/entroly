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

    def test_two_failures_alert_even_with_sparse_sampling(self):
        self.assertTrue(monitor.evaluate([[9700, False, 10000], [10000, False, 10000]], 10000)[0])
        self.assertTrue(monitor.evaluate([[1000, False, 10000], [10000, False, 10000]], 10000)[0])

    def test_latency_requires_sustained_sample_coverage(self):
        self.assertTrue(monitor.evaluate([[30000 - i * 300, True, 1200] for i in range(72)][::-1], 30000)[0])


    def exercise(self, samples, good, opened=True, post_deploy=False, confirm=True):
        import contextlib
        import io
        import os
        import json
        from unittest.mock import patch
        state = {'schema': 1, 'samples': samples, 'alert': opened}
        issue = {'title': monitor.TITLE, 'body': monitor.MARKER, 'number': 1}
        output = io.StringIO()
        responses = [([100000, good, 50], 'ok' if good else 'http_401')]
        if post_deploy and good:
            responses.append(([100060, confirm, 50], 'ok' if confirm else 'http_403'))
        with (patch.dict(os.environ, {'GITHUB_REPOSITORY': 'test/repo', 'GITHUB_RUN_ID': '42',
                                      'ENTROLY_API_URL': 'https://example.invalid', 'ENTROLY_API_KEY': 'private',
                                      'GITHUB_EVENT_NAME': 'workflow_run' if post_deploy else 'schedule',
                                      'ENTROLY_NOTIFICATION_TEST': 'false'}),
              patch.object(monitor.time, 'sleep') as delay,
              patch.object(monitor, 'previous_state', return_value=state),
              patch.object(monitor, 'probe', side_effect=responses) as probe,
              patch.object(monitor, 'gh', return_value=[issue] if opened else []) as api,
              patch.object(Path, 'write_text') as write, contextlib.redirect_stdout(output)):
            if responses[-1][0][1]:
                monitor.main()
            else:
                with self.assertRaises(SystemExit) as cm:
                    monitor.main()
                self.assertEqual(cm.exception.code, 1)
            recorded = json.loads(write.call_args.args[0])['samples']
            self.assertEqual(recorded[-len(responses):], [r[0] for r in responses])
            self.assertEqual(probe.call_count, len(responses))
            if post_deploy and good:
                delay.assert_called_once_with(60)
            else:
                delay.assert_not_called()
            self.assertNotIn('private', output.getvalue())
            self.assertNotIn('private', str(api.call_args_list))
            return [c.kwargs['payload'] for c in api.call_args_list if 'payload' in c.kwargs]

    def test_deployment_requires_independent_successes_and_never_masks_failure(self):
        history = [[90000, False, 100]]
        self.assertEqual(self.exercise(history, True, post_deploy=True)[-1], {'state': 'closed'})
        self.assertEqual(self.exercise(history, True, post_deploy=True, confirm=False), [])
        self.assertEqual(self.exercise(history, False, post_deploy=True), [])

    def test_single_failure_fails_job_without_paging(self):
        self.assertEqual(self.exercise([], False, False), [])

    def test_sparse_failures_page_once(self):
        samples = [[100000 - i * 10800, False, 50] for i in range(6, 0, -1)]
        actions = self.exercise(samples, False, False)
        self.assertEqual(len(actions), 1)
        self.assertIn('http_401', actions[0]['body'])
        self.assertIn('"stale_interval": true', actions[0]['body'])
        self.assertEqual(self.exercise(samples, False), [])

    def test_close_only_after_two_fresh_successes(self):
        for samples in ([], [[99000, True, 50]], [[99700, False, 50]]):
            self.assertEqual(self.exercise(samples, True), [])
        self.assertEqual(self.exercise([[99700, True, 50]], True)[-1], {'state': 'closed'})

    def test_bad_responses_emit_only_fixed_categories(self):
        from unittest.mock import patch
        import urllib.error
        with patch('urllib.request.build_opener') as opener:
            call = opener.return_value.open
            response = call.return_value.__enter__.return_value
            response.status = 200
            for body, category in [(b'private', 'invalid_json'), (b'x'*65537, 'response_too_large'),
                                   (b'{}', 'version_mismatch')]:
                response.read.return_value = body
                sample, result = monitor.probe('https://example.invalid', 'private')
                self.assertFalse(sample[1])
                self.assertEqual(result, category)
            request = call.call_args.args[0]
            self.assertTrue(request.get_header('User-agent').startswith('Entroly-SLO/'))
            self.assertEqual(request.get_header('Accept'), 'application/json')
            call.side_effect = urllib.error.HTTPError('https://example.invalid', 403, 'private', {}, None)
            self.assertEqual(monitor.probe('https://example.invalid', 'private')[1], 'http_403')
            call.side_effect = urllib.error.HTTPError('https://example.invalid', 401, 'private', {}, None)
            self.assertEqual(monitor.probe('https://example.invalid', 'private')[1], 'http_401')


if __name__ == '__main__':
    unittest.main()
