"""GET /usage turns `agy usage --json` into a small, stable payload for the status-bar chip."""
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('agy_usage_api', HERE.parent / 'dashboard' / 'plugin_api.py')
api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)
SAMPLE = (HERE / 'fixtures' / 'agy_usage.json').read_text()


def group(payload, gid):
    return next(g for g in payload['groups'] if g['id'] == gid)


def window(payload, gid, wid):
    return next(w for w in group(payload, gid)['windows'] if w['id'] == wid)


class ParseTest(unittest.TestCase):
    def test_groups_and_windows_carry_used_percent_and_reset(self):
        payload = api.parse(SAMPLE)
        self.assertEqual([g['id'] for g in payload['groups']], ['gemini', 'claude_gpt'])
        self.assertEqual(group(payload, 'gemini')['name'], 'Gemini')
        self.assertEqual(group(payload, 'claude_gpt')['name'], 'Claude / GPT')
        weekly = window(payload, 'gemini', 'weekly')
        self.assertAlmostEqual(weekly['used'], 73.3, places=1)
        self.assertEqual(weekly['resets_at'], '2026-12-14T10:13:05Z')
        self.assertFalse(weekly['unused'])
        self.assertAlmostEqual(window(payload, 'gemini', '5h')['used'], 11.3, places=1)

    def test_window_order_is_5h_then_weekly(self):
        self.assertEqual([w['id'] for w in group(api.parse(SAMPLE), 'gemini')['windows']], ['5h', 'weekly'])

    def test_a_never_used_window_has_no_reset(self):
        win = window(api.parse(SAMPLE), 'claude_gpt', 'weekly')
        self.assertTrue(win['unused'])
        self.assertIsNone(win['resets_at'])
        self.assertEqual(win['used'], 0)

    def test_a_missing_window_is_left_out(self):
        data = json.loads(SAMPLE)
        data['command']['data']['groups'][0]['buckets'] = data['command']['data']['groups'][0]['buckets'][:1]
        self.assertEqual([w['id'] for w in group(api.parse(json.dumps(data)), 'gemini')['windows']], ['weekly'])

    def test_a_group_without_windows_is_left_out(self):
        data = json.loads(SAMPLE)
        data['command']['data']['groups'][1]['buckets'] = []
        self.assertEqual([g['id'] for g in api.parse(json.dumps(data))['groups']], ['gemini'])

    def test_used_is_clamped_to_0_100(self):
        data = json.loads(SAMPLE)
        data['command']['data']['groups'][0]['buckets'][0]['remaining_fraction'] = -0.2
        data['command']['data']['groups'][0]['buckets'][1]['remaining_fraction'] = 1.7
        payload = api.parse(json.dumps(data))
        self.assertEqual(window(payload, 'gemini', 'weekly')['used'], 100)
        self.assertEqual(window(payload, 'gemini', '5h')['used'], 0)

    def test_unknown_group_keeps_its_own_name(self):
        data = json.loads(SAMPLE)
        data['command']['data']['groups'][1]['name'] = 'Mystery Models'
        self.assertEqual(group(api.parse(json.dumps(data)), 'mystery_models')['name'], 'Mystery Models')

    def test_bad_input_is_refused(self):
        for raw in ('', 'not json', '[]', '{}', '{"status": "ERROR"}', '{"status": "SUCCESS", "command": {"data": {"groups": []}}}',
                    json.dumps({'status': 'SUCCESS', 'command': {'data': {'groups': [{'name': 1, 'buckets': 'x'}]}}})):
            with self.subTest(raw=raw[:30]):
                with self.assertRaises(ValueError):
                    api.parse(raw)

    def test_a_bad_bucket_is_skipped_not_fatal(self):
        data = json.loads(SAMPLE)
        data['command']['data']['groups'][0]['buckets'].append({'window': '5h', 'remaining_fraction': 'lots'})
        data['command']['data']['groups'][0]['buckets'].append('junk')
        self.assertEqual(len(group(api.parse(json.dumps(data)), 'gemini')['windows']), 2)


class FetchTest(unittest.TestCase):
    def setUp(self):
        api._cache.clear()
        self.runs = []
        self.now = [1000.0]
        patcher = patch.object(api.time, 'time', lambda: self.now[0])
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_agy(self, out=SAMPLE, code=0):
        def fake(cmd, **kw):
            self.runs.append((cmd, kw))
            return type('R', (), {'returncode': code, 'stdout': out, 'stderr': ''})()
        return patch.object(api.subprocess, 'run', fake)

    def test_calls_the_cli_without_a_shell_and_with_a_timeout(self):
        with self.run_agy():
            api.fetch()
        cmd, kw = self.runs[0]
        self.assertEqual(cmd[-2:], ['usage', '--json'])
        self.assertNotIn('shell', kw)
        self.assertLessEqual(kw['timeout'], 30)

    def test_command_comes_from_the_provider_env_var(self):
        with self.run_agy(), patch.dict(os.environ, {'HERMES_AGY_ACP_COMMAND': '/x/agy'}):
            api.fetch()
        self.assertEqual(self.runs[0][0][0], '/x/agy')

    def test_result_is_cached_for_a_minute(self):
        with self.run_agy():
            first = api.fetch()
            self.now[0] += 59
            self.assertEqual(api.fetch(), first)
            self.assertEqual(len(self.runs), 1)
            self.now[0] += 2
            api.fetch()
            self.assertEqual(len(self.runs), 2)

    def test_fresh_result_has_no_error_and_a_timestamp(self):
        with self.run_agy():
            payload = api.fetch()
        self.assertIsNone(payload['error'])
        self.assertFalse(payload['stale'])
        self.assertEqual(payload['fetched_at'], 1000)

    def test_failure_without_earlier_data_reports_an_error(self):
        with self.run_agy(out='', code=1):
            payload = api.fetch()
        self.assertEqual(payload['groups'], [])
        self.assertTrue(payload['error'])

    def test_failure_keeps_the_last_data_and_marks_it_stale(self):
        with self.run_agy():
            api.fetch()
        self.now[0] += 120
        with self.run_agy(out='garbage'):
            payload = api.fetch()
        self.assertTrue(payload['stale'])
        self.assertTrue(payload['error'])
        self.assertEqual(len(payload['groups']), 2)
        self.assertEqual(payload['fetched_at'], 1000)

    def test_a_missing_binary_is_an_error_not_a_crash(self):
        with patch.object(api.subprocess, 'run', side_effect=FileNotFoundError('agy')):
            self.assertTrue(api.fetch()['error'])

    def test_a_timeout_is_an_error_not_a_crash(self):
        with patch.object(api.subprocess, 'run', side_effect=api.subprocess.TimeoutExpired('agy', 20)):
            self.assertTrue(api.fetch()['error'])

    def test_a_failed_call_is_retried_after_a_short_pause_not_every_request(self):
        with self.run_agy(out='', code=1):
            api.fetch()
            api.fetch()
        self.assertEqual(len(self.runs), 1)
        self.now[0] += 11
        with self.run_agy(out='', code=1):
            api.fetch()
        self.assertEqual(len(self.runs), 2)


class RouteTest(unittest.TestCase):
    def test_get_usage_returns_the_payload(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        app = FastAPI()
        app.include_router(api.router)
        api._cache.clear()
        with patch.object(api.subprocess, 'run', lambda *a, **k: type('R', (), {'returncode': 0, 'stdout': SAMPLE, 'stderr': ''})()):
            body = TestClient(app).get('/usage').json()
        self.assertEqual([g['id'] for g in body['groups']], ['gemini', 'claude_gpt'])


if __name__ == '__main__':
    unittest.main()
