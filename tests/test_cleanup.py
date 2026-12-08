"""The throw-away `session/new` of every call is closed and its empty file removed, so a long chat leaves no junk."""
from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent.acp_client import ACPClient

spec = importlib.util.spec_from_file_location('cleanup_agy', Path(__file__).resolve().parents[1] / '__init__.py')
plugin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plugin)

TOOLS = [{'type': 'function', 'function': {'name': 'read_file', 'description': 'D', 'parameters': {}}}]
CHAT = {'role': 'user', 'content': 'hello'}


class CleanupTest(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        self.conv = Path(self.home.name) / '.gemini' / 'antigravity-cli' / 'conversations'
        self.conv.mkdir(parents=True)
        env = patch.dict(os.environ, {'HERMES_HOME': self.home.name, 'HOME': self.home.name})
        env.start()
        self.addCleanup(env.stop)
        self.table_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.table_dir.cleanup)
        os.environ['HERMES_HOME'] = self.table_dir.name
        self.closed = []
        self.resumed = []
        self.created = []

    def agy(self, base, timeout_seconds, **kw):
        """Stands in for the ACP process: session/new writes the empty session file, as agy does."""
        @contextmanager
        def session():
            sid = f'N{len(self.created) + 1}'
            self.created.append(sid)
            (self.conv / f'{sid}.db').write_bytes(b'x')  # agy persists the session at session/new

            def request(method, params, **sinks):
                if method in ('session/resume', 'session/fork'):
                    self.resumed.append((method, params.get('sessionId')))
                    return {'sessionId': f'F{len(self.resumed)}'} if method == 'session/fork' else {}
                if method == 'session/close':
                    self.closed.append(params.get('sessionId'))
                    return {}
                if method == 'session/prompt':
                    sinks['text_parts'].append('ok')
                    return {'stopReason': 'end_turn'}
                return {}
            yield {'sessionId': sid, 'configOptions': []}, request
        return session()

    def send(self, messages, origin=''):
        client = plugin.AgyClient()
        from agent.turn_facade import bind_detached_fork_origin
        with patch.object(ACPClient, '_session', lambda base, t, **k: self.agy(base, t)), \
                bind_detached_fork_origin(origin):
            client.chat.completions.create(messages=messages, tools=TOOLS, model='gemini-4-neon')

    def history(self):
        self.send([{'role': 'system', 'content': 'S'}, CHAT])
        return [{'role': 'system', 'content': 'S'}, CHAT, {'role': 'assistant', 'content': 'a'}]

    def test_a_resumed_call_closes_and_removes_the_throw_away_session(self):
        self.history()
        self.send([{'role': 'system', 'content': 'S'}, CHAT, {'role': 'assistant', 'content': 'a'},
                   {'role': 'user', 'content': 'NEXT'}])
        self.assertEqual(self.closed, ['N2'])
        self.assertFalse((self.conv / 'N2.db').exists(), 'the empty file stayed on disk')

    def test_the_first_call_keeps_its_session(self):
        self.send([{'role': 'system', 'content': 'S'}, CHAT])
        self.assertEqual(self.closed, [])
        self.assertTrue((self.conv / 'N1.db').exists())

    def test_a_forked_call_closes_the_throw_away_session_too(self):
        history = self.history()
        self.send(history + [{'role': 'user', 'content': 'REVIEW'}], origin='background_review')
        self.assertEqual([m for m, _ in self.resumed], ['session/fork'])
        self.assertEqual(self.closed, ['N2'])
        self.assertFalse((self.conv / 'N2.db').exists())

    def test_a_failed_close_does_not_break_the_call(self):
        self.history()
        client = plugin.AgyClient()

        @contextmanager
        def session():
            def request(method, params, **sinks):
                if method == 'session/resume':
                    return {}
                if method == 'session/close':
                    raise RuntimeError('close refused')
                if method == 'session/prompt':
                    sinks['text_parts'].append('ok')
                    return {'stopReason': 'end_turn'}
                return {}
            yield {'sessionId': 'N9', 'configOptions': []}, request

        with patch.object(ACPClient, '_session', lambda base, t, **k: session()):
            result = client.chat.completions.create(
                messages=[{'role': 'system', 'content': 'S'}, CHAT, {'role': 'assistant', 'content': 'a'},
                          {'role': 'user', 'content': 'NEXT'}], tools=TOOLS, model='gemini-4-neon')
        self.assertEqual(result.choices[0].message.content, 'ok')

    def test_only_the_own_empty_file_is_removed(self):
        stranger = self.conv / 'someone-else.db'
        stranger.write_bytes(b'y')
        self.history()
        self.send([{'role': 'system', 'content': 'S'}, CHAT, {'role': 'assistant', 'content': 'a'},
                   {'role': 'user', 'content': 'NEXT'}])
        self.assertTrue(stranger.exists(), 'an unrelated session file was removed')


if __name__ == '__main__':
    unittest.main()
