"""A detached turn (background review, side question, plugin fork) must not advance the chat's own agy session."""
from contextlib import contextmanager
import importlib.util
import os
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from agent.acp_client import ACPClient
from agent.turn_facade import bind_detached_fork_origin

spec = importlib.util.spec_from_file_location('fork_agy', Path(__file__).resolve().parents[1] / '__init__.py')
plugin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plugin)

SYSTEM = {'role': 'system', 'content': 'SYSTEM_RULES'}
USER = {'role': 'user', 'content': 'FIRST_REQUEST'}
TOOLS = [{'type': 'function', 'function': {'name': 'read_file', 'description': 'D', 'parameters': {}}}]


def reply(text='a'):
    return {'role': 'assistant', 'content': text}


class ForkTest(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        env = patch.dict(os.environ, {'HERMES_HOME': home.name})
        env.start()
        self.addCleanup(env.stop)
        self.requests = []   # (method, sessionId) in the order agy saw them
        self.prompts = []    # (sessionId the prompt went to, text)
        self.fork_fails = False
        self.created = 0

    def agy(self, base, timeout_seconds, **kwargs):
        """Stands in for the ACP process: `session/new` opens a throw-away session, as the base class does."""
        @contextmanager
        def session():
            self.created += 1
            current = {'sessionId': f'N{self.created}', 'configOptions': []}

            def request(method, params, **sinks):
                self.requests.append((method, params.get('sessionId')))
                if method == 'session/fork':
                    if self.fork_fails:
                        raise RuntimeError('Session not found')
                    return {'sessionId': f"F{sum(1 for m, _ in self.requests if m == 'session/fork')}"}
                if method == 'session/resume':
                    return {}
                if method == 'session/prompt':
                    self.prompts.append((params.get('sessionId'), params.get('prompt')))
                    sinks['text_parts'].append('ok')
                    return {'stopReason': 'end_turn'}
                return {}
            yield current, request
        return session()

    def send(self, messages, origin=''):
        client = plugin.AgyClient()
        with patch.object(ACPClient, '_session', lambda base, timeout_seconds, **kw: self.agy(base, timeout_seconds)), \
                bind_detached_fork_origin(origin):
            client.chat.completions.create(messages=messages, tools=TOOLS, model='gemini-4-neon')
        return self.prompts[-1][0]

    def main_chat(self):
        """First call, then the call after its reply: agy now holds a session for the chat."""
        first = self.send([SYSTEM, USER])
        return first, [SYSTEM, USER, reply()]

    def test_a_review_forks_the_chat_session_and_leaves_it_untouched(self):
        chat, history = self.main_chat()
        used = self.send(history + [{'role': 'user', 'content': 'REVIEW_PROMPT'}], origin='background_review')
        self.assertNotEqual(used, chat)
        self.assertIn(('session/fork', chat), self.requests)
        self.assertNotIn(('session/resume', chat), self.requests)
        self.assertNotIn(chat, [sid for sid, _ in self.prompts[1:]])

    def test_the_chat_resumes_its_own_session_after_a_review(self):
        chat, history = self.main_chat()
        self.send(history + [{'role': 'user', 'content': 'REVIEW_PROMPT'}], origin='background_review')
        used = self.send(history + [{'role': 'user', 'content': 'NEXT'}])
        self.assertEqual(used, chat)
        self.assertIn(('session/resume', chat), self.requests)
        self.assertNotIn('REVIEW_PROMPT', self.prompts[-1][1][0]['text'])

    def test_a_review_that_runs_several_calls_continues_its_own_fork(self):
        chat, history = self.main_chat()
        review = history + [{'role': 'user', 'content': 'REVIEW_PROMPT'}]
        fork = self.send(review, origin='background_review')
        step = review + [reply('tool'), {'role': 'user', 'content': 'STEP_TWO'}]
        self.assertEqual(self.send(step, origin='background_review'), fork)
        self.assertEqual(sum(1 for m, _ in self.requests if m == 'session/fork'), 1)

    def test_a_review_without_a_chat_session_opens_its_own(self):
        self.send([SYSTEM, USER], origin='background_review')
        self.assertNotIn('session/fork', [m for m, _ in self.requests])

    def test_a_failed_fork_replays_and_keeps_the_chat_session(self):
        chat, history = self.main_chat()
        self.fork_fails = True
        self.send(history + [{'role': 'user', 'content': 'REVIEW_PROMPT'}], origin='background_review')
        self.fork_fails = False
        self.assertEqual(self.send(history + [{'role': 'user', 'content': 'NEXT'}]), chat)

    def test_a_forked_review_sends_only_its_new_messages(self):
        # The fork carries the whole chat inside agy, so only the new messages are sent.
        chat, history = self.main_chat()
        self.send(history + [{'role': 'user', 'content': 'REVIEW_PROMPT'}], origin='background_review')
        text = self.prompts[-1][1][0]['text']
        self.assertIn('REVIEW_PROMPT', text)
        self.assertNotIn('FIRST_REQUEST', text)

    def test_the_other_detached_origins_fork_too(self):
        for origin in ('side_question', 'plugin_fork:some-plugin'):
            with self.subTest(origin=origin):
                self.requests.clear()
                chat, history = self.main_chat()
                self.requests.clear()
                self.send(history + [{'role': 'user', 'content': 'Q ' + origin}], origin=origin)
                self.assertIn(('session/fork', chat), self.requests)


class ForkRecordSpaceTest(unittest.TestCase):
    """One review per turn must not crowd the real chats out of the 64-slot table."""

    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        env = patch.dict(os.environ, {'HERMES_HOME': home.name})
        env.start()
        self.addCleanup(env.stop)

    def test_other_chats_keep_their_record_after_many_reviews(self):
        plugin._store_thread('CHAT-A', {'sid': 'CHAT-A', 'n': 10, 'h': 'h', 'm': 'm', 't': 't'})
        plugin._store_thread('CHAT-B', {'sid': 'CHAT-B', 'n': 20, 'h': 'h', 'm': 'm', 't': 't'})
        for i in range(80):
            plugin._store_thread(f'fork{i:02d}', {'sid': f'fork{i:02d}', 'n': 30 + i, 'h': 'h', 'm': 'm',
                                                  't': 't', 'f': True})
        table = plugin._read_threads(plugin._threads_file())
        self.assertIn('CHAT-A', table)
        self.assertIn('CHAT-B', table)

    def test_a_fork_record_is_kept_while_its_review_runs(self):
        for i in range(80):
            plugin._store_thread(f'fork{i:02d}', {'sid': f'fork{i:02d}', 'n': 30 + i, 'h': 'h', 'm': 'm',
                                                  't': 't', 'f': True})
        self.assertIn('fork79', plugin._read_threads(plugin._threads_file()))

    def test_the_table_still_stops_at_its_limit(self):
        for i in range(plugin._MAX_THREADS + 50):
            plugin._store_thread(f'chat{i:04d}', {'sid': f'chat{i:04d}', 'n': 1, 'h': 'h', 'm': 'm', 't': 't'})
        self.assertEqual(len(plugin._read_threads(plugin._threads_file())), plugin._MAX_THREADS)


if __name__ == '__main__':
    unittest.main()
