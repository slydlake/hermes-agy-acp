"""A continued conversation resumes the agy session and sends only the new messages."""
import importlib.util
import os
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('profile_agy', Path(__file__).resolve().parents[1] / '__init__.py')
plugin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plugin)

SYSTEM = {'role': 'system', 'content': 'SYSTEM_RULES'}
USER = {'role': 'user', 'content': 'FIRST_REQUEST'}
CALL = {'id': 'c1', 'type': 'function', 'function': {'name': 'read_file', 'arguments': '{}'}}
ASSISTANT = {'role': 'assistant', 'content': 'Reading.', 'tool_calls': [CALL]}
RESULT = {'role': 'tool', 'tool_call_id': 'c1', 'content': 'RESULT_ONE'}
TOOLS = [{'type': 'function', 'function': {'name': 'read_file', 'description': 'SCHEMA_TEXT', 'parameters': {}}}]


class ResumeTest(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        env = patch.dict(os.environ, {'HERMES_HOME': home.name})
        env.start()
        self.addCleanup(env.stop)
        plugin._threads.clear()
        plugin._threads_loaded = False
        self.calls = []

    def send(self, messages, tools=TOOLS, model='gemini-4-neon', fail_resume=False):
        client = plugin.AgyClient()

        def run(prompt, **_):
            ctx = plugin._thread_ctx.get()
            self.calls.append({'prompt': prompt, 'resume': ctx['resume']})
            if ctx['resume'] and fail_resume:
                raise plugin._ResumeFailed('gone')
            ctx['sid'] = ctx['resume'] or f'S{len(self.calls)}'
            return 'ok', ''

        with patch.object(client, '_run_prompt', side_effect=run):
            client.chat.completions.create(messages=messages, tools=tools, model=model)
        return self.calls[-1]

    def first_turn(self):
        self.send([SYSTEM, USER])
        return [SYSTEM, USER, ASSISTANT, RESULT]

    def test_first_call_sends_everything_without_resume(self):
        call = self.send([SYSTEM, USER])
        self.assertIsNone(call['resume'])
        self.assertIn('FIRST_REQUEST', call['prompt'])
        self.assertIn('SCHEMA_TEXT', call['prompt'])

    def test_next_call_resumes_and_sends_only_new_messages(self):
        call = self.send(self.first_turn())
        self.assertEqual(call['resume'], 'S1')
        self.assertIn('RESULT_ONE', call['prompt'])
        for old in ('FIRST_REQUEST', 'SYSTEM_RULES', 'SCHEMA_TEXT', 'Reading.'):
            self.assertNotIn(old, call['prompt'])

    def test_resumed_delta_is_not_limited_by_the_history_size(self):
        self.send([SYSTEM, USER])
        big = {'role': 'tool', 'tool_call_id': 'c1', 'content': 'x' * 100000}
        history = [SYSTEM, USER, ASSISTANT, big, {'role': 'assistant', 'content': 'a'}, {'role': 'user', 'content': 'next'}]
        self.send(history[:4])
        self.assertEqual(self.send(history)['resume'], 'S1')

    def test_pruned_old_tool_results_still_resume(self):
        messages = self.first_turn()
        self.send(messages)
        pruned = [SYSTEM, USER, ASSISTANT, {**RESULT, 'content': '[pruned]'},
                  {'role': 'assistant', 'content': 'a'}, {'role': 'user', 'content': 'NEXT'}]
        call = self.send(pruned)
        self.assertEqual(call['resume'], 'S1')
        self.assertIn('NEXT', call['prompt'])
        self.assertNotIn('[pruned]', call['prompt'])

    def test_changed_start_of_history_starts_a_new_session(self):
        messages = self.first_turn()
        for changed in ([{**SYSTEM, 'content': 'OTHER'}, USER], [SYSTEM, {**USER, 'content': 'EDITED'}]):
            with self.subTest(changed=changed[0]['content'] + changed[1]['content']):
                call = self.send(changed + messages[2:])
                self.assertIsNone(call['resume'])
                self.assertIn('RESULT_ONE', call['prompt'])

    def test_compressed_history_starts_a_new_session(self):
        self.first_turn()
        summary = {'role': 'user', 'content': 'SUMMARY'}
        call = self.send([SYSTEM, summary, ASSISTANT, RESULT])
        self.assertIsNone(call['resume'])

    def test_other_tools_or_model_start_a_new_session(self):
        messages = self.first_turn()
        self.assertIsNone(self.send(messages, tools=[]).get('resume'))
        self.assertIsNone(self.send(messages, model='gemini-4-hydrogen').get('resume'))

    def test_unchanged_request_is_not_resumed_with_an_empty_delta(self):
        self.send([SYSTEM, USER])
        self.assertIsNone(self.send([SYSTEM, USER])['resume'])

    def test_failed_resume_falls_back_to_the_full_history(self):
        messages = self.first_turn()
        call = self.send(messages, fail_resume=True)
        self.assertEqual(len(self.calls), 3)
        self.assertIsNone(call['resume'])
        self.assertIn('FIRST_REQUEST', call['prompt'])
        self.assertEqual(next(iter(plugin._threads.values()))['sid'], 'S3')

    def test_env_switch_disables_resume(self):
        messages = self.first_turn()
        with patch.dict(os.environ, {'HERMES_AGY_ACP_RESUME': '0'}):
            self.assertIsNone(self.send(messages)['resume'])

    def test_sessions_survive_a_restart_of_hermes(self):
        messages = self.first_turn()
        plugin._threads.clear()
        plugin._threads_loaded = False  # a fresh process reads the table from disk
        self.assertEqual(self.send(messages)['resume'], 'S1')

    def test_corrupt_table_file_is_ignored(self):
        messages = self.first_turn()
        Path(os.environ['HERMES_HOME'], 'cache', 'agy-acp-threads.json').write_text('{broken')
        plugin._threads.clear()
        plugin._threads_loaded = False
        self.assertIsNone(self.send(messages)['resume'])

    def test_thread_table_stays_small(self):
        for i in range(40):
            self.send([SYSTEM, {'role': 'user', 'content': f'q{i}'}])
        self.assertLessEqual(len(plugin._threads), 16)


if __name__ == '__main__':
    unittest.main()
