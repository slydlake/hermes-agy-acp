"""A continued conversation resumes the agy session and sends only the new messages."""
import importlib.util
import json
import os
import stat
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
        self.calls = []
        self.result = None

    def send(self, messages, tools=TOOLS, model='gemini-4-neon', fail_resume=False, fail_prompt=False, **kw):
        client = plugin.AgyClient()

        def run(prompt, **_):
            ctx = plugin._thread_ctx.get()
            self.calls.append({'prompt': prompt, 'resume': ctx['resume']})
            if ctx['resume'] and fail_resume:
                raise plugin._ResumeFailed('gone')
            ctx['sid'] = ctx['resume'] or f'S{len(self.calls)}'
            if ctx['resume'] and fail_prompt:
                raise TimeoutError('prompt timed out')
            return 'ok', ''

        with patch.object(client, '_run_prompt', side_effect=run):
            self.result = client.chat.completions.create(messages=messages, tools=tools, model=model, **kw)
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

    def test_changed_first_user_message_starts_a_new_session(self):
        messages = self.first_turn()
        call = self.send([SYSTEM, {**USER, 'content': 'EDITED'}] + messages[2:])
        self.assertIsNone(call['resume'])
        self.assertIn('RESULT_ONE', call['prompt'])

    def test_rebuilt_system_prompt_still_resumes(self):
        messages = self.first_turn()
        rebuilt = [{**SYSTEM, 'content': 'SYSTEM_RULES, rebuilt after a reload'}] + messages[1:]
        call = self.send(rebuilt)
        self.assertEqual(call['resume'], 'S1')
        self.assertNotIn('rebuilt after a reload', call['prompt'])

    def test_compressed_history_starts_a_new_session(self):
        self.first_turn()
        summary = {'role': 'user', 'content': 'SUMMARY'}
        call = self.send([SYSTEM, summary, ASSISTANT, RESULT])
        self.assertIsNone(call['resume'])

    def test_other_tools_or_model_start_a_new_session(self):
        messages = self.first_turn()
        self.assertIsNone(self.send(messages, tools=[]).get('resume'))
        self.assertIsNone(self.send(messages, model='gemini-4-hydrogen').get('resume'))

    def test_retry_of_an_unchanged_request_resumes_with_a_continue_prompt(self):
        messages = self.first_turn()
        self.send(messages)  # agy answered with nothing usable (quota notice); Hermes retries the same history
        call = self.send(messages)
        self.assertEqual(call['resume'], 'S1')
        self.assertIn('Continue', call['prompt'])
        for old in ('FIRST_REQUEST', 'RESULT_ONE', 'SCHEMA_TEXT'):
            self.assertNotIn(old, call['prompt'])

    def test_retry_after_the_reply_was_dropped_still_resumes(self):
        messages = self.first_turn()
        self.send(messages)
        nudge = {'role': 'user', 'content': 'NUDGE_TEXT'}
        call = self.send(messages + [nudge])  # empty reply not kept, nudge sits where the reply was
        self.assertEqual(call['resume'], 'S1')
        self.assertIn('NUDGE_TEXT', call['prompt'])

    def test_env_switch_disables_resume(self):
        messages = self.first_turn()
        with patch.dict(os.environ, {'HERMES_AGY_ACP_RESUME': '0'}):
            self.assertIsNone(self.send(messages)['resume'])

    def table_path(self):
        return Path(os.environ['HERMES_HOME'], 'cache', 'agy-acp-threads.json')

    def test_failed_resume_falls_back_to_the_full_history(self):
        messages = self.first_turn()
        call = self.send(messages, fail_resume=True)
        self.assertEqual(len(self.calls), 3)
        self.assertIsNone(call['resume'])
        self.assertIn('FIRST_REQUEST', call['prompt'])
        self.assertEqual([e['sid'] for e in json.loads(self.table_path().read_text()).values()], ['S3'])

    def test_failed_resume_keeps_streaming(self):
        result = self.send(self.first_turn(), fail_resume=True, stream=True) and self.result
        self.assertFalse(hasattr(result, 'choices') and not hasattr(result, '__next__'))
        self.assertTrue(hasattr(result, '__iter__'))

    def test_table_holds_a_small_fixed_record_per_conversation(self):
        self.send([SYSTEM, USER])
        big = [SYSTEM, USER] + [{'role': 'user' if i % 2 else 'assistant', 'content': f'm{i}'} for i in range(2000)]
        self.send(big)
        table = json.loads(self.table_path().read_text())
        self.assertLess(self.table_path().stat().st_size, 1000)
        for entry in table.values():
            self.assertEqual(set(entry), {'sid', 'n', 'h', 'm', 't'})

    def test_table_file_is_private_and_written_atomically(self):
        self.first_turn()
        mode = stat.S_IMODE(self.table_path().stat().st_mode)
        self.assertEqual(mode, 0o600)
        self.assertEqual({p.name for p in self.table_path().parent.iterdir()}, {'agy-acp-threads.json', 'agy-acp-threads.lock'})

    def test_resume_uses_the_table_from_disk(self):
        messages = self.first_turn()
        self.assertEqual(self.send(messages)['resume'], 'S1')

    def test_corrupt_or_malformed_table_is_ignored(self):
        messages = self.first_turn()
        for text in ('{broken', '[]', '{"k": 5}', '{"k": {"sid": 1}}'):
            with self.subTest(text=text):
                self.table_path().write_text(text)
                self.assertIsNone(self.send(messages)['resume'])
                self.first_turn()

    def test_failed_call_keeps_the_session_for_the_retry(self):
        messages = self.first_turn()
        with self.assertRaises(TimeoutError):
            self.send(messages, fail_prompt=True)
        self.assertEqual(self.send(messages)['resume'], 'S1')

    def test_forced_tool_choice_is_not_resumed(self):
        messages = self.first_turn()
        self.assertIsNone(self.send(messages, tool_choice={'type': 'function', 'function': {'name': 'read_file'}})['resume'])

    def test_records_of_the_first_release_are_ignored(self):
        messages = self.first_turn()
        self.table_path().write_text(json.dumps({'k': {'sid': 'OLD', 'digests': ['a', 'b']}}))
        self.assertIsNone(self.send(messages)['resume'])

    def test_conversation_is_found_without_a_stored_key(self):
        messages = self.first_turn()
        self.send(messages + [{'role': 'assistant', 'content': 'a'}, {'role': 'user', 'content': 'next'}])
        longer = messages + [{'role': 'assistant', 'content': 'a'}, {'role': 'user', 'content': 'next'},
                             {'role': 'assistant', 'content': 'b'}, {'role': 'user', 'content': 'more'}]
        call = self.send(longer)
        self.assertEqual(call['resume'], 'S1')
        self.assertIn('more', call['prompt'])
        self.assertNotIn('next', call['prompt'])

    def test_replay_that_only_fits_by_cutting_old_calls_and_summaries_is_cut_not_refused(self):
        big_call = {'id': 'c9', 'type': 'function', 'function': {'name': 'write_file', 'arguments': 'ARGS_HEAD ' + 'a' * 90000 + ' ARGS_TAIL'}}
        history = [SYSTEM, USER,
                   {'role': 'assistant', 'content': 'SUMMARY_HEAD ' + 'b' * 90000 + ' SUMMARY_TAIL'},
                   {'role': 'assistant', 'content': '', 'tool_calls': [big_call]},
                   {'role': 'tool', 'tool_call_id': 'c9', 'content': 'WROTE'},
                   {'role': 'user', 'content': 'NEWEST_REQUEST'}]
        prompt = self.send(history)['prompt']
        self.assertLessEqual(len(prompt.encode()), 128 * 1024)
        for kept in ('SYSTEM_RULES', 'NEWEST_REQUEST', 'WROTE', 'SUMMARY_HEAD', 'SUMMARY_TAIL', 'ARGS_HEAD', 'ARGS_TAIL'):
            self.assertIn(kept, prompt)

    def test_replay_that_cannot_fit_even_when_cut_is_still_refused(self):
        history = [{'role': 'system', 'content': 'x' * 200000}, USER]
        with self.assertRaises(ValueError):
            self.send(history)

    def test_table_stays_small(self):
        for i in range(40):
            self.send([SYSTEM, {'role': 'user', 'content': f'q{i}'}])
        self.assertLessEqual(len(json.loads(self.table_path().read_text())), 64)


if __name__ == '__main__':
    unittest.main()
