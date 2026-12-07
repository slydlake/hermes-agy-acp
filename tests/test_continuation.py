"""Offline contract tests at the last boundary before the ACP subprocess."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from agent.acp_client import _format_messages_as_prompt

import os as _os, tempfile as _tempfile
_os.environ['HERMES_HOME'] = _tempfile.mkdtemp()  # keep tests away from the real session table
spec = importlib.util.spec_from_file_location('profile_agy', Path(__file__).resolve().parents[1] / '__init__.py')
plugin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plugin)
LIMIT = 128 * 1024


class ContinuationTest(unittest.TestCase):
    def test_bulk_reads_keep_early_evidence_and_loop_warning(self):
        bodies = [f'READ_{i}_START ' + '古' * 14000 + f' READ_{i}_END' for i in range(12)]
        warning = 'idempotent_no_progress_warning: use the existing result instead of reading again'
        messages = [{'role': 'user', 'content': 'Read the files once and make the edit.'},
                    {'role': 'tool', 'content': warning},
                    *({'role': 'tool', 'content': b} for b in bodies)]
        text = self.send(messages)
        self.assertLessEqual(len(text.encode()), LIMIT)
        self.assertIn(warning, text)
        for i in range(len(bodies)):
            self.assertTrue(f'READ_{i}_START' in text and f'READ_{i}_END' in text,
                            f'No usable excerpt for read {i}')

    def send(self, messages, **kwargs):
        client = plugin.AgyClient()
        with patch.object(client, '_run_prompt', return_value=('hello', '')) as send:
            client.chat.completions.create(messages=messages, **kwargs)
        return send.call_args.args[0]

    def test_old_results_do_not_hide_the_request_or_new_tool_reply(self):
        messages = [{'role': 'system', 'content': 'Never publish'}, {'role': 'tool', 'content': '古' * 90000},
                    {'role': 'user', 'content': 'CHECK_NEWEST'}, {'role': 'tool', 'content': 'RESULT_NEWEST'}]
        original = copy.deepcopy(messages)
        text = self.send(messages)
        self.assertLessEqual(len(text.encode()), LIMIT)
        for value in ('Never publish', 'CHECK_NEWEST', 'RESULT_NEWEST', 'omitted'):
            self.assertIn(value, text)
        self.assertEqual(messages, original)

    def test_small_requests_keep_the_native_prompt(self):
        messages = [{'role': 'user', 'content': 'hello'}]
        self.assertEqual(self.send(messages), _format_messages_as_prompt(messages))

    def test_tool_only_assistant_and_parallel_result_links_survive_replay(self):
        calls = [
            {'id': 'call_left', 'type': 'function', 'function': {
                'name': 'read_file', 'arguments': '{"path":"left.md"}'}},
            {'id': 'call_right', 'type': 'function', 'function': {
                'name': 'read_file', 'arguments': '{"path":"right.md"}'}},
        ]
        messages = [
            {'role': 'user', 'content': 'Read both, then compare. Do not repeat the reads.'},
            {'role': 'assistant', 'content': None, 'tool_calls': calls},
            {'role': 'tool', 'tool_call_id': 'call_right', 'name': 'read_file', 'content': 'RIGHT_RESULT'},
            {'role': 'tool', 'tool_call_id': 'call_left', 'tool_name': 'read_file', 'content': 'LEFT_RESULT'},
        ]
        original = copy.deepcopy(messages)
        text = self.send(messages)
        self.assertIn('Assistant:', text)
        for call in calls:
            self.assertIn(json.dumps(call, ensure_ascii=False), text)
        for call_id, result in [('call_right', 'RIGHT_RESULT'), ('call_left', 'LEFT_RESULT')]:
            section = text[:text.index(result)].rsplit('Tool:', 1)[1]
            self.assertIn(call_id, section)
            self.assertIn('read_file', section)
        self.assertEqual(messages, original)

    def test_oversize_instructions_refused_before_agent_spawn(self):
        client = plugin.AgyClient()
        with patch.object(client, '_run_prompt') as send:
            with self.assertRaisesRegex(ValueError, 'compress'):
                client.chat.completions.create(messages=[{'role': 'user', 'content': '長' * LIMIT}])
            send.assert_not_called()

    def test_tool_metadata_is_included_in_size_budget(self):
        calls = [{'id': 'budget_call', 'type': 'function', 'function': {
            'name': 'read_file', 'arguments': json.dumps({'path': 'é' * 5000})}}]
        messages = [
            {'role': 'system', 'content': 'Never publish'},
            {'role': 'tool', 'content': '古' * 90000},
            {'role': 'user', 'content': 'LATEST_REQUEST'},
            {'role': 'assistant', 'content': 'Reading now.', 'tool_calls': calls},
            {'role': 'tool', 'tool_call_id': 'budget_call', 'content': 'LATEST_RESULT'},
        ]
        original = copy.deepcopy(messages)
        text = self.send(messages)
        self.assertLessEqual(len(text.encode()), LIMIT)
        for value in ('Never publish', 'LATEST_REQUEST', 'LATEST_RESULT', 'Reading now.',
                      json.dumps(calls[0], ensure_ascii=False), 'omitted'):
            self.assertIn(value, text)
        self.assertEqual(messages, original)

    def test_oversize_tool_arguments_refused_without_dropping_the_call(self):
        messages = [{'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': 'huge', 'type': 'function', 'function': {
                'name': 'write_file', 'arguments': json.dumps({'content': 'x' * LIMIT})}},
        ]}]
        client = plugin.AgyClient()
        with patch.object(client, '_run_prompt') as send:
            with self.assertRaisesRegex(ValueError, 'nothing was sent'):
                client.chat.completions.create(messages=messages)
            send.assert_not_called()

    def test_streamed_response_still_exposes_executable_calls(self):
        response_call = {'id': 'new_call', 'type': 'function', 'function': {
            'name': 'read_file', 'arguments': '{"path":"new.md"}'}}
        client = plugin.AgyClient()
        with patch.object(client, '_run_prompt', return_value=(
            '<tool_call>' + json.dumps(response_call) + '</tool_call>', '',
        )):
            chunks = client.chat.completions.create(
                messages=[{'role': 'user', 'content': 'Read new.md'}], stream=True)
        self.assertEqual(chunks[0].choices[0].finish_reason, 'tool_calls')
        self.assertEqual(chunks[0].choices[0].delta.tool_calls[0].id, 'new_call')

    def test_schema_and_current_user_both_count(self):
        tools = [{'type': 'function', 'function': {'name': 'example', 'description': 'x' * 40000,
                                                   'parameters': {'type': 'object', 'properties': {}}}}]
        messages = [{'role': 'tool', 'content': 'a' * 180000}, {'role': 'user', 'content': 'ü' * 7000}]
        text = self.send(messages, tools=tools)
        self.assertLessEqual(len(text.encode()), LIMIT)
        self.assertIn(messages[1]['content'], text)
        self.assertIn('example', text)
