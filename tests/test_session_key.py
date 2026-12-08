"""Hermes' session id is the key: one record per chat, no hash walk, no eviction by turns."""
import importlib.util
import os
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('key_agy', Path(__file__).resolve().parents[1] / '__init__.py')
plugin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plugin)

SYSTEM = {'role': 'system', 'content': 'SYSTEM_RULES'}
USER = {'role': 'user', 'content': 'FIRST_REQUEST'}
TOOLS = [{'type': 'function', 'function': {'name': 'read_file', 'description': 'D', 'parameters': {}}}]
SID = 'local-5416922705994c22033dfac2662f8c4da6c05c74500fe84b3d2a88ee8c047893'


def reply(text='a'):
    return {'role': 'assistant', 'content': text}


class SessionKeyTest(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        env = patch.dict(os.environ, {'HERMES_HOME': home.name})
        env.start()
        self.addCleanup(env.stop)
        self.calls = []

    def send(self, messages, key=SID, tools=TOOLS, model='gemini-4-neon', fail_resume=False):
        client = plugin.AgyClient()
        extra = {'agy_session_key': key} if key else None

        def run(prompt, **_):
            ctx = plugin._thread_ctx.get()
            self.calls.append({'resume': ctx['resume'], 'fork': ctx['fork'], 'prompt': prompt})
            if ctx['resume'] and fail_resume:
                raise plugin._ResumeFailed('gone')
            ctx['sid'] = f'F{len(self.calls)}' if ctx['fork'] else (ctx['resume'] or f'S{len(self.calls)}')
            return 'ok', ''

        kwargs = {'messages': messages, 'tools': tools, 'model': model}
        if extra:
            kwargs['extra_body'] = extra
        with patch.object(client, '_run_prompt', side_effect=run):
            client.chat.completions.create(**kwargs)
        return self.calls[-1]

    def history(self):
        self.send([SYSTEM, USER])
        return [SYSTEM, USER, reply()]

    def test_the_session_id_is_offered_to_hermes(self):
        self.assertEqual(plugin.AgyProfile(name='agy-acp').build_extra_body(session_id=SID),
                         {'agy_session_key': SID})

    def test_without_a_session_id_nothing_is_added(self):
        self.assertEqual(plugin.AgyProfile(name='agy-acp').build_extra_body(session_id=None), {})

    def test_the_key_is_not_forwarded_to_agy(self):
        kwargs = {'extra_body': {'agy_session_key': SID, 'keep': 1}}
        self.assertEqual(plugin._take_session_key(kwargs), SID)
        self.assertEqual(kwargs, {'extra_body': {'keep': 1}})
        alone = {'extra_body': {'agy_session_key': SID}}
        plugin._take_session_key(alone)
        self.assertNotIn('extra_body', alone)

    def test_the_second_call_of_one_session_resumes_it(self):
        first = self.send([SYSTEM, USER])
        second = self.send(self.history() + [{'role': 'user', 'content': 'NEXT'}])
        self.assertIsNone(first['resume'])
        self.assertEqual(second['resume'], 'S1')
        self.assertNotIn('FIRST_REQUEST', second['prompt'])

    def test_a_rebuilt_history_starts_a_new_session(self):
        self.send([SYSTEM, USER])
        edited = [SYSTEM, {'role': 'user', 'content': 'EDITED'}, reply()]
        self.assertIsNone(self.send(edited)['resume'])

    def test_a_compressed_history_starts_a_new_session(self):
        self.send([SYSTEM, USER])
        summary = {'role': 'user', 'content': 'SUMMARY OF THE CHAT'}
        self.assertIsNone(self.send([SYSTEM, summary, reply(), {'role': 'user', 'content': 'NEXT'}])['resume'])

    def test_another_session_gets_its_own_record(self):
        self.send([SYSTEM, USER])
        other = 'local-090d2083a700bb1150ff5fe6c70f5bfa58512c1c46414d3f4a1c4e82c528a8f6'
        self.assertIsNone(self.send([SYSTEM, USER, reply()], key=other)['resume'])

    def test_turns_of_one_session_keep_one_record_however_the_tools_change(self):
        self.send([SYSTEM, USER])
        for i in range(20):
            self.send([SYSTEM, USER, reply()] + [{'role': 'user', 'content': f'Q{i}'}],
                      tools=TOOLS + [{'type': 'function', 'function': {'name': f't{i}', 'description': 'D',
                                                                       'parameters': {}}}])
        table = plugin._read_threads(plugin._threads_file())
        mine = [k for k in table if SID in k]
        self.assertEqual(len(mine), 1, f'records for this chat: {mine}')

    def test_a_detached_turn_writes_its_own_record_and_the_chat_keeps_its(self):
        chat = self.send([SYSTEM, USER])
        history = [SYSTEM, USER, reply()]
        with patch.object(plugin, '_fork_origin', lambda: 'background_review'):
            review = self.send(history + [{'role': 'user', 'content': 'REVIEW'}])
        self.assertTrue(review['fork'])
        table = plugin._read_threads(plugin._threads_file())
        self.assertIn('s:' + SID, table)
        self.assertIn('s:' + SID + '/background_review', table)
        self.assertNotEqual(table['s:' + SID]['sid'], table['s:' + SID + '/background_review']['sid'])

    def test_a_failed_resume_replays_and_files_the_new_session(self):
        self.send([SYSTEM, USER])
        history = [SYSTEM, USER, reply()]
        self.send(history + [{'role': 'user', 'content': 'NEXT'}], fail_resume=True)
        entry = plugin._read_threads(plugin._threads_file()).get('s:' + SID)
        self.assertEqual(entry['n'], 4)
        self.assertNotEqual(entry['sid'], 'S1')

    def test_a_record_from_the_hash_chain_moves_over_to_the_id(self):
        self.send([SYSTEM, USER], key=None)  # filed the old way
        call = self.send([SYSTEM, USER, reply(), {'role': 'user', 'content': 'NEXT'}], key=None)
        self.assertEqual(call['resume'], 'S1')
        # the same chat arrives with its id: it resumes and moves to the id-keyed record
        call = self.send([SYSTEM, USER, reply(), {'role': 'user', 'content': 'NEXT'}], key=SID)
        self.assertEqual(call['resume'], 'S1')
        table = plugin._read_threads(plugin._threads_file())
        self.assertIn('s:' + SID, table)
        self.assertNotIn('S1', table)

    def test_without_a_key_the_hash_chain_still_carries_the_chat(self):
        self.send([SYSTEM, USER], key=None)
        call = self.send([SYSTEM, USER, reply(), {'role': 'user', 'content': 'NEXT'}], key=None)
        self.assertEqual(call['resume'], 'S1')


if __name__ == '__main__':
    unittest.main()
