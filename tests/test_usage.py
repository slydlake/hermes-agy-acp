"""Synthetic ACP wire fixtures; no external process or inference in this suite."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agent.acp_client import ACPClient

import os as _os, tempfile as _tempfile
_os.environ['HERMES_HOME'] = _tempfile.mkdtemp()  # keep tests away from the real session table
spec = importlib.util.spec_from_file_location('usage_agy', Path(__file__).resolve().parents[1] / '__init__.py')
plugin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plugin)


class UsageTest(unittest.TestCase):
    def completion(self, usage, *, stream=False, update=None):
        client = plugin.AgyClient()

        @contextmanager
        def session(base, timeout_seconds, **kwargs):
            def request(method, params, **sinks):
                if method == 'session/prompt':
                    if update is not None:
                        base._handle_server_message({
                            'method': 'session/update', 'params': {'sessionId': 'fixture', 'update': update},
                        }, process=SimpleNamespace(stdin=None), cwd=client._acp_cwd,
                            text_parts=sinks.get('text_parts'), reasoning_parts=sinks.get('reasoning_parts'))
                    sinks['text_parts'].append('ACK')
                    return {'stopReason': 'end_turn', 'usage': usage}
                return {}
            yield {'sessionId': 'fixture', 'configOptions': [{
                'id': 'model', 'category': 'model', 'currentValue': 'fixture-model',
                'options': [{'value': 'fixture-model'}],
            }]}, request

        with patch.object(ACPClient, '_session', session):
            return client.chat.completions.create(
                messages=[{'role': 'user', 'content': 'ACK'}], model='fixture-model', stream=stream)

    def test_real_prompt_usage_reaches_completion(self):
        result = self.completion({'inputTokens': 11932, 'outputTokens': 30,
                                  'cachedReadTokens': 500, 'cachedWriteTokens': 100,
                                  'thoughtTokens': 28, 'totalTokens': 11962})
        self.assertEqual(result.usage.prompt_tokens, 11932)
        self.assertEqual(result.usage.completion_tokens, 30)
        self.assertEqual(result.usage.total_tokens, 11962)
        self.assertEqual(result.usage.prompt_tokens_details.cached_tokens, 500)
        self.assertEqual(result.usage.prompt_tokens_details.cache_write_tokens, 100)
        self.assertEqual(result.usage.completion_tokens_details.reasoning_tokens, 28)
        self.assertEqual(result.choices[0].message.content, 'ACK')

    def test_missing_or_invalid_usage_stays_unknown(self):
        for usage in (None, {}, [], {'totalTokens': 19},
                      {'inputTokens': True, 'outputTokens': 2},
                      {'inputTokens': -1, 'outputTokens': 2},
                      {'inputTokens': '20', 'outputTokens': 2},
                      {'inputTokens': 20, 'outputTokens': 2, 'cachedReadTokens': 21}):
            with self.subTest(usage=usage):
                self.assertIsNone(self.completion(usage).usage)

    def test_stream_has_usage_and_missing_total_is_derived(self):
        chunks = self.completion({'inputTokens': 20, 'outputTokens': 3}, stream=True)
        self.assertEqual(chunks[0].choices[0].delta.content, 'ACK')
        self.assertIsNone(chunks[0].usage)
        self.assertEqual(chunks[-1].usage.prompt_tokens, 20)
        self.assertEqual(chunks[-1].usage.total_tokens, 23)

    def test_usage_update_is_not_misreported_as_billable_input(self):
        result = self.completion(None, update={
            'sessionUpdate': 'usage_update', 'used': 100, 'size': 1048576})
        self.assertIsNone(result.usage)

    def test_real_zero_is_preserved_and_optional_invalid_fields_are_ignored(self):
        result = self.completion({'inputTokens': 0, 'outputTokens': 0, 'thoughtTokens': 'bad'})
        self.assertEqual(result.usage.prompt_tokens, 0)
        self.assertEqual(result.usage.total_tokens, 0)
        self.assertEqual(result.usage.completion_tokens_details.reasoning_tokens, 0)

    def test_context_gauge_is_separate_and_provider_exposes_verified_window(self):
        result = self.completion({'inputTokens': 90, 'outputTokens': 10}, update={
            'sessionUpdate': 'usage_update', 'used': 100, 'size': 65536})
        self.assertEqual(getattr(result, 'acp_context_used', None), 100)
        self.assertEqual(getattr(result, 'acp_context_size', None), 65536)
        self.assertEqual(result.usage.prompt_tokens, 90)
        profile = plugin.AgyProfile(name='fixture')
        self.assertEqual(profile.get_model_context_length('fixture-model'), 65536)
        self.assertEqual(profile.get_model_context_length('gemini-4-neon'), 1048576)
        self.assertIsNone(profile.get_model_context_length('unknown-model'))

    def test_bad_gauge_does_not_poison_window_metadata(self):
        for update in ({'sessionUpdate': 'usage_update', 'used': -1, 'size': 65536},
                       {'sessionUpdate': 'usage_update', 'used': 1, 'size': 0},
                       {'sessionUpdate': 'usage_update', 'used': 1, 'size': True}):
            result = self.completion(None, update=update)
            self.assertIsNone(getattr(result, 'acp_context_size', None))

    def test_stream_keeps_context_metadata(self):
        chunks = self.completion({'inputTokens': 20, 'outputTokens': 3}, stream=True,
                                 update={'sessionUpdate': 'usage_update', 'used': 23, 'size': 65536})
        self.assertEqual(getattr(chunks, 'acp_context_size', None), 65536)

    def test_hermes_normalization_does_not_double_count_cache_or_thought(self):
        from agent.usage_pricing import normalize_usage
        result = self.completion({'inputTokens': 100, 'outputTokens': 20,
                                  'cachedReadTokens': 30, 'cachedWriteTokens': 10, 'thoughtTokens': 8})
        canonical = normalize_usage(result.usage, provider='agy-acp', api_mode='chat_completions')
        self.assertEqual((canonical.input_tokens, canonical.cache_read_tokens,
                          canonical.cache_write_tokens, canonical.reasoning_tokens), (60, 30, 10, 8))
        self.assertEqual((canonical.prompt_tokens, canonical.output_tokens, canonical.total_tokens), (100, 20, 120))

    def test_missing_usage_reaches_hermes_estimation_branch(self):
        from agent.turn_usage import record_response_usage
        from unittest.mock import Mock
        compressor = SimpleNamespace(note_usage_less_response=Mock())
        agent = SimpleNamespace(context_compressor=compressor, session_api_calls=0,
                                model='fixture-model', provider='agy-acp')
        record_response_usage(agent, self.completion(None), messages=[], api_call_count=1,
                              api_duration=0, compression_attempts=0, max_compression_attempts=3)
        compressor.note_usage_less_response.assert_called_once_with()
        self.assertEqual(agent.session_api_calls, 1)

    def test_model_window_uses_native_provider_hook_and_respects_explicit_override(self):
        from agent.model_metadata import get_model_context_length
        profile = plugin.AgyProfile(name='fixture')
        with patch('providers.get_provider_profile', return_value=profile), \
                patch('agent.model_metadata._config_override_context_length', return_value=None), \
                patch('agent.model_metadata._endpoint_scoped_context_length', return_value=None):
            self.assertEqual(get_model_context_length('gemini-4-neon', base_url='acp://agy',
                                                      provider='agy-acp'), 1048576)
            self.assertEqual(get_model_context_length('gemini-4-neon', base_url='acp://agy',
                                                      provider='agy-acp', config_context_length=32768), 32768)

    def test_concurrent_completions_on_shared_client_keep_usage_separate(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        client = plugin.AgyClient()
        barrier = Barrier(2)

        @contextmanager
        def session(base, timeout_seconds, **kwargs):
            def request(method, params, **sinks):
                if method == 'session/prompt':
                    prompt = params['prompt'][0]['text']
                    count = 10 if 'LEFT_REQUEST' in prompt else 20
                    barrier.wait(timeout=5)
                    sinks['text_parts'].append('ACK')
                    return {'usage': {'inputTokens': count, 'outputTokens': 1}}
                return {}
            yield {'sessionId': 'fixture'}, request

        def send(label):
            return client.chat.completions.create(messages=[{'role': 'user', 'content': label}]).usage.prompt_tokens

        with patch.object(ACPClient, '_session', session), ThreadPoolExecutor(max_workers=2) as pool:
            left = pool.submit(send, 'LEFT_REQUEST')
            right = pool.submit(send, 'RIGHT_REQUEST')
            self.assertEqual((left.result(), right.result()), (10, 20))
