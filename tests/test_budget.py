"""The prompt budget defaults to 128 KiB and can be raised with HERMES_AGY_ACP_PROMPT_BYTES."""
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import os as _os, tempfile as _tempfile
_os.environ['HERMES_HOME'] = _tempfile.mkdtemp()  # keep tests away from the real session table
spec = importlib.util.spec_from_file_location('profile_agy', Path(__file__).resolve().parents[1] / '__init__.py')
plugin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plugin)
DEFAULT = 128 * 1024
RAISED = 180 * 1024
MESSAGES = [{'role': 'user', 'content': 'CHECK_NEWEST'}, {'role': 'tool', 'content': 'x' * 300000}]


class PromptBudgetTest(unittest.TestCase):
    def send(self, env=None):
        client = plugin.AgyClient()
        with patch.dict(os.environ, env or {}), patch.object(client, '_run_prompt', return_value=('hello', '')) as send:
            client.chat.completions.create(messages=MESSAGES)
        return send.call_args.args[0]

    def test_default_budget_is_128_kib(self):
        self.assertLessEqual(len(self.send().encode()), DEFAULT)

    def test_env_raises_the_budget(self):
        size = len(self.send({'HERMES_AGY_ACP_PROMPT_BYTES': str(RAISED)}).encode())
        self.assertGreater(size, DEFAULT)
        self.assertLessEqual(size, RAISED)

    def test_invalid_env_keeps_the_default(self):
        for value in ('abc', '0', '-5', '', '²'):
            with self.subTest(value=value):
                self.assertLessEqual(len(self.send({'HERMES_AGY_ACP_PROMPT_BYTES': value}).encode()), DEFAULT)


if __name__ == '__main__':
    unittest.main()
