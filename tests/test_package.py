"""Packaging contract: the published tree stays free of machine-local paths."""
import ast
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("package_agy", ROOT / "__init__.py")
    plugin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plugin)
    return plugin


class PackageTest(unittest.TestCase):
    def test_source_has_no_machine_local_path(self):
        tree = ast.parse((ROOT / "__init__.py").read_text(encoding="utf-8"))
        literals = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)]
        for value in literals:
            self.assertNotIn("/home/", value)
            self.assertNotIn("/Users/", value)
            self.assertFalse(value.startswith("/"))

    def test_command_resolves_from_path_and_env(self):
        plugin = _load()
        self.assertEqual(plugin.AgyClient.default_command, "agy")
        self.assertEqual(plugin.AgyClient.default_args, ("acp",))
        self.assertEqual(plugin.AgyClient.command_env_vars, ("HERMES_AGY_ACP_COMMAND",))
        self.assertEqual(plugin.AgyClient.args_env_var, "HERMES_AGY_ACP_ARGS")
        profile = plugin.AgyProfile(
            name="agy-acp",
            process_command="agy",
            process_args=("acp",),
            process_command_env_vars=("HERMES_AGY_ACP_COMMAND",),
            process_args_env_var="HERMES_AGY_ACP_ARGS",
            login_args=("acp", "--login"),
        )
        self.assertEqual(profile.process_command, "agy")
        self.assertEqual(profile.login_args, ("acp", "--login"))

    def test_registered_provider_does_not_list_placeholder_as_model(self):
        from providers import get_provider_profile
        _load()
        profile = get_provider_profile("agy-acp")
        self.assertIsNotNone(profile)
        self.assertNotIn("agy-acp", profile.fallback_models)
