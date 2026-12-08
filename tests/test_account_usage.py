"""The provider reports the agy quota windows, so the model picker can show its usage chip next to the provider name."""
import importlib.util
from datetime import datetime, timezone
from pathlib import Path
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("account_usage_agy", ROOT / "__init__.py")
plugin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plugin)

PAYLOAD = {
    "groups": [
        {"id": "gemini", "name": "Gemini", "windows": [
            {"id": "5h", "used": 11.3, "resets_at": "2026-12-08T07:21:07Z", "unused": False},
            {"id": "weekly", "used": 73.3, "resets_at": "2026-12-14T10:13:05Z", "unused": False}]},
        {"id": "claude_gpt", "name": "Claude / GPT", "windows": [
            {"id": "5h", "used": 0, "resets_at": None, "unused": True}]},
    ],
    "fetched_at": 1796714633, "stale": False, "error": None,
}


def profile(payload=None, boom=None):
    def fetch():
        if boom:
            raise boom
        return payload
    prof = plugin.AgyProfile(name="agy-acp")
    plugin._usage_api = lambda: SimpleNamespace(fetch=fetch)
    return prof


class AccountUsageTest(unittest.TestCase):
    def test_every_window_is_reported_with_group_label_percent_and_reset(self):
        snap = profile(PAYLOAD).fetch_account_usage()
        self.assertEqual(snap.provider, "agy-acp")
        self.assertEqual([w.label for w in snap.windows], ["Gemini 5h", "Gemini weekly", "Claude / GPT 5h"])
        self.assertEqual(snap.windows[0].used_percent, 11.3)
        self.assertEqual(snap.windows[1].reset_at, datetime(2026, 12, 14, 10, 13, 5, tzinfo=timezone.utc))
        self.assertIsNone(snap.unavailable_reason)

    def test_a_window_is_scoped_to_its_model_group_never_to_the_whole_login(self):
        snap = profile(PAYLOAD).fetch_account_usage()
        self.assertEqual({w.scope for w in snap.windows}, {"model"})

    def test_a_never_used_window_has_no_reset(self):
        self.assertIsNone(profile(PAYLOAD).fetch_account_usage().windows[2].reset_at)

    def test_the_snapshot_keeps_the_time_of_the_data_so_old_data_ages_out(self):
        snap = profile(PAYLOAD).fetch_account_usage()
        self.assertEqual(snap.fetched_at, datetime.fromtimestamp(1796714633, timezone.utc))

    def test_no_data_is_reported_as_unavailable(self):
        snap = profile({"groups": [], "fetched_at": None, "stale": False, "error": "agy usage failed (exit 1)"}).fetch_account_usage()
        self.assertEqual(snap.windows, ())
        self.assertIn("agy usage failed", snap.unavailable_reason)

    def test_a_crash_in_the_fetch_never_escapes(self):
        snap = profile(boom=RuntimeError("boom")).fetch_account_usage()
        self.assertEqual(snap.windows, ())
        self.assertTrue(snap.unavailable_reason)

    def test_the_loader_reads_the_dashboard_module_next_to_the_package(self):
        spec2 = importlib.util.spec_from_file_location("account_usage_agy2", ROOT / "__init__.py")
        fresh = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(fresh)
        self.assertTrue(callable(fresh._usage_api().fetch))


if __name__ == "__main__":
    unittest.main()
