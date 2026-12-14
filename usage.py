"""The agy quota windows, read from the CLI's own `agy usage --json`.

Feeds the provider usage chip beside the provider name in the model picker (`fetch_account_usage` in
`__init__.py`). It never reads Antigravity credentials or tokens. Results are cached for a minute.
"""
import json
import os
import subprocess
import threading
import time

TTL = 60  # seconds a good answer is reused
RETRY = 10  # seconds before a failed call is tried again
TIMEOUT = 20  # seconds the CLI may take
WINDOWS = ("weekly", "5h")  # the order the provider lists them in; /usage keeps it
GROUP_ORDER = ("gemini", "claude_gpt")
GROUP_NAMES = {"gemini": "Gemini", "claude_gpt": "Claude / GPT"}
_cache = {}
_lock = threading.Lock()


def _group_id(name):
    lowered = name.lower()
    if "gemini" in lowered:
        return "gemini"
    if "claude" in lowered or "gpt" in lowered:
        return "claude_gpt"
    return "_".join(lowered.split())


def _window(bucket):
    """One bucket as a window, or None when it is not a usable 5h/weekly bucket."""
    if not isinstance(bucket, dict) or bucket.get("window") not in WINDOWS:
        return None
    remaining = bucket.get("remaining_fraction")
    if isinstance(remaining, bool) or not isinstance(remaining, (int, float)):
        return None
    reset = bucket.get("reset_time")
    # A group nobody used reports the Unix epoch as its reset: there is no reset to show.
    unused = remaining >= 1 and (not isinstance(reset, str) or reset.startswith("1970-"))
    return {"id": bucket["window"], "used": round(min(1, max(0, 1 - remaining)) * 100, 1),
            "resets_at": None if unused or not isinstance(reset, str) or reset.startswith("1970-") else reset,
            "unused": unused}


def parse(raw):
    """`agy usage --json` output -> {"groups": [...]}; ValueError when it has no usable window."""
    try:
        data = json.loads(raw)
        groups = data["command"]["data"]["groups"] if data.get("status") == "SUCCESS" else None
    except (ValueError, TypeError, KeyError, AttributeError):
        groups = None
    if not isinstance(groups, list):
        raise ValueError("agy usage returned no quota data")
    result = []
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get("name"), str) or not isinstance(group.get("buckets"), list):
            continue
        found = {w["id"]: w for w in map(_window, group["buckets"]) if w}
        windows = [found[w] for w in WINDOWS if w in found]
        if windows:
            gid = _group_id(group["name"])
            result.append({"id": gid, "name": GROUP_NAMES.get(gid, group["name"]), "windows": windows})
    if not result:
        raise ValueError("agy usage returned no quota data")
    result.sort(key=lambda g: GROUP_ORDER.index(g["id"]) if g["id"] in GROUP_ORDER else len(GROUP_ORDER))
    return {"groups": result}


def _run():
    command = os.environ.get("HERMES_AGY_ACP_COMMAND") or "agy"
    done = subprocess.run([command, "usage", "--json"], capture_output=True, text=True, timeout=TIMEOUT)
    if done.returncode != 0:
        raise ValueError("agy usage failed (exit %s)" % done.returncode)
    return parse(done.stdout)


def fetch():
    """The payload for the chip. Good data is reused for TTL seconds; after a failure the old data stays, marked stale."""
    with _lock:
        now = time.time()
        good, failed = _cache.get("good"), _cache.get("failed")
        if good and now - good["fetched_at"] < TTL and not good["error"]:
            return good
        if failed and now - failed["at"] < RETRY:
            return failed["payload"]
        try:
            payload = {**_run(), "fetched_at": int(now), "stale": False, "error": None}
            _cache["good"], _cache["failed"] = payload, None
            return payload
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            old = _cache.get("good")
            payload = {"groups": old["groups"] if old else [], "fetched_at": old["fetched_at"] if old else None,
                       "stale": bool(old), "error": str(exc) or type(exc).__name__}
            _cache["failed"] = {"at": now, "payload": payload}
            return payload
