"""Connect Hermes to the locally authenticated Antigravity CLI over ACP."""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace

from agent.acp_client import ACPClient, _format_messages_as_prompt, _render_message_content
from agent.acp_openai_bridge import completion_to_stream_chunks
from providers import register_provider
from providers.base import ProviderProfile

_usage_capture = ContextVar("agy_usage_capture", default=None)
# One record per agy session, kept in a small file so a restart still resumes:
# sid -> {"sid", "n": messages agy has seen, "h": hash chain over them, "m": model, "t": hash of the tools}
_thread_ctx = ContextVar("agy_thread", default=None)
_threads_lock = threading.Lock()
_MAX_THREADS = 512  # a record is ~270 bytes and there is one per chat, so this is years of chatting
_MAX_FORKS = 8  # how many detached turns (reviews, side questions) may keep a record beside the chats


def _threads_file():
    return Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes") / "cache" / "agy-acp-threads.json"


def _read_threads(path):
    """Valid records only; a missing, torn or foreign file counts as an empty table."""
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {key: entry for key, entry in raw.items()
            if isinstance(entry, dict) and all(isinstance(entry.get(f), str) for f in ("sid", "h", "m", "t"))
            and isinstance(entry.get("n"), int) and not isinstance(entry.get("n"), bool)}


_KEY_PREFIX = "s:"  # table key of a record filed under Hermes' session id instead of a hash chain


def _take_session_key(kwargs):
    """Hermes' session id, handed in through `extra_body`; removed so it never reaches agy."""
    extra = kwargs.get("extra_body")
    if not isinstance(extra, dict):
        return ""
    extra = dict(extra)
    key = str(extra.pop("agy_session_key", "") or "").strip()
    if extra:
        kwargs["extra_body"] = extra
    else:
        kwargs.pop("extra_body", None)
    return key


def _find_thread(model, tools, digests, key=""):
    """With a session key: that one record, checked in constant time. Without: the longest matching prefix chain."""
    tools_hash = _tools_hash(tools)
    table = _read_threads(_threads_file())
    if key:
        entry = table.get(_KEY_PREFIX + key)
        # The last message agy saw must still be there, or the history was rebuilt (compression, edit).
        if (entry and entry["m"] == model and entry["t"] == tools_hash and 0 < entry["n"] <= len(digests)
                and digests[entry["n"] - 1] == entry["h"]):
            return entry
        return None
    best = None
    for name, entry in table.items():
        if name.startswith(_KEY_PREFIX):
            continue
        n = entry["n"]
        if (entry["m"] == model and entry["t"] == tools_hash and 0 < n <= len(digests)
                and _chain(digests[:n]) == entry["h"] and (best is None or n > best["n"])):
            best = entry
    return best


def _store_thread(sid, entry):
    """Set or (entry=None) drop one record. Re-read under a lock, so other processes keep their records."""
    path = _threads_file()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _threads_lock, open(path.with_suffix(".lock"), "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            table = _read_threads(path)
            table.pop(sid, None)
            if entry:
                table[sid] = entry
            # A review forks once per turn and is never touched again, so its records must not push the chats out:
            # keep the newest few, then the table's own limit.
            forks = [key for key, entry in table.items() if entry.get("f")]
            for key in forks[:-_MAX_FORKS]:
                table.pop(key, None)
            table = dict(list(table.items())[-_MAX_THREADS:])
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".agy-acp-threads-")  # mode 0600
            try:
                with os.fdopen(fd, "w") as handle:
                    json.dump(table, handle)
                os.replace(tmp, path)
            except BaseException:
                os.unlink(tmp)
                raise
    except OSError:
        pass  # Persistence is an optimisation: without it the next call replays the history.


class _ResumeFailed(RuntimeError):
    pass
# Qualified by a live agy 1.5.18 Gemini 4 Neon ACP probe, not a family-name guess.
_context_windows = {"gemini-4-neon": 1048576}


def _counter(value):
    return value if type(value) is int and value >= 0 else None


def _completion_usage(raw):
    """ACP per-prompt counters, never the cumulative usage_update.used gauge."""
    if not isinstance(raw, dict):
        return None
    prompt, output = (_counter(raw.get(key)) for key in ("inputTokens", "outputTokens"))
    if prompt is None or output is None:
        return None
    cached, written, thought = (_counter(raw.get(key)) or 0 for key in (
        "cachedReadTokens", "cachedWriteTokens", "thoughtTokens"))
    if cached + written > prompt:
        return None
    total = _counter(raw.get("totalTokens"))
    return SimpleNamespace(
        prompt_tokens=prompt, completion_tokens=output,
        total_tokens=total if total is not None else prompt + output,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached, cache_write_tokens=written),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=thought),
    )


def _digest(message):
    """Identity of a message that survives pruned tool output."""
    if not isinstance(message, dict):
        return repr(message)
    role = message.get("role")
    if role == "system":  # Hermes rebuilds the system prompt (skills, memory); agy keeps the one it got first.
        return "system"
    ids = [call.get("id") for call in message.get("tool_calls") or () if isinstance(call, dict)]
    body = "" if role == "tool" else _render_message_content(message.get("content"))
    return hashlib.sha256(json.dumps([role, body, ids, message.get("tool_call_id")]).encode()).hexdigest()


def _chain(digests):
    return hashlib.sha256("".join(digests).encode()).hexdigest()


def _tools_hash(tools):
    return hashlib.sha256(json.dumps(tools, sort_keys=True, default=str).encode()).hexdigest()


def _replay_messages(messages, result_label="Historical tool result: "):
    """Project historical tool links into text for the content-only ACP formatter.

    Keep these distinct from executable <tool_call> response blocks. Never change
    Hermes's canonical history, and budget the fully projected prompt below.
    """
    replay = []
    for message in messages:
        if not isinstance(message, dict):
            replay.append(message)
            continue
        role = str(message.get("role") or "").strip().lower()
        content = _render_message_content(message.get("content"))
        if role == "assistant" and message.get("tool_calls"):
            calls = "\n".join(json.dumps(call, ensure_ascii=False) for call in message["tool_calls"])
            content = "\n\n".join(part for part in (
                content, "Historical tool calls (already issued; not new requests):\n" + calls,
            ) if part)
        elif role == "tool":
            metadata = {key: message[key] for key in ("tool_call_id", "name", "tool_name") if message.get(key)}
            if metadata:
                content = result_label + json.dumps(metadata, ensure_ascii=False) + "\n" + content
        replay.append({**message, "content": content})
    return replay


class AgyClient(ACPClient):
    default_command = "agy"
    default_args = ("acp",)
    command_env_vars = ("HERMES_AGY_ACP_COMMAND",)
    args_env_var = "HERMES_AGY_ACP_ARGS"
    marker_base_url = "acp://agy"
    placeholder_model = "agy-acp"
    label = "Antigravity ACP"
    auth_required_hint = "Run `agy acp --login` in a terminal, then retry."

    # Conservative transport budget, not the model's token context window.
    # agy silently clips a large session/prompt, including its newest turn (1.5.25: at 191,587 bytes).
    # HERMES_AGY_ACP_PROMPT_BYTES raises or lowers it; a missing or invalid value keeps 128 KiB.
    @property
    def _prompt_bytes(self):
        try:
            value = int(os.environ.get("HERMES_AGY_ACP_PROMPT_BYTES", ""))
        except ValueError:
            value = 0
        return value if value > 0 else 128 * 1024

    def _create_chat_completion(self, *, messages=None, model=None, tools=None, tool_choice=None, **kwargs):
        messages = list(messages or ())
        digests = [_digest(m) for m in messages]
        tools_hash = _tools_hash(tools)
        # Hermes names the chat, so the record is found by its id, not by hashing the whole history.
        origin = _fork_origin()
        key = _take_session_key(kwargs)
        store_key = key + (os.sep + origin if origin else "") if key else ""
        known = _find_thread(model, tools, digests, store_key) if store_key else None
        if known is None and key:
            # The chat's own record is the fork base of a detached turn.
            known = _find_thread(model, tools, digests, key)
        chain_entry = None
        if known is None:
            # A chat filed under the old hash chain still resumes; it is re-filed under its id below.
            known = chain_entry = _find_thread(model, tools, digests)
        n = known["n"] if known else 0
        resume = known["sid"] if known and os.environ.get("HERMES_AGY_ACP_RESUME") != "0" and tool_choice in (None, "auto") else None
        # A detached turn (background review, side question) starts from the chat's history but is not part of it.
        # It forks the chat's agy session, so the chat's own session and record stay as they were.
        fork = bool(resume and origin and not known.get("f"))
        # agy already holds everything up to its own last reply. Hermes may have kept that reply or dropped it
        # (empty answer), and a retry may bring nothing new at all. Send what is new, or ask agy to go on.
        delta = messages[n + 1:] if resume and n < len(messages) and messages[n].get("role") == "assistant" else messages[n:]
        if resume and not delta:
            delta = [{"role": "user", "content": "Continue. Your last reply did not reach the user. Pick up where you stopped."}]
        # The record stays on failure: a retry then resumes (a rare duplicate delta) instead of replaying everything.
        try:
            if not resume:
                raise _ResumeFailed("no resumable session")
            completion, sid = self._complete(delta, model, None, None, kwargs, resume, "Tool result: ", fork)
        except _ResumeFailed:
            # agy no longer knows it, or resuming is off. Never drop the chat's record on a detached turn.
            if store_key:
                _store_thread(_KEY_PREFIX + store_key, None)
            elif known and not fork:
                _store_thread(known["sid"], None)
            completion, sid = self._complete(messages, model, tools, tool_choice, kwargs, None)
        if sid:
            record = {"sid": sid, "n": len(digests), "m": str(model), "t": tools_hash,
                      **({"f": True} if origin else {})}
            if store_key:
                record["h"] = digests[-1] if digests else ""  # one digest: O(1) to check next time
                _store_thread(_KEY_PREFIX + store_key, record)
                if chain_entry:
                    _store_thread(chain_entry["sid"], None)  # moved to the id-keyed record
            else:
                record["h"] = _chain(digests)
                _store_thread(sid, record)
        return completion

    def _complete(self, messages, model, tools, tool_choice, kwargs, resume, result_label="Historical tool result: ", fork=False):
        replay = list(messages)  # Do not edit Hermes's canonical history.
        kwargs = dict(kwargs)  # A fallback replay needs the original options, stream included.

        def excess():
            rendered = _format_messages_as_prompt(
                _replay_messages(replay, result_label), model=model, tools=tools, tool_choice=tool_choice)
            return len(rendered.encode("utf-8")) - self._prompt_bytes

        marker = "\n[middle omitted from ACP replay]\n"
        refused = ("Antigravity ACP: too little room for usable tool excerpts. "
                   "Use /compress with another provider before retrying; nothing was sent.")

        def slots(kinds):
            """(message index, tool-call index or None, text) for every cuttable text. The system prompt and the newest chat message stay whole."""
            found = []
            for i, message in enumerate(replay):
                if not isinstance(message, dict):
                    continue
                if "tool" in kinds and message.get("role") == "tool":
                    found.append((i, None, _render_message_content(message.get("content"))))
                if "other" in kinds and message.get("role") in ("assistant", "user") and i < len(replay) - 1:
                    found.append((i, None, _render_message_content(message.get("content"))))
                    for j, call in enumerate(message.get("tool_calls") or ()):
                        if isinstance((call.get("function") or {}).get("arguments"), str):
                            found.append((i, j, call["function"]["arguments"]))
            return found

        def shrink(found, over):
            """Cut head and tail of the texts, small ones whole first. Nothing is changed if it cannot fit."""
            data = [(i, j, text.encode("utf-8")) for i, j, text in found]
            available = sum(len(d) for _, _, d in data) - over
            plan = []
            for count, (i, j, d) in enumerate(sorted(data, key=lambda item: len(item[2]))):
                cap = available // (len(data) - count)
                if len(d) <= cap:
                    available -= len(d)
                    continue
                if cap < len(marker) + 128:
                    return False
                available -= cap
                keep = cap - len(marker)  # ASCII marker; slice by UTF-8 bytes.
                plan.append((i, j, d[:(keep + 1) // 2].decode("utf-8", "ignore") + marker + d[len(d) - keep // 2:].decode("utf-8", "ignore")))
            for i, j, text in plan:
                if j is None:
                    replay[i] = {**replay[i], "content": text}
                else:  # Cut a copy: never touch Hermes's own tool-call objects.
                    calls = [{**c, "function": dict(c["function"])} for c in replay[i]["tool_calls"]]
                    calls[j]["function"]["arguments"] = text
                    replay[i] = {**replay[i], "tool_calls": calls}
            return True

        for _ in range(3):  # Escaping makes the rendered text a bit longer than its source: re-measure.
            over = excess()
            if over <= 0:
                break
            # Tool results first. Only when they cannot make room, old tool-call arguments and chat text are cut too.
            if not shrink(slots("tool"), over) and not shrink(slots(("tool", "other")), over):
                raise ValueError(refused)
        if excess() > 0:
            raise ValueError("Antigravity ACP: instructions and conversation exceed the safe prompt budget. "
                             "Use /compress with another provider before retrying; nothing was sent.")
        stream = kwargs.pop("stream", False)
        captured = {"model": None}
        ctx = {"resume": resume, "fork": fork, "sid": None}
        token, thread_token = _usage_capture.set(captured), _thread_ctx.set(ctx)
        try:
            completion = super()._create_chat_completion(
                messages=_replay_messages(replay, result_label), model=model, tools=tools, tool_choice=tool_choice,
                stream=False, **kwargs)
        finally:
            _usage_capture.reset(token)
            _thread_ctx.reset(thread_token)
        completion.usage = _completion_usage(captured.get("usage"))
        completion.acp_context_used = captured.get("used")
        completion.acp_context_size = captured.get("size")
        if captured.get("model") and captured.get("size"):
            _context_windows[captured["model"]] = captured["size"]
        return (completion_to_stream_chunks(completion) if stream else completion), ctx["sid"]

    @contextmanager
    def _session(self, timeout_seconds, **kwargs):
        with super()._session(timeout_seconds, **kwargs) as (session, request):
            ctx = _thread_ctx.get()
            if ctx is not None:
                thrown = session.get("sessionId")  # `session/new` opened it; the switch below never uses it
                if ctx["resume"]:
                    method = "session/fork" if ctx["fork"] else "session/resume"
                    try:
                        opened = request(method, {"sessionId": ctx["resume"], "cwd": self._acp_cwd, "mcpServers": []})
                        sid = opened.get("sessionId") if ctx["fork"] and isinstance(opened, dict) else ctx["resume"]
                        if not isinstance(sid, str) or not sid:
                            raise RuntimeError("session/fork returned no session id")
                    except (RuntimeError, TimeoutError) as exc:
                        raise _ResumeFailed(str(exc)) from exc
                    session = {**session, "sessionId": sid}
                    _discard_session(request, self._acp_cwd, thrown)
                ctx["sid"] = session.get("sessionId")
            captured = _usage_capture.get()
            if captured is not None:
                captured["model"] = next((option.get("currentValue") for option in session.get("configOptions", [])
                                          if option.get("id") == "model"), None)

            def observed_request(method, params, **sinks):
                result = request(method, params, **sinks)
                captured = _usage_capture.get()
                if captured is not None:
                    if method == "session/prompt" and isinstance(result, dict):
                        captured["usage"] = result.get("usage")
                    elif method == "session/set_config_option" and params.get("configId") == "model":
                        captured["model"] = params.get("value")
                    elif method == "session/set_model":
                        captured["model"] = params.get("modelId")
                return result
            yield session, observed_request

    def _handle_server_message(self, msg, **kwargs):
        captured = _usage_capture.get()
        if captured is not None and msg.get("method") == "session/update":
            update = (msg.get("params") or {}).get("update") or {}
            if isinstance(update, dict) and update.get("sessionUpdate") == "usage_update":
                used, size = (_counter(update.get(key)) for key in ("used", "size"))
                if used is not None and size is not None and size > 0:
                    captured.update(used=used, size=size)
        return super()._handle_server_message(msg, **kwargs)


def _fork_origin():
    """Label of a detached Hermes turn (background review, side question, plugin fork), "" for the chat's own turn."""
    try:
        from agent.turn_facade import detached_fork_origin
        return detached_fork_origin() or ""
    except Exception:
        return ""


def _discard_session(request, cwd, session_id):
    """Close the session `session/new` opened for this call and remove the empty file agy wrote for it.

    The base client opens a fresh session before it can switch to the chat's own one, so that session is never
    used again. `session/close` alone leaves its file on disk; the file is ours, so it goes too.
    """
    if not isinstance(session_id, str) or not session_id or os.sep in session_id or (os.altsep and os.altsep in session_id):
        return
    try:
        request("session/close", {"sessionId": session_id, "cwd": cwd})
    except Exception:
        return  # the call itself is fine; only the cleanup was refused
    try:
        home = Path(os.environ.get("HOME") or Path.home())
        (home / ".gemini" / "antigravity-cli" / "conversations" / f"{session_id}.db").unlink(missing_ok=True)
    except OSError:
        pass


def _usage_api():
    """The quota fetcher behind the model picker chip (`usage.py`), loaded on first use."""
    module = _usage_api.module
    if module is None:
        path = Path(__file__).resolve().parent / "usage.py"
        spec = importlib.util.spec_from_file_location("agy_acp_usage_api", path)
        module = _usage_api.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


_usage_api.module = None


def _parse_time(value):
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, ValueError):
        return None


def _group_has_quota(group):
    """A group is usable while every window it reports has quota left: one spent window caps the group."""
    return all(not isinstance(win.get("used"), bool) and isinstance(win.get("used"), (int, float))
               and win["used"] < 100 for win in group["windows"])


def _detail_line(group, win):
    """A window of the group the picker chip does not speak for, as the plain `/usage` line Hermes prints."""
    used = win["used"]
    line = f"{group['name']} {win['id']}: {max(0, round(100 - used))}% remaining ({max(0, round(used))}% used)"
    reset = _parse_time(win.get("resets_at"))
    if reset is None:
        return line
    seconds = int((reset - datetime.now(timezone.utc)).total_seconds())
    stamp = reset.astimezone().strftime("%Y-%m-%d %H:%M %Z")
    if seconds <= 0:
        return f"{line} • resets now ({stamp})"
    hours, rest = divmod(seconds, 3600)
    minutes = rest // 60
    if hours >= 24:
        days, hours = divmod(hours, 24)
        return f"{line} • resets in {days}d {hours}h ({stamp})"
    return f"{line} • resets in {hours}h {minutes}m ({stamp})" if hours else f"{line} • resets in {minutes}m ({stamp})"


class AgyProfile(ProviderProfile):
    def build_extra_body(self, *, session_id=None, **context):
        """Name the chat to the provider, so its agy session is kept by that name instead of a history hash."""
        return {"agy_session_key": str(session_id)} if session_id else {}

    def fetch_account_usage(self, *, base_url=None, api_key=None):
        """The agy quota windows from `agy usage --json`; a failure is an `unavailable_reason`, never a raise."""
        from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow

        try:
            data = _usage_api().fetch()
        except Exception as exc:
            data = {"groups": [], "fetched_at": None, "error": str(exc) or type(exc).__name__}
        groups = data["groups"]
        # The picker chip speaks for ONE group: Gemini first, Claude / GPT only once Gemini is spent.
        # The picker sorts windows tightest-first, so a spent sibling would always win the chip.
        active = next((group for group in groups if _group_has_quota(group)), groups[0] if groups else None)
        shown = active or {"name": "", "windows": ()}
        windows = tuple(
            AccountUsageWindow(label=f"{shown['name']} {win['id']}", used_percent=win["used"],
                               reset_at=_parse_time(win.get("resets_at")), scope="model")
            for win in shown["windows"]
        )
        details = tuple(
            _detail_line(group, win) for group in groups if group is not active for win in group["windows"]
            if not isinstance(win.get("used"), bool) and isinstance(win.get("used"), (int, float))
        )
        fetched = data.get("fetched_at")
        return AccountUsageSnapshot(
            provider=self.name, source="agy_usage", title="Antigravity quota",
            fetched_at=datetime.fromtimestamp(fetched, timezone.utc) if fetched else datetime.now(timezone.utc),
            windows=windows, details=details,
            unavailable_reason=None if windows else (data.get("error") or "No quota data"),
        )

    def get_model_context_length(self, model):
        return _context_windows.get(model)

    def create_client(self, **client_kwargs):
        return AgyClient(**client_kwargs)

    def fetch_models(self, *, api_key=None, base_url=None, timeout=8.0):
        try:
            return AgyClient().list_models(timeout_seconds=timeout)
        except Exception:
            return None


register_provider(AgyProfile(
    name="agy-acp",
    display_name="Antigravity ACP",
    description="Antigravity CLI via ACP",
    auth_type="external_process",
    base_url="acp://agy",
    process_command="agy",
    process_args=("acp",),
    process_command_env_vars=("HERMES_AGY_ACP_COMMAND",),
    process_args_env_var="HERMES_AGY_ACP_ARGS",
    login_args=("acp", "--login"),
    fallback_models=(),
))
