"""Connect Hermes to the locally authenticated Antigravity CLI over ACP."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
from types import SimpleNamespace

from agent.acp_client import ACPClient, _format_messages_as_prompt, _render_message_content
from agent.acp_openai_bridge import completion_to_stream_chunks
from providers import register_provider
from providers.base import ProviderProfile

_usage_capture = ContextVar("agy_usage_capture", default=None)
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


def _replay_messages(messages):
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
                content = "Historical tool result: " + json.dumps(metadata, ensure_ascii=False) + "\n" + content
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
    # agy 1.5.18 silently clips a large session/prompt, including its newest turn.
    _prompt_bytes = 128 * 1024

    def _create_chat_completion(self, *, messages=None, model=None, tools=None, tool_choice=None, **kwargs):
        replay = list(messages or ())  # Do not edit Hermes's canonical history.

        def excess():
            rendered = _format_messages_as_prompt(_replay_messages(replay), model=model, tools=tools, tool_choice=tool_choice)
            return len(rendered.encode("utf-8")) - self._prompt_bytes

        over = excess()
        if over > 0:
            marker = "\n[middle omitted from ACP replay]\n"
            bodies = [(i, _render_message_content(m.get("content")).encode("utf-8"))
                      for i, m in enumerate(replay) if isinstance(m, dict) and m.get("role") == "tool"]
            available = sum(len(body) for _, body in bodies) - over
            # Spend small results in full first. Divide the remaining bytes among
            # the larger results, so one new dump cannot erase earlier evidence.
            for count, (i, data) in enumerate(sorted(bodies, key=lambda pair: len(pair[1]))):
                cap = available // (len(bodies) - count)
                if len(data) <= cap:
                    available -= len(data)
                    continue
                if cap < len(marker) + 128:
                    raise ValueError("Antigravity ACP: too little room for usable tool excerpts. "
                                     "Use /compress with another provider before retrying; nothing was sent.")
                available -= cap
                keep = cap - len(marker)  # ASCII marker; slice data by UTF-8 bytes.
                left, right = (keep + 1) // 2, keep // 2
                replay[i] = {**replay[i], "content": data[:left].decode("utf-8", "ignore") + marker
                             + data[-right:].decode("utf-8", "ignore")}
            if excess() > 0:
                raise ValueError("Antigravity ACP: instructions and conversation exceed the safe prompt budget. "
                                 "Use /compress with another provider before retrying; nothing was sent.")
        stream = kwargs.pop("stream", False)
        captured = {"model": None}
        token = _usage_capture.set(captured)
        try:
            completion = super()._create_chat_completion(
                messages=_replay_messages(replay), model=model, tools=tools, tool_choice=tool_choice,
                stream=False, **kwargs)
        finally:
            _usage_capture.reset(token)
        completion.usage = _completion_usage(captured.get("usage"))
        completion.acp_context_used = captured.get("used")
        completion.acp_context_size = captured.get("size")
        if captured.get("model") and captured.get("size"):
            _context_windows[captured["model"]] = captured["size"]
        return completion_to_stream_chunks(completion) if stream else completion

    @contextmanager
    def _session(self, timeout_seconds, **kwargs):
        with super()._session(timeout_seconds, **kwargs) as (session, request):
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


class AgyProfile(ProviderProfile):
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
    fallback_models=("agy-acp",),
))
