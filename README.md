# hermes-agy-acp

Use a signed-in [Antigravity CLI](https://antigravity.google/docs/cli/reference) (`agy`) as a model provider inside [Hermes Agent](https://github.com/NousResearch/hermes-agent). `agy` runs as an ACP subprocess. Hermes keeps its provider interface, tool loop, and approvals.

This is a `kind: model-provider` plugin. It subclasses Hermes' `ACPClient` and registers provider `agy-acp`. It does not patch Hermes source.

Two other catalog entries also reach Antigravity, by different routes:

| Entry | Route |
| --- | --- |
| `antigravity-acp-provider` | Google's official Antigravity ACP server binary |
| `antigravity-agy` | `agy` as a tool-stripped custom agent, with Hermes tools exposed through an MCP inventory |
| `agy-acp` (this plugin) | `agy acp` over Hermes' ACP client. Hermes executes tools. The plugin projects prior tool calls into the text replay and reports ACP usage counters. |

## Disclosure

The plugin spawns `agy` from `PATH` (`agy acp` for each completion, `agy acp --login` when Hermes asks the CLI to sign in, and `agy usage --json` for the quota chip). Prompts, projected tool history, and tool schemas go to Google through that process and count against the Antigravity subscription `agy` is signed in to. The plugin does not read, copy, or write `agy` credential files, Hermes `auth.json`, or other secret stores. It does not self-update.

`agy` 1.5.18 silently clips an oversized ACP prompt, including the newest turn. This provider refuses a request that cannot fit in 128 KiB of UTF-8 before it launches `agy`.

## Prerequisites

- Hermes Agent `>= 0.21.6` (external-process ACP providers)
- `agy` on `PATH`, signed in (`agy acp --login`)

`HERMES_AGY_ACP_COMMAND` overrides the binary. `HERMES_AGY_ACP_ARGS` replaces the whole argv (`acp` by default) and is split with `shlex`, not a shell.

## Install

After this repo is listed in the [Hermes plugin catalog](https://hermes-agent.nousresearch.com/docs/user-guide/features/plugins#discovering-plugins--the-hermes-plugin-catalog):

```bash
hermes plugins install agy-acp
hermes plugins enable agy-acp
```

`hermes plugins install agy-acp` checks out the catalog's pinned commit. Until that listing exists, install this repository directly into the profile that should see it:

```bash
git clone https://github.com/grewety/hermes-agy-acp.git
mkdir -p "${HERMES_HOME:-$HOME/.hermes}/plugins/model-providers"
cp -a hermes-agy-acp "${HERMES_HOME:-$HOME/.hermes}/plugins/model-providers/agy-acp"
```

A fresh Hermes process registers provider `agy-acp`. Point a model at it:

```yaml
model:
  provider: agy-acp
  default: gemini-4-neon
```

```bash
hermes -z "Reply with the single word pong." --provider agy-acp -m gemini-4-neon
```

Gemini 4 Neon's 1,048,576-token window was confirmed with `agy` 1.5.18 and is exposed through `ProviderProfile.get_model_context_length`. Other model ids are learned from successful ACP sessions. An explicit Hermes context-length override still wins.

## Behavior

The shared ACP client starts a new subprocess for each completion and formats message content as text. It does not forward structured `tool_calls`. This provider copies those links into historical text before that formatter runs, then leaves Hermes's canonical messages unchanged. Tool-only assistant messages, call names, argument strings, ids, and result links survive across model rounds.

When the projected prompt exceeds 128 KiB, small tool results are kept whole and larger results share the remaining bytes as head and tail excerpts. If that is not enough, older tool-call arguments and older chat text are cut the same way. The system prompt and the newest chat message are never cut. Instructions and call metadata are not dropped. A request that still cannot fit fails before `agy` starts. Compress with another provider and retry. A missing middle is not a request to repeat a finished read.

## Resuming the agy session

Each call used to replay the whole conversation, so Hermes had to compress long chats to stay under the prompt budget. The provider now remembers the `agy` session of a conversation and continues it with `session/resume`. Only the messages after agy's last reply are sent. The 128 KiB budget then applies to the first call and to full replays only.

A full replay still happens when the start of the history, the model or the tool set changed, after a context compression, and when `agy` no longer knows the session. The session table lives in `$HERMES_HOME/cache/agy-acp-threads.json` (mode 0600, replaced atomically, 64 newest sessions). Each record holds the session id, a message count, one hash over the covered messages, the model and a hash of the tools, so it stays a few hundred bytes however long the chat is. The provider finds a conversation by that prefix hash. The system prompt is left out of it: Hermes rebuilds it now and then, and agy keeps the one it received first. A failed call keeps its record, so a retry resumes the session; at worst agy sees the new messages twice. A retry with an unchanged history (agy answered with nothing, for example a quota notice) resumes with a short "continue" prompt instead of replaying the whole chat.

A turn that Hermes runs beside the chat (the background memory review, a side question, a plugin fork) starts from the chat's history but is not part of it. It forks the chat's `agy` session with `session/fork` and writes its own record, so the chat's session and record stay as they were. Without this, one finished review replaced the chat's record and the next chat call had to replay the whole history, which is refused above the budget.

Hermes names every chat with a session id, and the provider hands that id back through `build_extra_body`. The record is therefore filed under that id, and the next call finds its agy session in constant time instead of hashing the whole history. A record stands while its last message is still in the history, so a compressed or rewritten chat starts a new agy session. Records from the older hash-chain layout still resume and move over to the id-keyed record on their next call. A detached turn is filed beside the chat as `<id>` plus its origin, so it never overwrites the chat's record.

Every call first opens a fresh `agy` session before it can continue the chat's own one. That fresh session is never used again, so the provider closes it with `session/close` and removes the empty session file `agy` wrote for it. Without that, a long chat left one abandoned session behind per call.

`HERMES_AGY_ACP_RESUME=0` turns resuming off. `HERMES_AGY_ACP_PROMPT_BYTES` raises the replay budget (default 131072). Keep it below the point where `agy` clips; 1.5.25 clipped at about 191,000 bytes.

ACP `inputTokens`, `outputTokens`, cache read and write, and `thoughtTokens` are copied onto Hermes's normal usage object, including streamed completions. Missing or malformed usage stays unknown so Hermes can estimate. `usage_update.used` and `size` are stored separately as `acp_context_used` and `acp_context_size`. That gauge includes output. It is not billing input and is not written into `prompt_tokens`.

## Quota chip (Desktop)

When the focused chat runs on this provider, the Desktop status bar shows a small ring: how much of the tightest `agy` quota window of the active model group (Gemini, or Claude / GPT) is used. It stays grey under 80 %, shows the percent from 80 %, and turns red, with the reset time, from 95 %. A click opens the 5 h and weekly window of both groups as bars, each with its reset time.

The numbers come from `agy usage --json`, the quota command of the unmodified CLI. The backend (`dashboard/plugin_api.py`, route `/api/plugins/agy-acp/usage`) runs that one command with a 20 s timeout and reuses the answer for 60 s. It reads no Antigravity credentials or tokens. The Desktop half (`desktop/plugin.js`) is opt-in under Settings → Plugins. A right-click on the status bar lists the chip as "Antigravity quota" so it can be hidden and shown again. A new backend route needs a restart of the dashboard service.

The provider also reports the same windows to Hermes (`fetch_account_usage`). `/usage` lists them, and the model picker shows its usage chip beside the provider name once a window has 20 % or less left. Each window belongs to its model group, so a full Gemini window never marks the Claude / GPT models as out.

## Catalog

Listing requires a reviewed pull request that adds one file, `plugin-catalog/agy-acp.yaml`, to [NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent). The template is [`docs/catalog-entry.yaml`](docs/catalog-entry.yaml). Replace `sha` with the full commit to pin, then run the same check catalog CI runs:

```bash
hermes plugins validate /path/to/hermes-agy-acp --install-deps
```

`hermes plugins validate` warns, and does not fail, on this plugin's imports of `agent.acp_client._format_messages_as_prompt`, `agent.acp_client._render_message_content`, and `agent.acp_openai_bridge.completion_to_stream_chunks`. Those names are how the provider matches Hermes's ACP prompt bytes and stream shape. They are not a runtime patch of Hermes.

## Tests

Unit tests need a Hermes checkout on `PYTHONPATH` and that checkout's interpreter:

```bash
PYTHONPATH="$HERMES_CHECKOUT" \
  "$HERMES_CHECKOUT/venv/bin/python" -m unittest discover -s tests -v
```

The suite does not launch `agy`.

## License

MIT
