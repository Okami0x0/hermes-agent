# Qoder provider

Qoder account as a chat provider, through a small local OpenAI-compatible shim:

```
Hermes ── OpenAI HTTP/SSE ──▶ bridge.py ── Qoder Agent SDK ──▶ qodercli ──▶ Qoder
```

Qoder publishes no OpenAI-compatible model endpoint — inference runs over its own signed
transport — so `base_url` cannot point at Qoder directly. `bridge.py` is the part that can:
it speaks the OpenAI chat-completions protocol on `127.0.0.1:8713` and translates each
request into a Qoder Agent SDK run. Hermes talks to it exactly like any other `api_key`
provider, so streaming, history and the model picker need no core changes.

## Install

One-time, needs `uv` (the venv stays under `HERMES_HOME`, ~250 MB):

```bash
uv venv ~/.hermes/venvs/qoder-sdk --python 3.13
uv pip install --python ~/.hermes/venvs/qoder-sdk/bin/python qoder-agent-sdk
```

Any interpreter that can `import qoder_agent_sdk` works; point `QODER_BRIDGE_PYTHON` at it
and skip the venv. `qodercli` must be installed and on PATH (or `QODER_BRIDGE_CLI`) — the
SDK drives that binary rather than talking to Qoder's API itself.

## Use

Pick **Qoder** in `hermes auth` (or the Desktop Keys tab) and paste your Qoder PAT as the
API key; it comes from <https://qoder.com/account/integrations>. The profile declares
`QODER_PERSONAL_ACCESS_TOKEN`, so an environment variable works too. Then:

```bash
hermes chat --provider qoder -m efficient
```

The bridge starts on demand the first time the provider is used, and stays up as a detached
loopback process. `bridge.py` never stores the key: it forwards the bearer token it received
into the SDK call for that request.

## Knobs

All optional, read by the bridge process (not by Hermes).

| Variable | Default | Meaning |
|---|---|---|
| `QODER_BRIDGE_HOST` / `QODER_BRIDGE_PORT` | `127.0.0.1` / `8713` | bind address |
| `QODER_BASE_URL` | `http://127.0.0.1:8713/v1` | where Hermes sends requests |
| `QODER_BRIDGE_PYTHON` | auto-detected | interpreter with the SDK installed |
| `QODER_BRIDGE_CLI` | on PATH | path to `qodercli` |
| `QODER_BRIDGE_CWD` | `$HOME` | directory the agent runs in |
| `QODER_BRIDGE_MODEL` | client's model | force one model id for every request |
| `QODER_BRIDGE_MODELS` | empty | extra ids to advertise on `/v1/models` |
| `QODER_BRIDGE_TOOLS` | empty | Qoder built-in tools to expose: empty = none (chat only), `all` = Qoder's defaults, or a comma list |
| `QODER_BRIDGE_PERMISSION_MODE` | CLI default | `default`, `acceptEdits`, `auto`, `bypassPermissions` |
| `QODER_BRIDGE_KEY` | empty | if set, callers must present this instead of a PAT |
| `QODER_BRIDGE_TIMEOUT` | `900` | per-request seconds |
| `QODER_BRIDGE_CONCURRENCY` | `2` | simultaneous SDK runs |
| `QODER_BRIDGE_SESSION_TTL` | `900` | seconds a conversation may reuse one SDK session |
| `QODER_BRIDGE_LOG` | `$HERMES_HOME/logs` | bridge log location |
| `QODER_BRIDGE_VERBOSE` | off | keep the HTTP access log |

## Limits worth knowing

- **Chat only by default.** Qoder runs its own agent tools (file edits, shell) inside its
  service; a chat provider has no business triggering them, so `tools` is empty unless you
  opt in with `QODER_BRIDGE_TOOLS`. Tool calls that do happen inside Qoder are not re-emitted
  to Hermes as `tool_calls` — they are already executed by the time the text arrives.
- **No image input.** Image parts become `[image attached]`, so `supports_vision=False`.
- **Cold start is the slow part.** The first turn spawns the CLI (~10-25 s); follow-up turns
  in the same conversation resume an SDK session and take ~7-10 s.
- **Token counts are reported as zero** when the SDK's result carries no usage.
- **Loopback only.** Non-local `Host` headers and cross-origin `Origin` headers are refused,
  because the process may hold a credential. Run it on another machine only behind your own
  TLS/proxy and `QODER_BRIDGE_KEY`.

## Checks

```bash
curl -s localhost:8713/health          # ok, sdk version, advertised models
curl -s localhost:8713/v1/models       # the picker list
tail -f ~/.hermes/logs/qoder-bridge.log
```

If `hermes chat --provider qoder` says nothing is answering on the port, the plugin's own
diagnosis is in `hermes auth` status output for this provider; it names the missing piece
(SDK not importable, `bridge.py` missing, or the process started but never came up).
