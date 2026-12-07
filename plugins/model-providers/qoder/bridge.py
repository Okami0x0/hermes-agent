#!/usr/bin/env python3
"""OpenAI-compatible shim in front of the Qoder Agent SDK.

Qoder serves models from its own signed endpoints and publishes no OpenAI-compatible
API, while the SDK speaks the agent runtime natively. This bridge converts the two so
any OpenAI client (Hermes included) can use a Qoder account: request in OpenAI shape,
SDK messages out as OpenAI chunks.

Run it directly (``python bridge.py``) or let the Hermes provider plugin start it.
Loopback-only by default; it holds a credential, so it refuses non-local Host/Origin.

The model list is not hardcoded: Qoder's own catalog is fetched through the SDK and cached,
because which models an account may use is an account state, not a constant. A quota-exhausted
account legitimately has exactly one enabled model, and the paid ones reappear by themselves.

Env:
  QODER_PERSONAL_ACCESS_TOKEN  PAT used when the caller sends no bearer token
  QODER_BRIDGE_HOST/PORT       bind address (default 127.0.0.1:8713)
  QODER_BRIDGE_KEY             if set, callers must present it instead of a PAT
  QODER_BRIDGE_MODEL           pin one model id for every request (else the client's, else default)
  QODER_BRIDGE_MODELS          extra ids to advertise on top of the live catalog
  QODER_BRIDGE_MODELS_ALL      1 also lists catalog models Qoder has disabled for this account
  QODER_BRIDGE_CATALOG_TTL     seconds before the catalog is re-fetched (default 900)
  QODER_BRIDGE_CLI             path to the qodercli binary
  QODER_BRIDGE_CWD             working directory the agent runs in
  QODER_BRIDGE_PERMISSION_MODE SDK permission mode (default: qodercli's own setting)
  QODER_BRIDGE_EFFORT          reasoning effort when the client sends none (see /v1/modes)
  QODER_BRIDGE_THINKING        --thinking mode (auto, adaptive, enabled, disabled)
  QODER_BRIDGE_CONTEXT_WINDOW  --context-window size for models that offer one
  QODER_BRIDGE_PLAN_MODE       1 starts sessions in Qoder's plan mode
  QODER_BRIDGE_TOOLS           Qoder built-in tools to expose: empty (default) disables them for
                               a chat-only bridge, "all" restores Qoder's defaults, or a comma list
  QODER_BRIDGE_TIMEOUT         per-request seconds (default 900)
  QODER_BRIDGE_CONCURRENCY     simultaneous agent runs (default 2)
  QODER_BRIDGE_SESSION_TTL     seconds a conversation may reuse an SDK session (default 900)
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import os
import queue
import re
import sys
import threading
import time
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    import qoder_agent_sdk as sdk
except ImportError:  # pragma: no cover - deployment reads this line verbatim
    sys.exit("qoder-agent-sdk is required: uv pip install --python <this interpreter> qoder-agent-sdk")

HOST = os.environ.get("QODER_BRIDGE_HOST", "127.0.0.1")
PORT = int(os.environ.get("QODER_BRIDGE_PORT", "8713"))
BRIDGE_KEY = os.environ.get("QODER_BRIDGE_KEY", "").strip()
MODEL_OVERRIDE = os.environ.get("QODER_BRIDGE_MODEL", "").strip()
CLI_PATH = os.environ.get("QODER_BRIDGE_CLI", "").strip()
CWD = os.environ.get("QODER_BRIDGE_CWD", "").strip() or os.getcwd()
PERMISSION_MODE = os.environ.get("QODER_BRIDGE_PERMISSION_MODE", "").strip()
TOOLS = os.environ.get("QODER_BRIDGE_TOOLS", "").replace(" ", "")
# Qoder runs an agent with its own file/shell tools; a chat bridge should not hand those out
# by default, so an empty value means "no tools" and only "all" restores Qoder's defaults.
TOOL_LIST = None if TOOLS.lower() == "all" else [t for t in TOOLS.split(",") if t]
TIMEOUT = float(os.environ.get("QODER_BRIDGE_TIMEOUT", "900"))
SESSION_TTL = float(os.environ.get("QODER_BRIDGE_SESSION_TTL", "900"))
DEFAULT_MODEL = "efficient"
# Ids that mean "whatever the account defaults to": never sent to the SDK unless the live
# catalog proves the account really has one by that name ("auto" is both a placeholder and a model).
PLACEHOLDER_MODELS = frozenset({"", "qoder", "qoder-acp", "default", "auto"})
CATALOG_TTL = float(os.environ.get("QODER_BRIDGE_CATALOG_TTL", "900"))
CATALOG_WAIT = float(os.environ.get("QODER_BRIDGE_CATALOG_WAIT", "120"))
LIST_DISABLED = os.environ.get("QODER_BRIDGE_MODELS_ALL", "")[:1].lower() in ("1", "y", "t")
EXTRA_MODELS = [m for m in os.environ.get("QODER_BRIDGE_MODELS", "").replace(" ", "").split(",") if m]
EFFORT_DEFAULT = os.environ.get("QODER_BRIDGE_EFFORT", "").strip().lower()
THINKING_MODE = os.environ.get("QODER_BRIDGE_THINKING", "").strip().lower()
CONTEXT_WINDOW = os.environ.get("QODER_BRIDGE_CONTEXT_WINDOW", "").strip()
PLAN_MODE = os.environ.get("QODER_BRIDGE_PLAN_MODE", "")[:1].lower() in ("1", "y", "t")
# Hermes' effort ladder is wider than Qoder's vocabulary; only these need renaming on the way
# through. Everything else arrives already spelled the way qodercli spells it.
_EFFORT_RENAME = {"none": "off", "minimal": "low", "ultra": "ultracode"}
# The daemon-backed SDK session accepts exactly these; plan and dontAsk raise on that route.
_PERMISSION_MODES = ("default", "acceptEdits", "auto", "bypassPermissions")
_THINKING_MODES = ("auto", "adaptive", "enabled", "disabled")

_loop = asyncio.new_event_loop()
_sessions: "OrderedDict[str, tuple[str, int, float]]" = OrderedDict()  # key -> (session_id, seen_len, ts)
_sessions_lock = threading.Lock()
_slots = threading.BoundedSemaphore(int(os.environ.get("QODER_BRIDGE_CONCURRENCY", "2")))
_catalog_lock = threading.Lock()
_catalog: dict = {"at": 0.0, "busy": False, "error": "", "models": [], "efforts": [], "quota": {}}
_catalog_done = threading.Event()
_catalog_done.set()
_warned: set = set()


def _warn_once(key: str, message: str) -> None:
    """One line per distinct problem: the log is the only place a client can see a substitution."""
    if key in _warned:
        return
    _warned.add(key)
    sys.stderr.write(f"bridge: {message}\n")
    sys.stderr.flush()


def _content_to_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text":
            parts.append(str(block.get("text") or ""))
        elif kind in ("image_url", "image"):
            parts.append("[image attached]")
        elif kind == "tool_result":
            parts.append(_content_to_text(block.get("content")))
    return "\n".join(p for p in parts if p)


def _transcript(messages: list[dict]) -> str:
    """OpenAI messages rendered for a single agent prompt; Qoder sessions keep their own state."""
    lines = []
    for msg in messages:
        role = str(msg.get("role") or "user")
        text = _content_to_text(msg.get("content"))
        if role in ("system", "developer"):
            lines.append(f"# Instructions\n{text}")
        elif role == "assistant":
            calls = "".join(
                f"\n(called {c.get('function', {}).get('name')} with {c.get('function', {}).get('arguments')})"
                for c in msg.get("tool_calls") or [])
            if text or calls:
                lines.append(f"# Assistant\n{text}{calls}")
        elif role == "tool":
            lines.append(f"# Tool result ({msg.get('name') or msg.get('tool_call_id')})\n{text}")
        else:
            lines.append(f"# User\n{text}")
    return "\n\n".join(lines)


def _system_prompt(messages: list[dict]) -> str | None:
    text = "\n\n".join(
        _content_to_text(m.get("content")) for m in messages if m.get("role") in ("system", "developer"))
    return text.strip() or None


def _conversation_key(messages: list[dict], model: str) -> str:
    """Stable id for one conversation: the leading user turn plus the model and instructions."""
    first_user = next((_content_to_text(m.get("content")) for m in messages if m.get("role") == "user"), "")
    head = first_user[:400] + "\0" + model + "\0" + (_system_prompt(messages) or "")[:400]
    return hashlib.sha256(head.encode("utf-8", "replace")).hexdigest()[:32]


def _session_for(key: str, messages: list[dict]) -> tuple[str | None, int]:
    """``(session_id to resume, how many leading messages that session already knows)``."""
    with _sessions_lock:
        entry = _sessions.get(key)
        if not entry:
            return None, 0
        session_id, seen_len, stamp = entry
        if time.time() - stamp > SESSION_TTL or seen_len > len(messages):
            del _sessions[key]
            return None, 0
        return session_id, seen_len


def _remember(key: str, session_id: str | None, seen_len: int) -> None:
    if not session_id:
        return
    with _sessions_lock:
        _sessions[key] = (session_id, seen_len, time.time())
        _sessions.move_to_end(key)
        while len(_sessions) > 64:
            _sessions.popitem(last=False)


def _build_options(prompt_model: str, system: str | None, resume: str | None, auth,
                   flags: dict[str, str] | None = None, permission_mode: str = ""):
    kwargs: dict = {"auth": auth, "cwd": CWD, "include_partial_messages": True}
    if resume:
        kwargs["resume"] = resume
    if system and not resume:
        kwargs["system_prompt"] = system
    if prompt_model not in PLACEHOLDER_MODELS:
        kwargs["model"] = prompt_model
    if CLI_PATH:
        kwargs["cli_path"] = CLI_PATH
    mode = permission_mode or PERMISSION_MODE
    if mode:
        kwargs["permission_mode"] = mode
    if TOOL_LIST is not None:
        kwargs["tools"] = list(TOOL_LIST)
    if PLAN_MODE:
        kwargs["plan_mode"] = True
    extra = dict(flags or {})
    if extra:
        # Qoder's knobs that the SDK exposes only as CLI flags; keys become --<key>.
        kwargs["extra_args"] = extra
    return sdk.QoderAgentOptions(**kwargs)


def _auth_for(token: str):
    return sdk.access_token(token) if token else sdk.access_token_from_env()


async def _call(client, name: str):
    fn = getattr(client, name, None)
    if fn is None:
        return None
    out = fn()
    return await out if inspect.isawaitable(out) else out


def _normalize_model(info: dict) -> dict:
    server = info.get("serverModel") or {}
    return {
        "id": str(info.get("value") or ""),
        "name": str(info.get("displayName") or info.get("value") or ""),
        "enabled": bool(info.get("isEnabled")),
        "free": bool(info.get("isFree")),
        "reasoning": bool(info.get("isReasoning")),
        "new": bool(info.get("isNew")),
        "price_factor": info.get("priceFactor"),
        "efforts": [str(e) for e in info.get("efforts") or []],
        "default_effort": info.get("defaultEffort"),
        # A model that supports disabled thinking takes --reasoning-effort off without listing
        # "off" among its effort levels.
        "supports_disabled": bool(info.get("supportsDisabled")),
        "context_windows": list(info.get("availableContextWindows") or []),
        "status": str(server.get("status") or ""),
    }


async def _fetch_catalog(token: str) -> dict:
    """One short SDK session's worth of account truth: models, their knobs, and the quota behind them."""
    client = sdk.QoderSDKClient(options=_build_options(DEFAULT_MODEL, None, None, _auth_for(token)))
    try:
        await client.connect()
        models = [_normalize_model(m) for m in (await client.get_available_models()) or []]
        models = [m for m in models if m["id"]]
        efforts: list[str] = []
        info = await _call(client, "get_server_info") or {}
        for cmd in info.get("commands") or []:
            # The /effort command's argument hint is the account's live effort vocabulary.
            if cmd.get("name") == "effort":
                for group in re.findall(r"\[([^\]]*)\]", str(cmd.get("argumentHint") or "")):
                    efforts += [t.strip().lower() for t in group.split("|")
                                if t.strip() and not t.strip().startswith("-")]
        usage = await _call(client, "get_usage_info") or {}
        quota = {
            "type": usage.get("userType"),
            "exceeded": bool(usage.get("isQuotaExceeded")),
            "percent_used": usage.get("totalUsagePercentage"),
            "plan": _quota_pair(usage.get("userQuota")),
            "add_on": _quota_pair(usage.get("addOnQuota")),
        }
    finally:
        with contextlib.suppress(Exception):
            await client.disconnect()
    return {"models": models, "efforts": sorted(set(efforts)), "quota": quota}


def _quota_pair(block: dict | None) -> dict:
    block = block or {}
    return {k: block.get(k) for k in ("total", "used", "remaining", "unit")}


def _catalog_view() -> dict:
    with _catalog_lock:
        at = _catalog["at"]
        return {"fetched_at": at, "age_seconds": round(time.time() - at, 1) if at else None,
                "busy": _catalog["busy"], "error": _catalog["error"], "models": list(_catalog["models"]),
                "efforts": list(_catalog["efforts"]), "quota": dict(_catalog["quota"])}


def _advertise_ids() -> list[str]:
    with _catalog_lock:
        ids = [m["id"] for m in _catalog["models"] if LIST_DISABLED or m["enabled"]]
    # The default leads so a picker left on the first entry stays on the model that always works.
    return list(dict.fromkeys([DEFAULT_MODEL] + ids + EXTRA_MODELS))


def _refresh_catalog(token: str = "", *, force: bool = False, wait: bool = False) -> None:
    """Refill the cache off the request path; a caller never waits for Qoder's account round-trips."""
    with _catalog_lock:
        if _catalog["busy"]:
            if wait:
                _catalog_done.wait(CATALOG_WAIT + 5)
            return
        if not force and time.time() - _catalog["at"] < CATALOG_TTL:
            return
        _catalog["busy"] = True
        _catalog_done.clear()

    def run() -> None:
        try:
            future = asyncio.run_coroutine_threadsafe(_fetch_catalog(token), _loop)
            try:
                data = future.result(CATALOG_WAIT)
            except TimeoutError:
                future.cancel()  # do not leave a half-open SDK session behind
                raise
            with _catalog_lock:
                _catalog.update(data, at=time.time(), error="", busy=False)
            enabled = len([m for m in data["models"] if m["enabled"]])
            note = " (quota exceeded)" if data["quota"].get("exceeded") else ""
            sys.stderr.write(f"bridge: catalog {len(data['models'])} models, {enabled} enabled{note}\n")
        except Exception as exc:
            with _catalog_lock:
                # Backdate so a failed fetch retries shortly instead of poisoning the cache for a TTL.
                _catalog.update(at=time.time() - CATALOG_TTL + 20, busy=False,
                                error=f"{type(exc).__name__}: {str(exc)[:200]}")
            sys.stderr.write(f"bridge: catalog fetch failed: {type(exc).__name__}: {str(exc)[:200]}\n")
        finally:
            _catalog_done.set()
            sys.stderr.flush()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    if wait:
        thread.join(CATALOG_WAIT + 5)


def _kick_catalog(token: str) -> None:
    """Refresh only when there is a credential to refresh with, else the cache would fill with errors."""
    if token or os.environ.get("QODER_PERSONAL_ACCESS_TOKEN"):
        _refresh_catalog(token)


def _modes() -> dict:
    """What can be turned besides the model: Qoder's effort ladder plus the session-level knobs."""
    view = _catalog_view()
    return {
        "effort": view["efforts"] or ["low", "medium", "high", "xhigh", "max", "off"],
        "permission_mode": list(_PERMISSION_MODES),
        "thinking": list(_THINKING_MODES),
        "context_window": sorted({w for m in view["models"] for w in m["context_windows"]}),
        "plan_mode": [False, True],
        "per_model": {m["id"]: {"efforts": m["efforts"], "default_effort": m["default_effort"],
                                "context_windows": m["context_windows"], "enabled": m["enabled"]}
                      for m in view["models"]},
        "quota": view["quota"],
    }


async def _pump(out: queue.Queue, prompt: str, options, budget: float) -> None:
    """Stream one SDK run into ``out`` as OpenAI-shaped events, under a hard deadline."""
    deadline = time.monotonic() + budget
    try:
        agen = sdk.query(prompt=prompt, options=options).__aiter__()
        while True:
            try:
                msg = await asyncio.wait_for(agen.__anext__(), timeout=max(1.0, deadline - time.monotonic()))
            except StopAsyncIteration:
                break
            except asyncio.TimeoutError:
                out.put(("error", f"qoder produced no output for {budget:.0f}s"))
                return
            if isinstance(msg, sdk.StreamEvent):
                ev = msg.event or {}
                # Qoder relays Anthropic-shaped raw events: {"type": "content_block_delta",
                # "index": 0, "delta": {"type": "text_delta", "text": ...}}.
                if ev.get("type") == "content_block_delta":
                    part = ev.get("delta") or {}
                    if part.get("type") == "text_delta" and part.get("text"):
                        out.put(("delta", {"content": part["text"]}))
                    elif part.get("type") == "thinking_delta" and part.get("thinking"):
                        out.put(("delta", {"reasoning_content": part["thinking"]}))
            elif isinstance(msg, sdk.AssistantMessage):
                # ToolUseBlocks here are Qoder's OWN tools, already executed inside its agent
                # loop; they must not be re-emitted as OpenAI tool_calls for the client to run.
                continue
            elif isinstance(msg, sdk.ResultMessage):
                out.put(("result", {"session_id": msg.session_id, "usage": msg.usage or {},
                                    "is_error": bool(msg.is_error), "errors": msg.errors or [],
                                    "result": msg.result, "stop_reason": msg.stop_reason,
                                    "num_turns": msg.num_turns}))
    except Exception as exc:  # surfaced as an HTTP error, never a half-open stream
        out.put(("error", f"{type(exc).__name__}: {str(exc)[:400]}"))


def _run_completion(body: dict, token: str, sink: queue.Queue, stream: bool) -> None:
    """Translate one SDK run into ``sink``, which the HTTP thread drains.

    ``pump`` is filled by the event loop with SDK messages; ``sink`` carries
    already-shaped HTTP payloads, so the two producers never share a queue.
    """
    with _slots:
        messages = body.get("messages") or []
        model = MODEL_OVERRIDE or _model_name(body.get("model"))
        key = _conversation_key(messages, model)
        resume, seen_len = _session_for(key, messages)
        tail = messages[seen_len:] if resume else messages
        prompt = _transcript(tail or messages)
        flags, permission_mode = _request_flags(body, model)
        options = _build_options(model, _system_prompt(messages), resume, _auth_for(token),
                                 flags, permission_mode)
        pump: queue.Queue = queue.Queue()
        future = asyncio.run_coroutine_threadsafe(_pump(pump, prompt, options, TIMEOUT), _loop)
        text: list[str] = []
        reasoning: list[str] = []
        usage: dict = {}
        try:
            while True:
                try:
                    kind, payload = pump.get(timeout=TIMEOUT + 15)
                except queue.Empty:
                    future.cancel()
                    sink.put(("error", f"qoder bridge timed out after {TIMEOUT + 15:.0f}s"))
                    return
                if kind == "delta":
                    if "reasoning_content" in payload:
                        reasoning.append(payload["reasoning_content"])
                    else:
                        text.append(payload["content"])
                    if stream:
                        sink.put(("sse", payload))
                elif kind == "result":
                    usage = payload.get("usage") or {}
                    _remember(key, payload.get("session_id"), len(messages) + 1)
                    if payload.get("is_error"):
                        sink.put(("error", "; ".join(str(e) for e in payload.get("errors") or [])
                                  or "qoder reported an error"))
                        return
                    final = str(payload.get("result") or "")
                    if final and not text:
                        # A run can finish without visible deltas; its final text still has to
                        # reach the client or the reply looks empty.
                        text.append(final)
                        if stream:
                            sink.put(("sse", {"content": final}))
                    break
                elif kind == "error":
                    sink.put(("error", payload))
                    return
        except Exception as exc:
            sink.put(("error", f"{type(exc).__name__}: {str(exc)[:300]}"))
            return
        if stream:
            sink.put(("final", {"finish_reason": "stop", "usage": usage}))
        else:
            sink.put(("json", _completion_object("".join(text), "".join(reasoning), "stop", model, usage)))


def _completion_object(text, reasoning, finish, model, usage) -> dict:
    message: dict = {"role": "assistant", "content": text or None}
    if reasoning:
        message["reasoning_content"] = reasoning
    return {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion", "created": int(time.time()),
            "model": model, "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": _usage(usage)}


def _usage(usage: dict) -> dict:
    return {"prompt_tokens": int(usage.get("input_tokens") or 0),
            "completion_tokens": int(usage.get("output_tokens") or 0),
            "total_tokens": int(usage.get("input_tokens") or 0) + int(usage.get("output_tokens") or 0)}


def _model_name(raw) -> str:
    name = str(raw or "").strip()
    name = name.split("/", 1)[1] if name.startswith("qoder/") else name
    if not name:
        return DEFAULT_MODEL
    with _catalog_lock:
        hit = next((m for m in _catalog["models"]
                    if name.lower() in (m["id"].lower(), m["name"].lower())), None)
    if hit:
        if not hit["enabled"]:
            _warn_once(f"disabled:{hit['id']}", f"model {hit['id']} is disabled for this Qoder account")
        return hit["id"]
    return DEFAULT_MODEL if name.lower() in PLACEHOLDER_MODELS else name


def _model_record(model: str) -> dict | None:
    """The catalog's entry for *model*, or None while the catalog is unknown."""
    with _catalog_lock:
        return next((m for m in _catalog["models"] if m["id"] == model), None)


def _request_flags(body: dict, model: str) -> tuple[dict[str, str], str]:
    """CLI flags for one request: the bridge's env defaults, then the client's per-request overrides.

    An override rides in ``extra_body.qoder`` (or a top-level ``qoder`` object) so that a client
    which knows about Qoder's knobs can use them without Hermes-core learning anything new.
    """
    extra = body.get("extra_body") if isinstance(body.get("extra_body"), dict) else {}
    override = body.get("qoder") if isinstance(body.get("qoder"), dict) else extra.get("qoder")
    override = override if isinstance(override, dict) else {}
    flags: dict[str, str] = {}
    if THINKING_MODE:
        flags["thinking"] = THINKING_MODE
    if CONTEXT_WINDOW:
        flags["context-window"] = CONTEXT_WINDOW
    effort = str(override.get("effort") or body.get("reasoning_effort")
                 or extra.get("reasoning_effort") or EFFORT_DEFAULT).strip().lower()
    if effort:
        effort = _EFFORT_RENAME.get(effort, effort)
        record = _model_record(model)
        levels = None if record is None else list(record["efforts"])
        if levels is None or effort in levels or (effort == "off" and record["supports_disabled"]):
            flags["reasoning-effort"] = effort
        else:
            # Non-reasoning models (and levels past a model's ladder) keep the server default
            # rather than a flag qodercli would reject and lose the whole turn over.
            _warn_once(f"effort:{model}:{effort}", f"model {model} does not take effort {effort}; omitted")
    thinking = str(override.get("thinking") or "").strip().lower()
    if thinking in _THINKING_MODES:
        flags["thinking"] = thinking
    window = str(override.get("context_window") or "").strip()
    if window.isdigit():
        flags["context-window"] = window
    return flags, str(override.get("permission_mode") or "").strip()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "qoder-bridge/1.0"

    def log_message(self, fmt, *args):  # quiet by default; QODER_BRIDGE_VERBOSE=1 keeps the access log
        if os.environ.get("QODER_BRIDGE_VERBOSE"):
            sys.stderr.write("bridge: %s\n" % (fmt % args))

    def _refused(self) -> bool:
        """Loopback guard: DNS rebinding and drive-by browser calls both fail here."""
        host = (self.headers.get("Host") or "").split(":")[0]
        if host not in ("127.0.0.1", "localhost", "[::1]", ""):
            self._send(425, {"error": {"message": "non-local Host"}})
            return True
        origin = self.headers.get("Origin") or ""
        if origin and not origin.startswith(("http://127.0.0.1", "http://localhost")):
            self._send(403, {"error": {"message": "cross-origin request refused"}})
            return True
        return False

    def _bearer(self) -> tuple[str, str]:
        header = self.headers.get("Authorization") or ""
        token = header[7:].strip() if header.lower().startswith("bearer ") else ""
        return (token, "" if token else (self.headers.get("X-API-Key") or "").strip())

    def _auth(self, *, credential: bool = False) -> tuple[bool, str]:
        """``(allowed, PAT)``. With *credential*, also require something to reach Qoder with."""
        provided, api_key = self._bearer()
        if BRIDGE_KEY and provided != BRIDGE_KEY and api_key != BRIDGE_KEY:
            self._send(401, {"error": {"message": "missing or wrong bridge key", "type": "authentication_error"}})
            return False, ""
        token = "" if BRIDGE_KEY else provided
        if credential and not token and not os.environ.get("QODER_PERSONAL_ACCESS_TOKEN"):
            self._send(401, {"error": {"message": "no Qoder credential: send the PAT as a bearer token or set "
                                                  "QODER_PERSONAL_ACCESS_TOKEN for this bridge",
                                       "type": "authentication_error"}})
            return False, ""
        return True, token

    def _send(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self._refused():
            return
        ok, token = self._auth()
        if not ok:
            return
        path = self.path.split("?", 1)[0].rstrip("/")
        if path in ("/health", "/v1/health"):
            _kick_catalog(token)
            self._send(200, {"ok": True, "sdk": getattr(sdk, "__version__", "?"),
                             "models": _advertise_ids(), "catalog": _catalog_view()["error"],
                             "pid": os.getpid()})
        elif path == "/v1/models":
            # Answer from the cache so the health probe never waits on Qoder; the kick fills it in
            # for the next call, which is the one a model picker re-reads.
            _kick_catalog(token)
            self._send(200, {"object": "list", "data": [
                {"id": m, "object": "model", "created": int(time.time()), "owned_by": "qoder"}
                for m in _advertise_ids()]})
        elif path in ("/v1/models/detail", "/v1/catalog"):
            _kick_catalog(token)
            self._send(200, {"object": "qoder.catalog", "ids": _advertise_ids(), **_catalog_view()})
        elif path == "/v1/modes":
            _kick_catalog(token)
            self._send(200, _modes())
        else:
            self._send(404, {"error": {"message": f"unknown path {self.path}"}})

    def do_POST(self) -> None:
        if self._refused():
            return
        path = self.path.split("?", 1)[0].rstrip("/")
        if path in ("/v1/models/refresh", "/v1/refresh"):
            ok, token = self._auth(credential=True)
            if not ok:
                return
            _refresh_catalog(token, force=True, wait=True)
            self._send(200, {"object": "qoder.catalog", "ids": _advertise_ids(), **_catalog_view()})
            return
        if path != "/v1/chat/completions":
            self._send(404, {"error": {"message": f"unknown path {self.path}"}})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError) as exc:
            self._send(400, {"error": {"message": f"invalid JSON body: {exc}"}})
            return
        ok, token = self._auth(credential=True)
        if not ok:
            return
        stream = bool(body.get("stream"))
        relay: queue.Queue = queue.Queue()
        worker = threading.Thread(target=_run_completion, args=(body, token, relay, stream), daemon=True)
        worker.start()
        if not stream:
            self._respond_json(relay)
        else:
            self._respond_sse(relay, _model_name(body.get("model")) or MODEL_OVERRIDE or DEFAULT_MODEL)

    def _respond_json(self, relay: queue.Queue) -> None:
        try:
            while True:
                kind, payload = relay.get(timeout=TIMEOUT + 30)
                if kind == "json":
                    self._send(200, payload)
                    return
                if kind == "error":
                    self._send(502, {"error": {"message": payload, "type": "qoder_bridge_error"}})
                    return
        except queue.Empty:
            self._send(504, {"error": {"message": "bridge timed out"}})

    def _respond_sse(self, relay: queue.Queue, model: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())

        def chunk(delta: dict, finish: str | None = None) -> bytes:
            return ("data: " + json.dumps({"id": completion_id, "object": "chat.completion.chunk",
                                           "created": created, "model": model,
                                           "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
                    + "\n\n").encode()

        try:
            self.wfile.write(chunk({"role": "assistant"}))
            while True:
                kind, payload = relay.get(timeout=TIMEOUT + 30)
                if kind == "sse":
                    self.wfile.write(chunk(payload))
                elif kind == "final":
                    self.wfile.write(chunk({}, "stop"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    return
                elif kind == "error":
                    self.wfile.write(("data: " + json.dumps({"error": {"message": payload}}) + "\n\n").encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    return
        except (BrokenPipeError, ConnectionResetError):
            pass  # client aborted the turn
        except queue.Empty:
            with contextlib.suppress(Exception):
                self.wfile.write(("data: " + json.dumps({"error": {"message": "bridge timed out"}}) + "\n\n").encode())


def main() -> None:
    threading.Thread(target=_loop.run_forever, daemon=True).start()
    _kick_catalog("")
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"qoder-bridge listening on http://{HOST}:{PORT}/v1 (sdk {getattr(sdk, '__version__', '?')}, "
          f"cwd {CWD}, pid {os.getpid()}, default model {DEFAULT_MODEL})", file=sys.stderr, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
