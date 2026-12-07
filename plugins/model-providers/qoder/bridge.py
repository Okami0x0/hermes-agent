#!/usr/bin/env python3
"""OpenAI-compatible shim in front of the Qoder Agent SDK.

Qoder serves models from its own signed endpoints and publishes no OpenAI-compatible
API, while the SDK speaks the agent runtime natively. This bridge converts the two so
any OpenAI client (Hermes included) can use a Qoder account: request in OpenAI shape,
SDK messages out as OpenAI chunks.

Run it directly (``python bridge.py``) or let the Hermes provider plugin start it.
Loopback-only by default; it holds a credential, so it refuses non-local Host/Origin.

Env:
  QODER_PERSONAL_ACCESS_TOKEN  PAT used when the caller sends no bearer token
  QODER_BRIDGE_HOST/PORT       bind address (default 127.0.0.1:8713)
  QODER_BRIDGE_KEY             if set, callers must present it instead of a PAT
  QODER_BRIDGE_MODEL           model id for every request (else the client's, else default)
  QODER_BRIDGE_CLI             path to the qodercli binary
  QODER_BRIDGE_CWD             working directory the agent runs in
  QODER_BRIDGE_PERMISSION_MODE SDK permission mode (default: qodercli's own setting)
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
import json
import os
import queue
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
# Ids that mean "whatever the account defaults to": never sent to the SDK.
PLACEHOLDER_MODELS = frozenset({"", "qoder", "qoder-acp", "default", "auto"})

_loop = asyncio.new_event_loop()
_sessions: "OrderedDict[str, tuple[str, int, float]]" = OrderedDict()  # key -> (session_id, seen_len, ts)
_sessions_lock = threading.Lock()
_slots = threading.BoundedSemaphore(int(os.environ.get("QODER_BRIDGE_CONCURRENCY", "2")))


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


def _build_options(prompt_model: str, system: str | None, resume: str | None, auth):
    kwargs: dict = {"auth": auth, "cwd": CWD, "include_partial_messages": True}
    if resume:
        kwargs["resume"] = resume
    if system and not resume:
        kwargs["system_prompt"] = system
    if prompt_model not in PLACEHOLDER_MODELS:
        kwargs["model"] = prompt_model
    if CLI_PATH:
        kwargs["cli_path"] = CLI_PATH
    if PERMISSION_MODE:
        kwargs["permission_mode"] = PERMISSION_MODE
    if TOOL_LIST is not None:
        kwargs["tools"] = list(TOOL_LIST)
    return sdk.QoderAgentOptions(**kwargs)


def _auth_for(token: str):
    return sdk.access_token(token) if token else sdk.access_token_from_env()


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
        options = _build_options(model, _system_prompt(messages), resume, _auth_for(token))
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
    return (name.split("/", 1)[1] if name.startswith("qoder/") else name) or DEFAULT_MODEL


def _model_ids() -> list[str]:
    extra = [m for m in os.environ.get("QODER_BRIDGE_MODELS", "").replace(" ", "").split(",") if m]
    return list(dict.fromkeys([DEFAULT_MODEL] + extra))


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
        if self.path.rstrip("/") in ("/health", "/v1/health"):
            self._send(200, {"ok": True, "sdk": getattr(sdk, "__version__", "?"),
                             "models": _model_ids(), "pid": os.getpid()})
        elif self.path.rstrip("/") == "/v1/models":
            self._send(200, {"object": "list", "data": [
                {"id": m, "object": "model", "created": int(time.time()), "owned_by": "qoder"} for m in _model_ids()]})
        else:
            self._send(404, {"error": {"message": f"unknown path {self.path}"}})

    def do_POST(self) -> None:
        if self._refused():
            return
        if self.path.rstrip("/") != "/v1/chat/completions":
            self._send(404, {"error": {"message": f"unknown path {self.path}"}})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError) as exc:
            self._send(400, {"error": {"message": f"invalid JSON body: {exc}"}})
            return
        provided, api_key = self._bearer()
        if BRIDGE_KEY and provided != BRIDGE_KEY and api_key != BRIDGE_KEY:
            self._send(401, {"error": {"message": "missing or wrong bridge key", "type": "authentication_error"}})
            return
        token = "" if BRIDGE_KEY else provided
        if not token and not os.environ.get("QODER_PERSONAL_ACCESS_TOKEN"):
            self._send(401, {"error": {"message": "no Qoder credential: send the PAT as a bearer token or set "
                                                  "QODER_PERSONAL_ACCESS_TOKEN for this bridge",
                                       "type": "authentication_error"}})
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
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"qoder-bridge listening on http://{HOST}:{PORT}/v1 (sdk {getattr(sdk, '__version__', '?')}, "
          f"cwd {CWD}, pid {os.getpid()})", file=sys.stderr, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
