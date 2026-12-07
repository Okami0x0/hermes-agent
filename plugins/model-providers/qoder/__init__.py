"""Qoder provider profile: a Qoder account behind a local OpenAI-compatible bridge.

Qoder has no OpenAI-compatible model endpoint — inference runs over its own signed
transport — so a base_url pointing at Qoder's API is not a thing that exists. The Qoder
Agent SDK is the supported way to drive it programmatically, and the SDK requires the
Qoder CLI on the machine it runs on. This plugin keeps Hermes on the ordinary
``chat_completions`` path and converts in between:

    Hermes ── OpenAI HTTP/SSE ──▶ bridge.py ── Qoder Agent SDK ──▶ qodercli ──▶ Qoder

so streaming, multi-turn history and the model picker all work with no Hermes-core
change. The credential is the user's Qoder PAT: paste it as this provider's API key
(``QODER_PERSONAL_ACCESS_TOKEN``) and the bridge forwards it to the SDK per request,
so the token is never stored by the bridge itself.

The picker list is Qoder's live catalog, read through the SDK and cached: which models an
account may use is account state (a quota-exhausted account is left with the free model), so
it is fetched rather than assumed. ``GET /v1/models/detail`` shows every model with its
enabled flag and the quota summary, ``GET /v1/modes`` shows the effort ladder, permission
modes, thinking modes and context windows, and ``POST /v1/models/refresh`` re-fetches now.

Knobs (all optional, read by the bridge process): ``QODER_BRIDGE_*`` — see bridge.py.
Point ``QODER_BASE_URL`` elsewhere to run the bridge on another machine or port.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

_HERE = Path(__file__).resolve().parent
_BRIDGE = _HERE / "bridge.py"
DEFAULT_PORT = int(os.environ.get("QODER_BRIDGE_PORT", "8713"))
DEFAULT_BASE_URL = f"http://127.0.0.1:{DEFAULT_PORT}/v1"
_STARTUP_BUDGET_SECONDS = 8.0
_spawn_failure: str = ""


def _base_url() -> str:
    return (os.environ.get("QODER_BRIDGE_BASE_URL", "") or os.environ.get("QODER_BASE_URL", "")
            or DEFAULT_BASE_URL).rstrip("/")


def _get(url: str, timeout: float) -> Any:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - loopback by default
        return json.loads(response.read().decode("utf-8", "replace"))


def _bridge_alive(url: str) -> bool:
    try:
        return bool(_get(f"{url}/models", 1.5).get("data"))
    except Exception:
        return False


def _hermes_home() -> Path:
    return Path(os.environ.get("HERMES_HOME", "") or os.path.expanduser("~/.hermes"))


def _profile_venv() -> str:
    """The venv this profile owns, under HERMES_HOME: the documented install target."""
    home = _hermes_home()
    for name in ("python", "python.exe"):
        candidate = home / "venvs" / "qoder-sdk" / ("bin" if name == "python" else "Scripts") / name
        if candidate.is_file():
            return str(candidate)
    return ""


def _child_env() -> dict[str, str]:
    """Environment for interpreters we spawn: Hermes exports PYTHONPATH for its own 3.14 tree,
    and leaking it into another interpreter makes it import the wrong (or no) ``qoder_agent_sdk``."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    return env


def _bridge_python() -> str:
    """First interpreter that can import the SDK: override, profile venv, this process, then PATH."""
    candidates = [os.environ.get("QODER_BRIDGE_PYTHON", "")] if os.environ.get("QODER_BRIDGE_PYTHON") else []
    candidates += [_profile_venv(), sys.executable, shutil.which("python3") or "", shutil.which("python") or ""]
    for python in (c for c in candidates if c):
        try:
            done = subprocess.run([python, "-c", "import qoder_agent_sdk"], capture_output=True, timeout=15,
                                  stdin=subprocess.DEVNULL, env=_child_env(), check=False)
            if done.returncode == 0:
                return python
        except (OSError, subprocess.TimeoutExpired):
            continue
    return ""


def _install_hint() -> str:
    venv = _hermes_home() / "venvs" / "qoder-sdk"
    return (f"qoder-agent-sdk is not importable anywhere. One-time install (about 250 MB, stays under "
            f"HERMES_HOME):\n  uv venv {venv} --python 3.13\n"
            f"  uv pip install --python {venv / 'bin' / 'python'} qoder-agent-sdk\n"
            "Or point QODER_BRIDGE_PYTHON at any interpreter that can already import it.")


def ensure_bridge(*, spawn: bool = True) -> str:
    """Make sure the bridge answers on ``_base_url()``; return the error if it cannot."""
    global _spawn_failure
    url = _base_url()
    if _bridge_alive(url):
        return ""
    if not spawn:
        return f"nothing answering on {url}"
    if not _BRIDGE.is_file():
        return f"bridge script missing at {_BRIDGE}"
    python = _bridge_python()
    if not python:
        return _install_hint()
    log_path = Path(os.environ.get("QODER_BRIDGE_LOG", "") or _hermes_home() / "logs") / "qoder-bridge.log"
    cwd = os.environ.get("QODER_BRIDGE_CWD", "").strip() or os.path.expanduser("~")
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("ab", buffering=0) as log:
            kwargs: dict[str, Any] = {"stdout": log, "stderr": log, "stdin": subprocess.DEVNULL, "cwd": cwd,
                                      "env": _child_env()}
            if os.name == "posix":
                kwargs["start_new_session"] = True
            else:  # detach without a console flash on Windows
                kwargs["creationflags"] = getattr(subprocess, "DETACHED_PROCESS", 0)
            subprocess.Popen([python, str(_BRIDGE)], **kwargs)  # noqa: S603 - our own script, fixed argv
    except OSError as exc:
        return f"could not start the bridge: {exc}"
    deadline = time.monotonic() + _STARTUP_BUDGET_SECONDS
    while time.monotonic() < deadline:
        if _bridge_alive(url):
            _spawn_failure = ""
            return ""
        time.sleep(0.25)
    _spawn_failure = f"bridge started but {url} did not come up; see {log_path}"
    return _spawn_failure


class QoderProfile(ProviderProfile):
    """Qoder — OpenAI-compatible shim over the Qoder Agent SDK, on loopback."""

    def create_client(self, **client_kwargs: Any) -> None:
        """Start the bridge if needed, then let core build the standard OpenAI client."""
        failure = ensure_bridge()
        if failure:
            from providers.base import logger  # core logs profile failures without failing the turn
            logger.warning("qoder provider: %s", failure)
        return None

    def fetch_models(
        self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 8.0
    ) -> list[str] | None:
        """Live model list from the bridge (``/v1/models``), else the curated fallback.

        The bridge serves its cache and re-fetches Qoder's catalog in the background, so the
        first call after startup can still show only the default model and the next one shows
        everything the account is entitled to right now. ``POST /v1/models/refresh`` waits.
        """
        try:
            data = _get(f"{(base_url or _base_url()).rstrip('/')}/models", timeout)
            ids = [str(entry.get("id")) for entry in data.get("data", []) if entry.get("id")]
            return ids or None
        except Exception:
            return None

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Qoder's reasoning effort rides the standard ``reasoning_effort`` field.

        Unset stays unset (Qoder's own default per model); the bridge maps the level onto
        ``--reasoning-effort`` and drops one the selected model does not list.
        """
        if not isinstance(reasoning_config, dict):
            return {}, {}
        if reasoning_config.get("enabled") is False:
            return {}, {"reasoning_effort": "none"}
        effort = str(reasoning_config.get("effort") or "").strip().lower()
        return {}, ({"reasoning_effort": effort} if effort else {})

    def setup_status(self, **kwargs: Any) -> dict[str, Any] | None:
        """Bridge health plus whether a credential is reachable, for ``hermes auth``/setup copy."""
        url = _base_url()
        alive = _bridge_alive(url) or not ensure_bridge()
        has_token = bool(os.environ.get("QODER_PERSONAL_ACCESS_TOKEN", "").strip())
        return {"available": alive, "logged_in": alive, "plan": None,
                "detail": (f"bridge on {url}" if alive else ensure_bridge() or f"bridge not running on {url}")
                + ("" if has_token else " (no QODER_PERSONAL_ACCESS_TOKEN in env)"),
                "login_command": "qodercli login"}


qoder = QoderProfile(
    name="qoder",
    aliases=("qoder-acp", "qoder-sdk"),
    api_mode="chat_completions",
    display_name="Qoder",
    description="Qoder account via the Qoder Agent SDK (local OpenAI-compatible bridge)",
    signup_url="https://qoder.com/account/integrations",
    auth_type="api_key",
    base_url=DEFAULT_BASE_URL,
    models_url=f"{DEFAULT_BASE_URL}/models",
    env_vars=("QODER_PERSONAL_ACCESS_TOKEN",),
    supports_streaming=True,
    supports_model_listing=True,
    supports_health_check=True,
    # Images are flattened to text by the bridge, so do not advertise vision here.
    supports_vision=False,
    fallback_models=("efficient",),
    default_aux_model="efficient",
)

register_provider(qoder)
