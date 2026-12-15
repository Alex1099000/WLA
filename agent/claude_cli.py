"""Shared Claude Code CLI binary resolution and child-process environment."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
PROXY_ENV_KEYS = ("http_proxy", "https_proxy")
_DOTENV_LOADED = False


class ClaudeBinaryError(RuntimeError):
    pass


def _usable_binary(path: Path) -> str | None:
    path = path.expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    try:
        path = path.resolve()
    except OSError:
        return None
    if path.is_file() and os.access(path, os.X_OK):
        return str(path)
    return None


def resolve_claude_bin(explicit: str | None = None) -> str:
    """Find the Claude Code binary.

    Order: explicit path, CLAUDE_BIN, PATH (`claude`), ~/.local/bin/claude.
    An explicit or CLAUDE_BIN value must be an executable file.
    """
    if explicit:
        found = _usable_binary(Path(explicit))
        if not found:
            raise ClaudeBinaryError(f"claude binary not found or not executable: {explicit}")
        return found
    env_bin = (os.environ.get("CLAUDE_BIN") or "").strip()
    if env_bin:
        found = _usable_binary(Path(env_bin))
        if not found:
            raise ClaudeBinaryError(f"CLAUDE_BIN is set but not an executable: {env_bin}")
        return found
    which = shutil.which("claude")
    if which:
        return which
    fallback = _usable_binary(Path.home() / ".local" / "bin" / "claude")
    if fallback:
        return fallback
    raise ClaudeBinaryError(
        "claude is not on PATH and ~/.local/bin/claude was not found; "
        "set CLAUDE_BIN or pass --claude-bin"
    )


def load_dotenv(path: Path | None = None) -> None:
    """Load KEY=VALUE lines from `.env` without overwriting the current shell."""
    global _DOTENV_LOADED
    env_path = Path(path) if path is not None else REPO_ROOT / ".env"
    _DOTENV_LOADED = True
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


def ensure_dotenv() -> None:
    if not _DOTENV_LOADED:
        load_dotenv()


def claude_env(*, run_root: Path | None = None) -> dict[str, str]:
    ensure_dotenv()
    env = os.environ.copy()
    env.pop("ANTHROPIC_API_KEY", None)
    env.pop("ANTHROPIC_AUTH_TOKEN", None)
    if run_root and env.get("WLA_OPENAI_BACKEND") == "1":
        env["WLA_OPENAI_RUN_ROOT"] = str(run_root)
    return env


def proxy_is_set(name: str) -> bool:
    ensure_dotenv()
    return bool(os.environ.get(name) or os.environ.get(name.upper()))


def proxy_status_line() -> str:
    ensure_dotenv()
    return " ".join(f"{key}={'set' if proxy_is_set(key) else 'unset'}" for key in PROXY_ENV_KEYS)
