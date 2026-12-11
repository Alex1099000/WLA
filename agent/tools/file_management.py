"""Workspace file management tools for the layout agent."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

from tools.base import (
    BaseDeclarativeTool,
    BaseToolInvocation,
    ToolParamsModel,
    ToolResult,
    make_tool_schema,
    validate_tool_params,
)

DEFAULT_WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
WALL_CANDIDATES_PATH = "wall_candidates.json"
SESSION_LOG_PATH = "session_log.md"
ALLOWED_DOC_PATHS = {
    "docs/overview.md",
    "docs/probing_layout_tools.md",
    "docs/scene_exploration_tools.md",
    "docs/file_management_tools.md",
}


def workspace_root() -> Path:
    override = os.environ.get("LAYOUT_AGENT_WORKSPACE_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return DEFAULT_WORKSPACE_ROOT


def _normalize_agent_path(path: str) -> str:
    """Normalize the short virtual paths that the agent is allowed to use."""

    raw = (path or "").strip().replace("\\", "/")
    if not raw:
        raise ValueError("path must not be empty")
    if raw.startswith("/") or any(part in {"", ".", ".."} for part in raw.split("/")):
        raise ValueError("path must be a short workspace path such as 'wall_candidates.json' or 'docs/overview.md'")
    return raw


def _resolve_read_path(path: str) -> Path:
    """Resolve an agent-readable short path to a concrete workspace file."""

    raw = _normalize_agent_path(path)
    if raw not in {WALL_CANDIDATES_PATH, SESSION_LOG_PATH} | ALLOWED_DOC_PATHS:
        raise ValueError(
            "read_file can only read 'wall_candidates.json', 'session_log.md', "
            "'docs/overview.md', 'docs/probing_layout_tools.md', "
            "'docs/scene_exploration_tools.md', or 'docs/file_management_tools.md'"
        )
    root = workspace_root()
    resolved = (root / raw).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError("path escapes the workspace") from exc
    return resolved


def _format_numbered_lines(text: str, *, offset: int | None, limit: int | None) -> str:
    lines = text.splitlines()
    start_line = offset or 1
    if start_line < 1:
        raise ValueError("offset must be >= 1")
    if limit is not None and limit < 1:
        raise ValueError("limit must be >= 1")
    if not lines:
        if start_line > 1:
            raise ValueError("offset exceeds file length")
        return ""
    if start_line > len(lines):
        raise ValueError("offset exceeds file length")
    start = start_line - 1
    end = len(lines) if limit is None else min(len(lines), start + limit)
    return "\n".join(f"L{idx}: {lines[idx - 1]}" for idx in range(start + 1, end + 1))


class ReadFileParams(ToolParamsModel):
    """Parameters for read_file."""

    path: str
    offset: int | None = None
    limit: int | None = None

class ReadFileInvocation(BaseToolInvocation[ReadFileParams, str]):
    """Invocation for reading a workspace file."""

    def get_description(self) -> str:
        return f"Read workspace file {self.params.path!r}"

    async def execute(self) -> ToolResult:
        try:
            path = _resolve_read_path(self.params.path)
            text = await asyncio.to_thread(path.read_text, encoding="utf-8")
            return ToolResult(
                output=_format_numbered_lines(text, offset=self.params.offset, limit=self.params.limit)
            )
        except FileNotFoundError:
            return ToolResult(error=f"File {self.params.path!r} not found")
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            return ToolResult(error=str(exc))
        except Exception as exc:
            return ToolResult(error=f"Error reading file: {exc}")

class ReadFileTool(BaseDeclarativeTool):
    """Declarative tool for reading workspace files."""

    def __init__(self) -> None:
        schema = make_tool_schema(
            name="read_file",
            description=(
                "Read an allowed short workspace path with 1-indexed line numbers. "
                "Allowed paths are 'wall_candidates.json', 'session_log.md', "
                "'docs/overview.md', 'docs/probing_layout_tools.md', "
                "'docs/scene_exploration_tools.md', and 'docs/file_management_tools.md'."
            ),
            parameters={
                "path": {
                    "type": "string",
                    "description": "Allowed short path: 'wall_candidates.json', 'session_log.md', or one of the four documented docs/*.md files.",
                },
                "offset": {"type": "integer", "description": "Optional 1-indexed first line."},
                "limit": {"type": "integer", "description": "Optional maximum number of lines."},
            },
            required=["path"],
        )
        super().__init__("read_file", schema)

    async def build(self, params: dict[str, Any]) -> ReadFileInvocation:
        return ReadFileInvocation(validate_tool_params(ReadFileParams, params))

