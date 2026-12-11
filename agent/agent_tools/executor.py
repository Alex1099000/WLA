"""Shared execution layer for agent-facing layout tools."""

from __future__ import annotations

import json
import os
from importlib import import_module
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from tools import BaseDeclarativeTool, ToolResult, ToolRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MESH_PATH = REPO_ROOT / "test_aligned_scenes" / "scene0000_00_aligned.ply"
DEFAULT_WORKSPACE_ROOT = REPO_ROOT
DEFAULT_ARTIFACTS_DIR = REPO_ROOT / "outputs" / "tools_claude"
DEFAULT_PREDICTIONS_PATH = REPO_ROOT / "scene_predictions"
DISABLED_CLAUDE_TOOLS = {"render_wall_density_map"}


@dataclass(frozen=True)
class AgentToolContext:
    """Hidden execution context for local agents and runners."""

    mesh_path: Path = DEFAULT_MESH_PATH
    workspace_root: Path = DEFAULT_WORKSPACE_ROOT
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH
    artifact_prefix: str = "tool"

    @classmethod
    def from_env(cls) -> "AgentToolContext":
        return cls(
            mesh_path=Path(os.environ.get("LAYOUT_AGENT_MESH_PATH", str(DEFAULT_MESH_PATH))).expanduser().resolve(),
            workspace_root=Path(os.environ.get("LAYOUT_AGENT_WORKSPACE_ROOT", str(DEFAULT_WORKSPACE_ROOT))).expanduser().resolve(),
            artifacts_dir=Path(os.environ.get("LAYOUT_AGENT_ARTIFACTS_DIR", str(DEFAULT_ARTIFACTS_DIR))).expanduser().resolve(),
            predictions_path=Path(os.environ.get("LAYOUT_AGENT_PREDICTIONS_PATH", str(DEFAULT_PREDICTIONS_PATH))).expanduser().resolve(),
            artifact_prefix=os.environ.get("LAYOUT_AGENT_ARTIFACT_PREFIX", "tool"),
        )

    @classmethod
    def from_config(cls, config_path: str | Path | None = None) -> "AgentToolContext":
        path = _default_config_path(config_path)
        if not path.is_absolute():
            path = REPO_ROOT / path
        if not path.exists():
            return cls.from_env()
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("tools config must contain a JSON object")
        env_context = cls.from_env()
        return cls(
            mesh_path=_resolve_config_path(payload.get("mesh_path", env_context.mesh_path)),
            workspace_root=_resolve_config_path(payload.get("workspace_root", env_context.workspace_root)),
            artifacts_dir=_resolve_config_path(payload.get("artifacts_dir", env_context.artifacts_dir)),
            predictions_path=_resolve_config_path(payload.get("predictions_path", env_context.predictions_path)),
            artifact_prefix=str(payload.get("artifact_prefix", env_context.artifact_prefix)),
        )

    def artifact_path(self, tool_name: str, arg_name: str, suffix: str) -> Path:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        stem = _safe_stem(f"{tool_name}_{arg_name}")
        index = _next_artifact_index(self.artifacts_dir)
        while True:
            candidate = self.artifacts_dir / f"{index:02d}_{stem}{suffix}"
            if not candidate.exists():
                return candidate
            index += 1


async def execute_agent_tool(
    name: str,
    args: dict[str, Any] | None = None,
    *,
    context: AgentToolContext | None = None,
    registry: ToolRegistry | None = None,
) -> dict[str, Any]:
    """Execute one agent-visible tool with hidden paths/artifacts injected."""

    if name in DISABLED_CLAUDE_TOOLS:
        return {"error": f"Tool {name!r} is disabled for Claude agents."}
    context = context or AgentToolContext.from_config()
    try:
        registry = registry or _build_registry_for_tool(name)
    except Exception as exc:
        return {"error": f"Could not load tool {name!r}: {exc}"}
    with _workspace_env(context.workspace_root):
        normalized = normalize_agent_tool_args(name, args or {}, context)
        invocation = await registry.build_invocation(name, normalized)
        if invocation is None:
            return {"error": f"Unknown tool: {name}"}
        result = await invocation.execute()
    return _tool_result_payload(result)


def normalize_agent_tool_args(name: str, args: dict[str, Any], context: AgentToolContext) -> dict[str, Any]:
    """Inject hidden mesh/workspace/artifact arguments into tool params."""

    normalized = dict(args)
    scene_path_tool_args = {
        "inspect_mesh": "path",
        "render_topdown_view": "mesh_path",
        "render_region_topdown": "mesh_path",
        "render_room_segmentation": "mesh_path",
        "check_object_bboxes": "mesh_path",
        "render_room_view": "mesh_path",
        "find_axis_aligned_wall_candidates": "mesh_path",
        "render_wall_density_map": "mesh_path",
        "score_wall_support": "mesh_path",
        "find_potential_wall": "mesh_path",
    }
    scene_arg = scene_path_tool_args.get(name)
    if scene_arg is not None:
        normalized[scene_arg] = str(context.mesh_path)
    if name in {"render_room_segmentation", "check_object_bboxes"}:
        normalized["predictions_path"] = str(context.predictions_path)

    render_output_args = {
        "render_topdown_view": {"output_path": ".png"},
        "render_region_topdown": {"output_path": ".png"},
        "render_room_segmentation": {"output_path": ".png"},
        "check_object_bboxes": {"output_path": ".png"},
        "render_room_view": {"output_path": ".png"},
        "render_wall_density_map": {"output_path": ".png"},
        "find_axis_aligned_wall_candidates": {"image_path": ".png", "output_path": ".json"},
        "find_potential_wall": {"image_path": ".png", "output_path": ".json"},
    }
    path_args = render_output_args.get(name)
    if path_args is not None:
        candidate_tools_with_images = {"find_axis_aligned_wall_candidates", "find_potential_wall"}
        if name == "find_axis_aligned_wall_candidates" and "output_modality" not in normalized:
            normalized["output_modality"] = "all"
        if name in candidate_tools_with_images and normalized.get("output_modality") in {"image", "all"}:
            pass
        elif name in candidate_tools_with_images and any(arg in normalized for arg in path_args):
            normalized["output_modality"] = "all"
        for arg_name, suffix in path_args.items():
            if name in candidate_tools_with_images and arg_name == "image_path":
                if normalized.get("output_modality") not in {"image", "all"}:
                    continue
            normalized[arg_name] = str(context.artifact_path(name, arg_name, suffix))

    return normalized


def _tool_result_payload(result: ToolResult) -> dict[str, Any]:
    if result.error:
        return {"error": result.error}
    return {"result": result.output, "artifacts": _extract_artifact_paths(result.output)}


def _extract_artifact_paths(output: Any) -> list[str]:
    if not isinstance(output, dict):
        return []
    candidates: list[Any] = [output.get("output_path"), output.get("path"), output.get("json_path")]
    image = output.get("image")
    if isinstance(image, dict):
        candidates.extend([image.get("path"), image.get("output_path")])
    paths: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if not isinstance(candidate, str) or not candidate:
            continue
        raw_path = Path(candidate).expanduser()
        # Some tools return virtual workspace paths like "wall_candidates.json".
        # They are useful in the result but are not artifact files under cwd.
        if not raw_path.is_absolute() and raw_path.parent == Path("."):
            continue
        path = str(raw_path.resolve())
        if path not in seen:
            seen.add(path)
            paths.append(path)
    return paths


def _safe_stem(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in value.strip())
    cleaned = "_".join(part for part in cleaned.split("_") if part)
    return cleaned or "artifact"


def _build_registry_for_tool(name: str) -> ToolRegistry:
    tool = _build_tool(name)
    return ToolRegistry([tool])


def _build_tool(name: str) -> BaseDeclarativeTool:
    targets = {
        "inspect_mesh": ("tools.inspect_mesh", "InspectMeshTool"),
        "render_topdown_view": ("tools.render_topdown_view", "RenderTopdownViewTool"),
        "render_region_topdown": ("tools.render_region_topdown", "RenderRegionTopdownTool"),
        "render_room_segmentation": (
            "tools.render_room_segmentation",
            "RenderRoomSegmentationTool",
        ),
        "check_object_bboxes": ("tools.check_object_bboxes", "CheckObjectBboxesTool"),
        "render_room_view": ("tools.render_room_view", "RenderRoomViewTool"),
        "find_axis_aligned_wall_candidates": ("tools.wall_candidates", "AxisAlignedWallCandidateTool"),
        "render_wall_density_map": ("tools.wall_density_map", "WallDensityMapTool"),
        "score_wall_support": ("tools.wall_scoring", "ScoreWallSupportTool"),
        "find_potential_wall": ("tools.find_potential_wall", "FindPotentialWallTool"),
        "record_wall_evidence": ("tools.wall_evidence", "RecordWallEvidenceTool"),
        "read_file": ("tools.file_management", "ReadFileTool"),
    }
    target = targets.get(name)
    if target is None:
        raise ValueError(f"Unknown tool: {name}")
    module_name, class_name = target
    module = import_module(module_name)
    tool_class = getattr(module, class_name)
    return tool_class()


def _next_artifact_index(artifacts_dir: Path) -> int:
    max_index = -1
    for path in artifacts_dir.iterdir():
        prefix = path.name.split("_", 1)[0]
        if len(prefix) == 2 and prefix.isdigit():
            max_index = max(max_index, int(prefix))
    return max_index + 1


def _resolve_config_path(value: Any) -> Path:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def _default_config_path(config_path: str | Path | None) -> Path:
    if config_path is not None:
        return Path(config_path)
    env_path = os.environ.get("LAYOUT_AGENT_TOOLS_CONFIG")
    if env_path:
        return Path(env_path)
    return Path.cwd() / "tools_config.json"


@contextmanager
def _workspace_env(workspace_root: Path) -> Iterator[None]:
    previous = os.environ.get("LAYOUT_AGENT_WORKSPACE_ROOT")
    os.environ["LAYOUT_AGENT_WORKSPACE_ROOT"] = str(workspace_root)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("LAYOUT_AGENT_WORKSPACE_ROOT", None)
        else:
            os.environ["LAYOUT_AGENT_WORKSPACE_ROOT"] = previous
