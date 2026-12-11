"""Validate the OpenRouter wall-candidate layout state with LayoutAgent checks."""

from __future__ import annotations

import asyncio
import json
import math
import sys
from pathlib import Path
from typing import Any, Literal

from tools.base import (
    BaseDeclarativeTool,
    BaseToolInvocation,
    ToolParamsModel,
    ToolResult,
    make_tool_schema,
    validate_tool_params,
)
from tools.file_management import workspace_root

WALL_CANDIDATES_PATH = "wall_candidates.json"
REPO_ROOT = Path(__file__).resolve().parents[1]
LAYOUT_AGENT_SRC = REPO_ROOT / "LayoutAgent" / "src"


class ValidateParams(ToolParamsModel):
    """Parameters for validate."""

    auto_repair: bool = False
    source: Literal["accepted"] = "accepted"


class ValidateInvocation(BaseToolInvocation[ValidateParams, dict[str, Any]]):
    """Invocation for validating wall_candidates.json."""

    def get_description(self) -> str:
        return "Validate wall_candidates.json accepted walls"

    async def execute(self) -> ToolResult:
        try:
            output = await asyncio.to_thread(
                run_validate_tool,
                auto_repair=self.params.auto_repair,
                source=self.params.source,
            )
            return ToolResult(output=output)
        except (OSError, ValueError) as exc:
            return ToolResult(error=str(exc))
        except Exception as exc:
            return ToolResult(error=f"Error validating layout: {exc}")


class ValidateTool(BaseDeclarativeTool):
    """Declarative tool for layout validation."""

    def __init__(self) -> None:
        schema = make_tool_schema(
            name="validate",
            description=(
                "Validate wall_candidates.json accepted wall geometry. With auto_repair=true, "
                "apply deterministic endpoint repairs before reporting validation status."
            ),
            parameters={
                "auto_repair": {
                    "type": "boolean",
                    "description": "Apply deterministic geometry repairs before validating. Defaults to false.",
                },
            },
        )
        super().__init__("validate", schema)

    async def build(self, params: dict[str, Any]) -> ValidateInvocation:
        return ValidateInvocation(validate_tool_params(ValidateParams, params))


def run_validate_tool(*, auto_repair: bool = False, source: Literal["accepted"] = "accepted") -> dict[str, Any]:
    if source != "accepted":
        raise ValueError("validate currently supports source='accepted' only")
    _ensure_layout_agent_importable()
    from layout_agent.harness.auto_repair import auto_repair as layout_auto_repair
    from layout_agent.validator import validate as layout_validate

    path = workspace_root() / WALL_CANDIDATES_PATH
    memory = _load_memory(path)
    before_text = json.dumps(memory, sort_keys=True, ensure_ascii=False)
    layout = _layout_from_memory(memory)
    repair_actions: list[dict[str, Any]] = []
    if auto_repair:
        repaired_layout, actions = layout_auto_repair(layout)
        repair_actions = [_repair_action_to_dict(action) for action in actions]
        if repair_actions:
            _apply_repaired_layout(memory, repaired_layout, repair_actions=repair_actions)
            layout = repaired_layout
    report = layout_validate(layout).model_dump(mode="json")
    wall_count = len(layout.walls)
    after_text = json.dumps(memory, sort_keys=True, ensure_ascii=False)
    if after_text != before_text:
        path.write_text(json.dumps(memory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "status": "success",
        "source": source,
        "wall_candidates_path": str(path),
        "validated_wall_statuses": ["accepted"],
        "wall_count": wall_count,
        "auto_repair": {
            "enabled": bool(auto_repair),
            "updated_wall_candidates": before_text != after_text,
            "actions": repair_actions,
        },
        "report": report,
    }


def _load_memory(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ValueError("wall_candidates.json is missing from the workspace")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("wall_candidates.json must contain a JSON object")
    if not isinstance(payload.get("walls"), list):
        raise ValueError("wall_candidates.json field 'walls' must be a list")
    return payload


def _ensure_layout_agent_importable() -> None:
    src = str(LAYOUT_AGENT_SRC)
    if src not in sys.path:
        sys.path.insert(0, src)


def _layout_from_memory(memory: dict[str, Any]):
    from layout_agent.schemas import Layout, Wall
    from layout_agent.types import Source

    layout_walls: list[Any] = []
    walls = memory.get("walls") if isinstance(memory.get("walls"), list) else []
    for index, wall in enumerate(walls):
        if not isinstance(wall, dict) or wall.get("status") != "accepted":
            continue
        wall_id = str(wall.get("wall_id") or f"wall_{index}")
        estimate = wall.get("best_estimate")
        if not isinstance(estimate, dict):
            raise ValueError(f"{wall_id} accepted wall must include best_estimate")
        left, right = _best_estimate_endpoints(estimate)
        z_min = _float(estimate.get("z_min", 0.0), f"{wall_id}.best_estimate.z_min")
        z_max = _float(estimate.get("z_max", 2.7), f"{wall_id}.best_estimate.z_max")
        layout_walls.append(
            Wall(
                id=wall_id,
                corners=[
                    [left[0], left[1], z_min],
                    [right[0], right[1], z_min],
                    [left[0], left[1], z_max],
                    [right[0], right[1], z_max],
                ],
                source=Source.agent_added,
            )
        )
    return Layout(walls=layout_walls)


def _apply_repaired_layout(memory: dict[str, Any], repaired_layout: Any, *, repair_actions: list[dict[str, Any]]) -> None:
    repaired_by_id = {wall.id: wall for wall in repaired_layout.walls}
    action_by_wall = _repair_actions_by_wall(repair_actions)
    walls = memory.get("walls") if isinstance(memory.get("walls"), list) else []
    for index, candidate in enumerate(walls):
        if not isinstance(candidate, dict) or candidate.get("status") != "accepted":
            continue
        wall_id = str(candidate.get("wall_id") or f"wall_{index}")
        repaired_wall = repaired_by_id.get(wall_id)
        if repaired_wall is None:
            candidate["status"] = "rejected"
            candidate["confidence"] = min(float(candidate.get("confidence") or 0.0), 0.2)
            candidate["confidence_note"] = (
                "Rejected by final validate auto_repair because LayoutAgent removed this accepted wall."
            )
            _append_repair_evidence(candidate, wall_id, action_by_wall)
            continue
        _update_candidate_from_layout_wall(candidate, repaired_wall)
        if wall_id in action_by_wall:
            _append_repair_evidence(candidate, wall_id, action_by_wall)


def _update_candidate_from_layout_wall(candidate: dict[str, Any], wall: Any) -> None:
    corners = wall.corners_np()
    left = [round(float(corners[0, 0]), 6), round(float(corners[0, 1]), 6)]
    right = [round(float(corners[1, 0]), 6), round(float(corners[1, 1]), 6)]
    z_min = round(float(min(corners[0, 2], corners[1, 2])), 6)
    z_max = round(float(max(corners[2, 2], corners[3, 2])), 6)
    estimate = candidate.setdefault("best_estimate", {})
    estimate["endpoints"] = [left, right]
    estimate["left"] = left
    estimate["right"] = right
    estimate["z_min"] = z_min
    estimate["z_max"] = z_max


def _repair_actions_by_wall(actions: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_wall: dict[str, list[dict[str, Any]]] = {}
    for action in actions:
        for wall_id in action.get("wall_ids", []):
            if isinstance(wall_id, str):
                by_wall.setdefault(wall_id, []).append(action)
    return by_wall


def _append_repair_evidence(candidate: dict[str, Any], wall_id: str, actions_by_wall: dict[str, list[dict[str, Any]]]) -> None:
    actions = actions_by_wall.get(wall_id, [])
    note = "LayoutAgent final validate auto_repair updated this wall."
    if actions:
        tags = ", ".join(str(action.get("tag") or "repair") for action in actions)
        note = f"LayoutAgent final validate auto_repair actions: {tags}."
    evidence = candidate.setdefault("evidence", [])
    if isinstance(evidence, list):
        evidence.append(
            {
                "source": "validate.auto_repair",
                "note": note,
                "actions": actions,
            }
        )


def _repair_action_to_dict(action: Any) -> dict[str, Any]:
    if hasattr(action, "__dict__"):
        return {
            "tag": str(getattr(action, "tag", "")),
            "detail": str(getattr(action, "detail", "")),
            "wall_ids": list(getattr(action, "wall_ids", []) or []),
        }
    if isinstance(action, dict):
        return dict(action)
    return {"tag": type(action).__name__, "detail": str(action), "wall_ids": []}


def _best_estimate_endpoints(best_estimate: dict[str, Any]) -> tuple[list[float], list[float]]:
    if "endpoints" in best_estimate:
        endpoints = best_estimate["endpoints"]
        if not isinstance(endpoints, list) or len(endpoints) != 2:
            raise ValueError("best_estimate.endpoints must contain two XY points")
        return _xy(endpoints[0], "best_estimate.endpoints[0]"), _xy(endpoints[1], "best_estimate.endpoints[1]")
    if "left" in best_estimate and "right" in best_estimate:
        return _xy(best_estimate["left"], "best_estimate.left"), _xy(best_estimate["right"], "best_estimate.right")
    raise ValueError("best_estimate must include endpoints or left/right")


def _set_wall_endpoint(wall: dict[str, Any], side: str, point: list[float]) -> None:
    estimate = wall.setdefault("best_estimate", {})
    rounded = [round(float(point[0]), 6), round(float(point[1]), 6)]
    if isinstance(estimate.get("endpoints"), list) and len(estimate["endpoints"]) == 2:
        estimate["endpoints"][0 if side == "left" else 1] = rounded
    estimate[side] = rounded


def _xy(value: Any, name: str) -> list[float]:
    if not isinstance(value, list | tuple) or len(value) != 2:
        raise ValueError(f"{name} must be [x, y]")
    return [_float(value[0], f"{name}[0]"), _float(value[1], f"{name}[1]")]


def _float(value: Any, name: str) -> float:
    if not isinstance(value, int | float):
        raise ValueError(f"{name} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number
