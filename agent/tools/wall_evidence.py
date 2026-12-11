"""Record wall-coordinate evidence into the agent working-memory JSON."""

from __future__ import annotations

import asyncio
import json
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
WallStatus = Literal["candidate", "need_check", "accepted", "rejected"]
STATUS_VALUES = {"candidate", "need_check", "accepted", "rejected"}


class RecordWallEvidenceParams(ToolParamsModel):
    """Parameters for record_wall_evidence."""

    wall_id: str
    status: WallStatus
    confidence: float
    confidence_note: str
    evidence: dict[str, Any] | None = None
    evidence_entries: list[dict[str, Any]] | None = None
    best_estimate: dict[str, Any] | None = None
    current_turn: int = 0


def _default_memory() -> dict[str, Any]:
    return {"walls": []}


def _memory_path() -> Path:
    return workspace_root() / WALL_CANDIDATES_PATH


def _load_memory(path: Path) -> dict[str, Any]:
    if not path.exists():
        return _default_memory()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("wall_candidates.json must contain a JSON object")
    if "walls" not in payload:
        # Migrate the old accepted/need_check/rejected/open_questions shape to the evidence-log shape.
        return _default_memory()
    if not isinstance(payload.get("walls"), list):
        raise ValueError("wall_candidates.json field 'walls' must be a list")
    payload.pop("turn", None)
    return payload


def _validate_record(params: RecordWallEvidenceParams) -> None:
    if not params.wall_id.strip():
        raise ValueError("wall_id must not be empty")
    if params.status not in STATUS_VALUES:
        raise ValueError(f"status must be one of: {', '.join(sorted(STATUS_VALUES))}")
    if not 0.0 <= float(params.confidence) <= 1.0:
        raise ValueError("confidence must be in the [0, 1] range")
    entries = _evidence_entries(params)
    for entry in entries:
        _validate_evidence_entry(entry, best_estimate=params.best_estimate)


def _evidence_entries(params: RecordWallEvidenceParams) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if params.evidence is not None:
        entries.append(params.evidence)
    if params.evidence_entries is not None:
        if not isinstance(params.evidence_entries, list):
            raise ValueError("evidence_entries must be a list")
        entries.extend(params.evidence_entries)
    if not entries:
        raise ValueError("provide evidence or evidence_entries")
    return entries


def _validate_evidence_entry(entry: dict[str, Any], *, best_estimate: dict[str, Any] | None) -> None:
    source = entry.get("source")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("evidence.source must be a non-empty string")
    note = entry.get("note")
    if not isinstance(note, str) or not note.strip():
        raise ValueError("evidence.note must be a non-empty string")
    if not _has_coordinate_fields(entry) and not _has_coordinate_fields(best_estimate):
        raise ValueError(
            "each evidence entry must include coordinates: use endpoints, left/right, center_xy, "
            "wall, coordinates, or provide best_estimate so it can be copied into evidence.coordinates"
        )


def _has_coordinate_fields(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    if any(key in value for key in {"coordinates", "endpoints", "center_xy", "wall"}):
        return True
    return "left" in value and "right" in value


def _normalize_evidence_entry(
    entry: dict[str, Any],
    *,
    turn: int,
    best_estimate: dict[str, Any] | None,
) -> dict[str, Any]:
    normalized = dict(entry)
    if not _has_coordinate_fields(normalized) and _has_coordinate_fields(best_estimate):
        normalized["coordinates"] = best_estimate
    normalized = _trim_coordinate_metadata(normalized)
    normalized["turn"] = turn
    return normalized


def _trim_coordinate_metadata(entry: dict[str, Any]) -> dict[str, Any]:
    coordinates = entry.get("coordinates")
    if isinstance(coordinates, dict) and "approx_endpoints" in coordinates:
        entry["coordinates"] = {"approx_endpoints": coordinates["approx_endpoints"]}
    return entry


def record_wall_evidence(
    *,
    wall_id: str,
    status: WallStatus,
    confidence: float,
    confidence_note: str,
    evidence: dict[str, Any] | None = None,
    evidence_entries: list[dict[str, Any]] | None = None,
    best_estimate: dict[str, Any] | None = None,
    current_turn: int = 0,
) -> dict[str, Any]:
    """Append one or more evidence entries and update one wall hypothesis."""

    params = RecordWallEvidenceParams(
        wall_id=wall_id,
        status=status,
        confidence=confidence,
        confidence_note=confidence_note,
        evidence=evidence,
        evidence_entries=evidence_entries,
        best_estimate=best_estimate,
        current_turn=current_turn,
    )
    _validate_record(params)

    path = _memory_path()
    memory = _load_memory(path)
    turn = int(params.current_turn)
    evidence_entries_to_add = [
        _normalize_evidence_entry(entry, turn=turn, best_estimate=params.best_estimate)
        for entry in _evidence_entries(params)
    ]

    walls = memory["walls"]
    wall = next(
        (
            item
            for item in walls
            if isinstance(item, dict) and item.get("wall_id") == params.wall_id
        ),
        None,
    )
    created = wall is None
    if wall is None:
        wall = {
            "wall_id": params.wall_id,
            "status": params.status,
            "confidence": float(params.confidence),
            "confidence_note": params.confidence_note,
            "best_estimate": params.best_estimate or {},
            "evidence": [],
        }
        walls.append(wall)

    wall["status"] = params.status
    wall["confidence"] = float(params.confidence)
    wall["confidence_note"] = params.confidence_note
    if params.best_estimate is not None:
        wall["best_estimate"] = params.best_estimate
    wall.setdefault("evidence", [])
    if not isinstance(wall["evidence"], list):
        raise ValueError(f"wall {params.wall_id!r} field 'evidence' must be a list")
    wall["evidence"].extend(evidence_entries_to_add)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(memory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    status_counts: dict[str, int] = {}
    for item in walls:
        if isinstance(item, dict):
            item_status = str(item.get("status") or "unknown")
            status_counts[item_status] = status_counts.get(item_status, 0) + 1

    return {
        "path": WALL_CANDIDATES_PATH,
        "turn": turn,
        "wall_id": params.wall_id,
        "created": created,
        "status": params.status,
        "confidence": float(params.confidence),
        "evidence_added": len(evidence_entries_to_add),
        "evidence_count": len(wall["evidence"]),
        "wall_count": len(walls),
        "status_counts": status_counts,
    }


class RecordWallEvidenceInvocation(
    BaseToolInvocation[RecordWallEvidenceParams, dict[str, Any]]
):
    """Invocation for recording wall-coordinate evidence."""

    def get_description(self) -> str:
        return f"Record evidence for wall hypothesis {self.params.wall_id!r}"

    async def execute(self) -> ToolResult:
        try:
            result = await asyncio.to_thread(
                record_wall_evidence,
                wall_id=self.params.wall_id,
                status=self.params.status,
                confidence=self.params.confidence,
                confidence_note=self.params.confidence_note,
                evidence=self.params.evidence,
                evidence_entries=self.params.evidence_entries,
                best_estimate=self.params.best_estimate,
                current_turn=self.params.current_turn,
            )
            return ToolResult(output=result)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            return ToolResult(error=str(exc))
        except Exception as exc:
            return ToolResult(error=f"Error recording wall evidence: {exc}")


class RecordWallEvidenceTool(BaseDeclarativeTool):
    """Declarative tool for updating wall_candidates.json evidence log."""

    def __init__(self) -> None:
        schema = make_tool_schema(
            name="record_wall_evidence",
            description=(
                "Append one or more evidence entries to wall_candidates.json and update one wall "
                "hypothesis status, confidence, note, and best coordinate estimate. "
                "Use this instead of manually editing wall_candidates.json."
            ),
            parameters={
                "wall_id": {
                    "type": "string",
                    "description": "Stable wall hypothesis ID, e.g. wall_0 or partition_west.",
                },
                "status": {
                    "type": "string",
                    "enum": ["candidate", "need_check", "accepted", "rejected"],
                    "description": "Updated lifecycle status for this wall hypothesis.",
                },
                "confidence": {
                    "type": "number",
                    "description": "Updated confidence in [0, 1].",
                },
                "confidence_note": {
                    "type": "string",
                    "description": "One-sentence reason for the current confidence.",
                },
                "best_estimate": {
                    "type": "object",
                    "description": "Current best coordinates, usually endpoints plus z_min/z_max.",
                },
                "evidence": {
                    "type": "object",
                    "description": (
                        "One evidence entry. source must be the exact tool name that produced "
                        "the information. Must include note and coordinates (endpoints, "
                        "left/right, center_xy, wall, or coordinates)."
                    ),
                },
                "evidence_entries": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": (
                        "Optional list of evidence entries for this same wall. Use one entry per "
                        "tool source when a confidence update relies on multiple tools. Each "
                        "source must be the exact tool name and each entry must include note and "
                        "coordinates."
                    ),
                },
                "current_turn": {
                    "type": "integer",
                    "description": "Hidden runner-provided LLM turn. Do not set manually.",
                },
            },
            required=["wall_id", "status", "confidence", "confidence_note"],
        )
        super().__init__("record_wall_evidence", schema)

    async def build(self, params: dict[str, Any]) -> RecordWallEvidenceInvocation:
        validated = validate_tool_params(RecordWallEvidenceParams, params)
        return RecordWallEvidenceInvocation(validated)
