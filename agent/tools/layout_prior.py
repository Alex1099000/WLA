"""Load an external layout approximation and seed wall_candidates.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tools.layout_audit import Segment, best_estimate_segment, segment_displacement
from tools.panoptic_segmentation import extract_scene_id
from tools.scene_ids import try_dataset_for_scene_id
from tools.wall_overlays import DEFAULT_WALL_HEIGHT

LAYOUT_PRIOR_SOURCE = "layout_prior"
LAYOUT_PRIOR_STATUS = "need_check"
LAYOUT_PRIOR_CONFIDENCE = 0.40
LAYOUT_PRIOR_NOTE = (
    "These walls are already in wall_candidates.json as need_check from the "
    "layout prior. Confirm or edit them; do not start from an empty layout."
)

# ScanNet synth scores sit lower (~0.38-0.50). S3DIS synth is shifted up (~0.43-0.50),
# so the same numeric cuts would mark almost every S3DIS wall high. S3DIS and ARKit cuts
# are chosen to keep the high/medium/low shares close to ScanNet (~45/23/32).
LAYOUT_PRIOR_CUTS = {
    "scannet": (0.45, 0.42),
    "s3dis": (0.4751, 0.4567),
    "arkit": (0.44, 0.42),
}
LAYOUT_PRIOR_HIGH_CUT, LAYOUT_PRIOR_MEDIUM_CUT = LAYOUT_PRIOR_CUTS["scannet"]
# How far a high-confidence prior wall may move before the agent is asked to justify the edit.
HIGH_CONFIDENCE_PRIOR_MOVE_LIMIT = 0.25
DEFAULT_SCANNET_PRIOR_LAYOUT = "pred_scannet_synth_model_with_confidences.json"
DEFAULT_S3DIS_PRIOR_LAYOUT = "pred_s3dis_synth_model_with_confidences.json"
DEFAULT_ARKIT_PRIOR_LAYOUT = "pred_arkit_synth_model.json"
DEFAULT_PRIOR_LAYOUTS = {
    "scannet": DEFAULT_SCANNET_PRIOR_LAYOUT,
    "s3dis": DEFAULT_S3DIS_PRIOR_LAYOUT,
    "arkit": DEFAULT_ARKIT_PRIOR_LAYOUT,
}


class LayoutPriorError(ValueError):
    """Invalid layout-prior path, scene id, or wall geometry."""


def dataset_from_scene_ids(scene_ids: list[str]) -> str:
    kinds = {try_dataset_for_scene_id(scene_id) or "unknown" for scene_id in scene_ids}
    if len(kinds) == 1:
        only = kinds.pop()
        if only in DEFAULT_PRIOR_LAYOUTS:
            return only
    raise LayoutPriorError(
        "cannot infer refine prior from a mixed or unknown scene list; pass --prior-layout-path"
    )


def resolve_refine_prior_path(
    scene_ids: list[str],
    *,
    explicit: Path | str | None,
    repo_root: Path,
    dataset: str | None = None,
) -> Path:
    if explicit:
        path = Path(explicit).expanduser()
        path = path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()
    else:
        resolved = dataset or dataset_from_scene_ids(scene_ids)
        filename = DEFAULT_PRIOR_LAYOUTS.get(resolved)
        if filename is None:
            raise LayoutPriorError(f"no default refine prior for dataset {resolved!r}")
        path = (repo_root / filename).resolve()
    if not path.is_file():
        raise LayoutPriorError(f"prior_layout_path does not exist or is not a file: {path}")
    return path


def missing_prior_scene_ids(scene_ids: list[str], prior_layout_path: Path) -> list[str]:
    missing: list[str] = []
    for scene_id in scene_ids:
        try:
            load_prior_layout_quads(prior_layout_path, scene_id)
        except LayoutPriorError:
            missing.append(scene_id)
    return missing


def load_layout_prior(*, mesh_path: Path, prior_layout_path: Path) -> dict[str, Any]:
    prior_path = Path(prior_layout_path).expanduser().resolve()
    if not prior_path.is_file():
        raise LayoutPriorError(f"prior_layout_path does not exist or is not a file: {prior_path}")
    try:
        scene_id = extract_scene_id(mesh_path)
    except ValueError as exc:
        raise LayoutPriorError(str(exc)) from exc
    quads, scores = load_prior_layout_quads(prior_path, scene_id)
    dataset = try_dataset_for_scene_id(scene_id) or "scannet"
    levels = [prior_confidence_level(score, dataset=dataset) for score in scores]
    walls = walls_from_prior_quads(quads, levels)
    return {
        "scene_id": scene_id,
        "prior_layout_path": str(prior_path),
        "source": LAYOUT_PRIOR_SOURCE,
        "status": LAYOUT_PRIOR_STATUS,
        "confidence": LAYOUT_PRIOR_CONFIDENCE,
        "wall_count": len(walls),
        "walls": walls,
        "confidence_levels": {
            wall["wall_id"]: level for wall, level in zip(walls, levels) if level is not None
        },
        "note": LAYOUT_PRIOR_NOTE,
    }


def prior_confidence_listing(prior_layout: Any) -> str:
    """`wall_0: high, wall_1: medium` for the run's opening context, empty when unknown."""

    levels = prior_layout.get("confidence_levels") if isinstance(prior_layout, dict) else None
    if not isinstance(levels, dict) or not levels:
        return ""
    return ", ".join(f"{wall_id}: {level}" for wall_id, level in levels.items())


def high_confidence_prior_lines(prior_layout: Any) -> dict[str, Segment]:
    """Seeded lines the prior is most sure about, keyed by wall id."""

    lines: dict[str, Segment] = {}
    if not isinstance(prior_layout, dict):
        return lines
    levels = prior_layout.get("confidence_levels")
    if not isinstance(levels, dict):
        return lines
    for wall in prior_layout.get("walls") or []:
        if not isinstance(wall, dict):
            continue
        wall_id = str(wall.get("wall_id") or "")
        if levels.get(wall_id) != "high":
            continue
        segment = best_estimate_segment(wall.get("best_estimate"))
        if segment is not None:
            lines[wall_id] = segment
    return lines


def prior_edit_check(args: dict[str, Any], prior_endpoints: Segment) -> dict[str, Any] | None:
    """Warning payload when a `record_wall_evidence` call fights a high-confidence prior wall."""

    status = str(args.get("status") or "")
    if status == "rejected":
        action, moved = "rejecting it", None
    else:
        segment = best_estimate_segment(args.get("best_estimate"))
        if segment is None:
            return None
        moved = segment_displacement(segment, prior_endpoints)
        if moved <= HIGH_CONFIDENCE_PRIOR_MOVE_LIMIT:
            return None
        action = f"moving it by {moved:.2f} m"
    line = " - ".join(f"[{point[0]:.3f}, {point[1]:.3f}]" for point in prior_endpoints)
    return {
        "status": status,
        "moved_m": moved,
        "text": (
            f"High-confidence prior wall, and you are {action}. Such walls are almost always real "
            f"with endpoints within {HIGH_CONFIDENCE_PRIOR_MOVE_LIMIT:.2f} m of the truth. Keep the "
            f"change only if your evidence is strong; otherwise restore {line}. Shown once per wall."
        ),
    }


def prior_confidence_level(score: Any, *, dataset: str = "scannet") -> str | None:
    if not isinstance(score, int | float) or isinstance(score, bool):
        return None
    high_cut, medium_cut = LAYOUT_PRIOR_CUTS.get(dataset, LAYOUT_PRIOR_CUTS["scannet"])
    if score >= high_cut:
        return "high"
    if score >= medium_cut:
        return "medium"
    return "low"


def load_prior_layout_quads(
    prior_path: Path,
    scene_id: str,
) -> tuple[list[list[list[float]]], list[Any]]:
    try:
        payload = json.loads(prior_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise LayoutPriorError(f"prior_layout_path is not valid JSON: {prior_path}") from exc
    if not isinstance(payload, dict):
        raise LayoutPriorError(f"prior_layout_path must contain a JSON object keyed by scene_id: {prior_path}")
    if scene_id not in payload:
        raise LayoutPriorError(f"scene_id {scene_id!r} is not in prior_layout_path: {prior_path}")
    entry = payload[scene_id]
    # Two accepted shapes: a bare list of quads, or {"walls": [...], "confidences": [...]}.
    scores: list[Any] = []
    if isinstance(entry, dict):
        quads = entry.get("walls")
        raw_scores = entry.get("confidences")
        if isinstance(raw_scores, list):
            scores = list(raw_scores)
    else:
        quads = entry
    if not isinstance(quads, list) or not quads:
        raise LayoutPriorError(f"prior layout for {scene_id} must be a non-empty list of 4-corner walls")
    if len(scores) != len(quads):
        scores = [None] * len(quads)
    return quads, scores


def walls_from_prior_quads(
    quads: list[Any],
    confidence_levels: list[str | None] | None = None,
) -> list[dict[str, Any]]:
    levels = confidence_levels if confidence_levels is not None else [None] * len(quads)
    walls: list[dict[str, Any]] = []
    for index, quad in enumerate(quads):
        estimate = best_estimate_from_prior_quad(quad, wall_id=f"wall_{index}")
        level = levels[index] if index < len(levels) else None
        level_note = f" The prior rates this wall {level} confidence." if level else ""
        walls.append(
            {
                "wall_id": f"wall_{index}",
                "status": LAYOUT_PRIOR_STATUS,
                "confidence": LAYOUT_PRIOR_CONFIDENCE,
                "confidence_note": (
                    f"Seeded from an external layout approximation; not yet confirmed.{level_note}"
                ),
                "best_estimate": estimate,
                "evidence": [
                    {
                        "turn": 0,
                        "source": LAYOUT_PRIOR_SOURCE,
                        "endpoints": [estimate["left"], estimate["right"]],
                        "z_min": estimate["z_min"],
                        "z_max": estimate["z_max"],
                        **({"prior_confidence": level} if level else {}),
                        "note": (
                            "Initial layout approximation. Confirm, edit endpoints, add missed "
                            f"walls, or reject extras; do not accept without the usual evidence bar.{level_note}"
                        ),
                    }
                ],
            }
        )
    return walls


def best_estimate_from_prior_quad(quad: Any, *, wall_id: str) -> dict[str, Any]:
    if not isinstance(quad, list) or len(quad) < 4:
        raise LayoutPriorError(f"{wall_id} must have 4 corner points [[x, y, z], ...]")
    points: list[list[float]] = []
    for point in quad[:4]:
        if not isinstance(point, (list, tuple)) or len(point) < 3:
            raise LayoutPriorError(f"{wall_id} corners must be 3D [x, y, z] points")
        points.append([float(point[0]), float(point[1]), float(point[2])])
    left = [points[0][0], points[0][1]]
    right = [points[1][0], points[1][1]]
    if left == right:
        raise LayoutPriorError(f"{wall_id} left and right endpoints must be different")
    z_min = min(point[2] for point in points)
    z_max = max(point[2] for point in points)
    if z_max <= z_min:
        z_max = z_min + DEFAULT_WALL_HEIGHT
    return {"left": left, "right": right, "z_min": z_min, "z_max": z_max}


def write_seeded_wall_candidates(path: Path, walls: list[dict[str, Any]]) -> None:
    path.write_text(json.dumps({"walls": walls}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
