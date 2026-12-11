"""Room-level checks that per-wall evidence cannot make.

"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import MultiPoint, Polygon

# Two walls count as "the same line" when they are nearly parallel, nearly coincident, and close
# enough along that line that no real opening could sit between them.
COLLINEAR_ANGLE_DEG = 10.0
COLLINEAR_OFFSET_M = 0.20
COLLINEAR_GAP_M = 1.5
# A shared endpoint whose interior angle is this close to a straight line is not a corner.
FLAT_CORNER_ANGLE_DEG = 15.0
CORNER_JOIN_M = 0.30
# Band just outside a wall in which leftover scan geometry means the wall sits too far inside.
BEHIND_BAND_MIN_M = 0.15
BEHIND_BAND_MAX_M = 0.70
BEHIND_BINS = 10
BEHIND_FLAG_COVERAGE = 0.8
# Only flag a wall when the rest of the room is clean; some scans have geometry behind everything.
BEHIND_QUIET_SCENE_MEDIAN = 0.2
MIN_WALL_LENGTH_M = 0.3
MAX_AUDIT_POINTS = 25000


Segment = tuple[list[float], list[float]]

_POINTS_CACHE: dict[str, np.ndarray] = {}


def wall_height_points_cached(mesh_path: Path) -> np.ndarray | None:
    """`wall_height_points` for a mesh that is audited many times in one process."""

    key = str(mesh_path)
    if key not in _POINTS_CACHE:
        try:
            _POINTS_CACHE[key] = wall_height_points(mesh_path)
        except Exception:
            _POINTS_CACHE[key] = np.empty((0, 2), dtype=float)
    points = _POINTS_CACHE[key]
    return points if len(points) else None


def best_estimate_segment(best_estimate: Any) -> Segment | None:
    """Endpoints of a wall_candidates `best_estimate`, or None when it has no usable geometry."""

    if not isinstance(best_estimate, dict):
        return None
    endpoints = best_estimate.get("endpoints")
    if not (isinstance(endpoints, list) and len(endpoints) == 2):
        endpoints = [best_estimate.get("left"), best_estimate.get("right")]
    points: list[list[float]] = []
    for point in endpoints:
        if not isinstance(point, list | tuple) or len(point) < 2:
            return None
        try:
            points.append([float(point[0]), float(point[1])])
        except (TypeError, ValueError):
            return None
    return (points[0], points[1])


def segment_displacement(first: Segment, second: Segment) -> float:
    """How far a segment moved, matching endpoints in whichever order fits best."""

    return min(
        max(math.dist(first[0], second[0]), math.dist(first[1], second[1])),
        max(math.dist(first[0], second[1]), math.dist(first[1], second[0])),
    )


def layout_walls_from_candidates(candidates_path: Path) -> list[dict[str, Any]]:
    """Walls the agent currently stands behind, in the shape the audit checks expect."""

    try:
        payload = json.loads(Path(candidates_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    walls: list[dict[str, Any]] = []
    for index, item in enumerate(payload.get("walls") or []):
        if not isinstance(item, dict) or item.get("status") == "rejected":
            continue
        segment = best_estimate_segment(item.get("best_estimate"))
        if segment is None:
            continue
        walls.append({"wall_id": str(item.get("wall_id") or f"wall_{index}"), "segment": segment})
    return walls


def audit_wall_candidates(candidates_path: Path, mesh_path: Path) -> str:
    """One compact audit line for the layout currently in wall_candidates.json."""

    walls = layout_walls_from_candidates(candidates_path)
    if len(walls) < 3:
        return ""
    return format_audit(audit_layout(walls, wall_height_points_cached(mesh_path)))


def finish_challenge_text(message: str) -> str:
    return (
        f"{message}\n\n"
        "Real room layouts almost never look like this. Fix it or state why your layout is "
        "right anyway, then finish. Shown once."
    )


def wall_height_points(mesh_path: Path, *, max_points: int = MAX_AUDIT_POINTS) -> np.ndarray:
    """XY of scan geometry between the floor and the ceiling, subsampled for repeated tests."""

    from tools.rendering import _read_mesh

    _, mesh = _read_mesh(mesh_path)
    xyz = np.asarray(mesh.points, dtype=float)
    if xyz.size == 0:
        return np.empty((0, 2), dtype=float)
    floor = float(np.quantile(xyz[:, 2], 0.02))
    ceiling = float(np.quantile(xyz[:, 2], 0.97))
    keep = xyz[(xyz[:, 2] > floor + 0.15) & (xyz[:, 2] < ceiling - 0.05)][:, :2]
    if len(keep) > max_points:
        keep = keep[np.random.default_rng(0).choice(len(keep), max_points, replace=False)]
    return keep


def layout_polygon(segments: list[tuple[list[float], list[float]]]) -> Polygon | None:
    """Closed wall loop when the walls form one, otherwise the convex hull as a fallback."""

    loop = _ordered_loop(segments)
    if loop is not None and len(loop) >= 3:
        polygon = Polygon(loop)
        if polygon.is_valid and polygon.area > 0:
            return polygon
    points = [point for segment in segments for point in segment]
    if len(points) < 3:
        return None
    hull = MultiPoint(points).convex_hull
    return hull if isinstance(hull, Polygon) and hull.area > 0 else None


def _ordered_loop(
    segments: list[tuple[list[float], list[float]]],
    *,
    tolerance: float = CORNER_JOIN_M,
) -> list[list[float]] | None:
    if len(segments) < 3:
        return None
    remaining = list(segments)
    start, current = remaining.pop(0)
    loop = [start, current]
    while remaining:
        for index, (left, right) in enumerate(remaining):
            if math.dist(current, left) <= tolerance:
                current = right
            elif math.dist(current, right) <= tolerance:
                current = left
            else:
                continue
            remaining.pop(index)
            loop.append(current)
            break
        else:
            return None
    return loop if math.dist(loop[0], loop[-1]) <= tolerance else None


def flat_corners(walls: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Wall pairs that share an endpoint but continue straight through it."""

    return [
        (first["wall_id"], second["wall_id"])
        for index, first in enumerate(walls)
        for second in walls[index + 1 :]
        if _pair_has_flat_corner(first["segment"], second["segment"])
    ]


def _pair_has_flat_corner(
    first: tuple[list[float], list[float]],
    second: tuple[list[float], list[float]],
) -> bool:
    for near_index, near_a in enumerate(first):
        for other_index, near_b in enumerate(second):
            if math.dist(near_a, near_b) > CORNER_JOIN_M:
                continue
            far_a = first[1 - near_index]
            far_b = second[1 - other_index]
            first_dir = (far_a[0] - near_a[0], far_a[1] - near_a[1])
            second_dir = (far_b[0] - near_b[0], far_b[1] - near_b[1])
            scale = math.hypot(*first_dir) * math.hypot(*second_dir)
            if scale <= 1e-9:
                continue
            dot = (first_dir[0] * second_dir[0] + first_dir[1] * second_dir[1]) / scale
            if math.degrees(math.acos(max(-1.0, min(1.0, dot)))) > 180.0 - FLAT_CORNER_ANGLE_DEG:
                return True
    return False


def collinear_pairs(walls: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Wall pairs lying on one line, whether they touch or leave a gap."""

    return [
        (first["wall_id"], second["wall_id"])
        for index, first in enumerate(walls)
        for second in walls[index + 1 :]
        if _pair_is_collinear(first["segment"], second["segment"])
    ]


def _pair_is_collinear(
    first: tuple[list[float], list[float]],
    second: tuple[list[float], list[float]],
) -> bool:
    heading = math.atan2(first[1][1] - first[0][1], first[1][0] - first[0][0])
    other = math.atan2(second[1][1] - second[0][1], second[1][0] - second[0][0])
    delta = abs(math.degrees(math.atan2(math.sin(heading - other), math.cos(heading - other)))) % 180.0
    if min(delta, 180.0 - delta) > COLLINEAR_ANGLE_DEG:
        return False
    unit_x, unit_y = math.cos(heading), math.sin(heading)
    offset = max(
        abs(-unit_y * (point[0] - first[0][0]) + unit_x * (point[1] - first[0][1]))
        for point in second
    )
    if offset > COLLINEAR_OFFSET_M:
        return False
    return min(math.dist(a, b) for a in first for b in second) <= COLLINEAR_GAP_M


def scan_behind_coverage(
    segments: list[tuple[list[float], list[float]]],
    points: np.ndarray,
) -> list[float]:
    """Per wall, the share of its length that still has scan geometry just outside the room."""

    polygon = layout_polygon(segments)
    if polygon is None or len(points) == 0:
        return [0.0] * len(segments)
    centre = np.array([polygon.centroid.x, polygon.centroid.y])
    coverage: list[float] = []
    for left, right in segments:
        along = np.array([right[0] - left[0], right[1] - left[1]])
        length = float(np.hypot(*along))
        if length < MIN_WALL_LENGTH_M:
            coverage.append(0.0)
            continue
        along = along / length
        normal = np.array([-along[1], along[0]])
        if float(np.dot(centre - np.array(left), normal)) > 0:
            normal = -normal
        relative = points - np.array(left)
        distance_along = relative @ along
        distance_out = relative @ normal
        selected = (
            (distance_along >= 0)
            & (distance_along <= length)
            & (distance_out >= BEHIND_BAND_MIN_M)
            & (distance_out <= BEHIND_BAND_MAX_M)
        )
        if not selected.any():
            coverage.append(0.0)
            continue
        bins = (distance_along[selected] / (length / BEHIND_BINS)).astype(int)
        coverage.append(len(set(bins.tolist())) / BEHIND_BINS)
    return coverage


def walls_with_scan_behind(walls: list[dict[str, Any]], points: np.ndarray | None) -> list[tuple[str, float]]:
    if points is None or len(walls) < 3:
        return []
    coverage = scan_behind_coverage([wall["segment"] for wall in walls], points)
    if statistics.median(coverage) > BEHIND_QUIET_SCENE_MEDIAN:
        return []
    flagged = [
        (wall["wall_id"], value)
        for wall, value in zip(walls, coverage)
        if value >= BEHIND_FLAG_COVERAGE
    ]
    # A single wall out of line with the rest is a misplaced wall; several usually means the scan
    # simply continues past the room on every side, which says nothing about any one wall.
    return flagged if len(flagged) == 1 else []


def audit_layout(walls: list[dict[str, Any]], points: np.ndarray | None) -> dict[str, Any]:
    return {
        "flat_corners": flat_corners(walls),
        "collinear_pairs": collinear_pairs(walls),
        "scan_behind": walls_with_scan_behind(walls, points),
    }


def format_audit(audit: dict[str, Any]) -> str:
    """One compact line naming every violation; empty string when the layout is clean."""

    parts: list[str] = []
    flat = audit.get("flat_corners") or []
    collinear = [pair for pair in (audit.get("collinear_pairs") or []) if pair not in flat]
    if flat:
        parts.append(
            "meet but continue straight, so each pair is one wall: "
            + ", ".join(f"{a}+{b}" for a, b in flat[:3])
        )
    if collinear:
        parts.append("lie on one line: " + ", ".join(f"{a}+{b}" for a, b in collinear[:3]))
    for wall_id, value in audit.get("scan_behind") or []:
        parts.append(
            f"{wall_id} alone has scan geometry behind {value:.0%} of its length, "
            "so it may sit too far inside"
        )
    return "Layout check — " + "; ".join(parts) + "." if parts else ""
