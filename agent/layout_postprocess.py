"""Final algorithmic pass over an accepted wall layout.

Two steps, applied to the accepted walls of ``wall_candidates.json`` right before the
final artifacts are written:

``align_to_axes``
    A wall whose direction is within ``tol_deg`` of a coordinate axis is rotated onto
    that axis around its own midpoint. Walls further off axis are deliberately diagonal
    and are left alone.

``weld_corners``
    Endpoints of different walls that sit within ``radius`` of each other are moved onto
    one point, so the layout has no pinhole gaps in its corners. A wall already lying on
    an axis only gives up its free coordinate, so closing a corner never tilts a straight
    wall.

The rule that keeps a short wall alive: every endpoint cluster carries the set of walls
whose endpoints it contains, and two clusters may merge only if those sets are disjoint.
A wall appearing twice in the union is exactly a wall whose two ends would land on one
point, i.e. a 15 cm step between two long walls collapsing to nothing. This also covers
the trivial case of the two ends of a single wall, so no separate guard is needed.
Two further details, both found by the tests:

* corners are collected *before* straightening, because rotating a wall moves its ends
  and would otherwise push a pair just past the radius, leaving the corner open;
* a cluster whose shared target would shrink some wall below ``MIN_WALL_M`` is reverted
  and reported in ``skipped_corners`` — two short walls meeting at a right angle can put
  their far ends within the radius while no single wall spans the two clusters.

Measured on eval_results/20260918_114603 (ScanNet, 157 scenes) and
eval_results/20260911_142429 (S3DIS, 68 scenes): both steps leave F1 bit-identical
(micro 0.6497 and 0.5377, same tp/fp), while enforcing the invariants above.
Unifying wall heights was measured too and deliberately left out: it costs 2 true
positives on Area_5_office_19, where low partitions next to full-height walls are real.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any, Iterable

DEFAULT_TOL_DEG = 7.0       # a wall this close to an axis was meant to be axis aligned
DEFAULT_RADIUS = 0.15       # m: endpoints this close belong to the same corner
AXIS_EPS_DEG = 0.05         # below this a wall already counts as axis aligned
GAP_EPS_M = 0.001           # below this two endpoints already coincide
SHORT_WALL_M = 0.03         # report walls that end up shorter than this
MIN_WALL_M = 0.05           # never let welding shrink a wall below this

RAW_BACKUP_NAME = "wall_candidates.raw.json"
REPORT_NAME = "postprocess_report.json"


# --------------------------------------------------------------------------- wall model


def wall_length(wall: dict[str, Any]) -> float:
    return math.hypot(wall["b"][0] - wall["a"][0], wall["b"][1] - wall["a"][1])


def axis_deviation(wall: dict[str, Any]) -> float:
    """Angle between the wall and the nearest coordinate axis, in degrees (0…45)."""
    angle = abs(math.degrees(math.atan2(wall["b"][1] - wall["a"][1], wall["b"][0] - wall["a"][0]))) % 180
    return min(angle, abs(angle - 90), abs(angle - 180))


def _orientation(wall: dict[str, Any]) -> str | None:
    """'h' / 'v' for a wall that lies on an axis, None for a diagonal one."""
    if axis_deviation(wall) > AXIS_EPS_DEG:
        return None
    return "h" if abs(wall["b"][0] - wall["a"][0]) >= abs(wall["b"][1] - wall["a"][1]) else "v"


# --------------------------------------------------------------------------- steps


def align_to_axes(walls: list[dict[str, Any]], tol_deg: float = DEFAULT_TOL_DEG) -> list[str]:
    """Rotate every near-axis wall onto its axis around its midpoint. Returns wall ids."""
    changed: list[str] = []
    for wall in walls:
        deviation = axis_deviation(wall)
        if not (AXIS_EPS_DEG < deviation <= tol_deg):
            continue
        if abs(wall["b"][0] - wall["a"][0]) >= abs(wall["b"][1] - wall["a"][1]):
            y = (wall["a"][1] + wall["b"][1]) / 2.0
            wall["a"] = [wall["a"][0], y]
            wall["b"] = [wall["b"][0], y]
        else:
            x = (wall["a"][0] + wall["b"][0]) / 2.0
            wall["a"] = [x, wall["a"][1]]
            wall["b"] = [x, wall["b"][1]]
        changed.append(wall["id"])
    return changed


def pending_merges(walls: list[dict[str, Any]], radius: float = DEFAULT_RADIUS) -> list[list[tuple[int, str]]]:
    """Endpoint clusters that should share one point, as [(wall index, 'a'|'b'), ...].

    Candidates are processed nearest first, so real corners (endpoints that already
    coincide) are formed before looser candidates are tested against them.
    """
    nodes = [(i, part) for i in range(len(walls)) for part in ("a", "b")]
    parent = list(range(len(nodes)))
    wall_sets: list[set[int]] = [{node[0]} for node in nodes]

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    candidates: list[tuple[float, int, int]] = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            pi = walls[nodes[i][0]][nodes[i][1]]
            pj = walls[nodes[j][0]][nodes[j][1]]
            distance = math.hypot(pi[0] - pj[0], pi[1] - pj[1])
            if distance <= radius:
                candidates.append((distance, i, j))
    candidates.sort()

    for _distance, i, j in candidates:
        root_i, root_j = find(i), find(j)
        if root_i == root_j:
            continue
        if wall_sets[root_i] & wall_sets[root_j]:
            continue                      # the union would collapse a wall to a point
        parent[root_i] = root_j
        wall_sets[root_j] |= wall_sets[root_i]

    groups: dict[int, list[tuple[int, str]]] = {}
    for index, node in enumerate(nodes):
        groups.setdefault(find(index), []).append(node)
    return [group for group in groups.values() if len(group) > 1]


def cluster_spread(walls: list[dict[str, Any]], cluster: Iterable[tuple[int, str]]) -> float:
    points = [walls[i][part] for i, part in cluster]
    return max(
        (math.hypot(p[0] - q[0], p[1] - q[1]) for p in points for q in points),
        default=0.0,
    )


def open_corners(walls: list[dict[str, Any]], radius: float = DEFAULT_RADIUS) -> list[dict[str, Any]]:
    """Corners that are not closed yet: clusters whose endpoints do not coincide."""
    out = []
    for cluster in pending_merges(walls, radius):
        spread = cluster_spread(walls, cluster)
        if spread > GAP_EPS_M:
            out.append(
                {
                    "endpoints": [f"{walls[i]['id']}.{part}" for i, part in cluster],
                    "gap_m": round(spread, 4),
                }
            )
    return out


def apply_merges(
    walls: list[dict[str, Any]],
    clusters: list[list[tuple[int, str]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Move each cluster of endpoints onto one point; returns (welded, skipped).

    A cluster is reverted when applying it would shrink some wall below MIN_WALL_M.
    Two short walls meeting at a right angle can put their far endpoints within the
    radius while no single wall spans the two clusters, and the shared target would
    flatten one of them.
    """
    orientations = [_orientation(wall) for wall in walls]
    welded: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for cluster in clusters:
        spread = cluster_spread(walls, cluster)
        xs = [walls[i][part][0] for i, part in cluster if orientations[i] == "v"]  # a vertical wall fixes x
        ys = [walls[i][part][1] for i, part in cluster if orientations[i] == "h"]  # a horizontal wall fixes y
        all_x = [walls[i][part][0] for i, part in cluster]
        all_y = [walls[i][part][1] for i, part in cluster]
        target_x = sum(xs) / len(xs) if xs else sum(all_x) / len(all_x)
        target_y = sum(ys) / len(ys) if ys else sum(all_y) / len(all_y)

        touched = {i for i, _ in cluster}
        saved = {i: (list(walls[i]["a"]), list(walls[i]["b"])) for i in touched}
        for i, part in cluster:
            current = walls[i][part]
            if orientations[i] == "h":
                walls[i][part] = [target_x, current[1]]
            elif orientations[i] == "v":
                walls[i][part] = [current[0], target_y]
            else:
                walls[i][part] = [target_x, target_y]

        collapsed = [walls[i]["id"] for i in touched
                     if wall_length(walls[i]) < MIN_WALL_M <= math.hypot(
                         saved[i][1][0] - saved[i][0][0], saved[i][1][1] - saved[i][0][1])]
        if collapsed:
            for i in touched:
                walls[i]["a"], walls[i]["b"] = saved[i]
            skipped.append(
                {
                    "endpoints": [f"{walls[i]['id']}.{part}" for i, part in cluster],
                    "gap_m": round(spread, 4),
                    "reason": f"would collapse {', '.join(collapsed)}",
                }
            )
            continue
        if spread > GAP_EPS_M:
            welded.append(
                {
                    "endpoints": [f"{walls[i]['id']}.{part}" for i, part in cluster],
                    "gap_m": round(spread, 4),
                }
            )
    return welded, skipped


def weld_corners(walls: list[dict[str, Any]], radius: float = DEFAULT_RADIUS) -> list[dict[str, Any]]:
    """Close every corner gap in one call (clusters computed on the current geometry)."""
    return apply_merges(walls, pending_merges(walls, radius))[0]


def postprocess(
    walls: list[dict[str, Any]],
    *,
    tol_deg: float = DEFAULT_TOL_DEG,
    radius: float = DEFAULT_RADIUS,
) -> dict[str, Any]:
    """Run the final pass in place and return a report of what changed."""
    before = {wall["id"]: (list(wall["a"]), list(wall["b"])) for wall in walls}
    # corners are found on the original geometry: straightening a wall moves its ends,
    # which would otherwise push a pair just past the radius and leave the corner open
    clusters = pending_merges(walls, radius)
    aligned = align_to_axes(walls, tol_deg)
    welded, skipped = apply_merges(walls, clusters)
    report: dict[str, Any] = {
        "tol_deg": tol_deg,
        "radius_m": radius,
        "n_walls": len(walls),
        "aligned_walls": aligned,
        "welded_corners": welded,
        "skipped_corners": skipped,
    }
    moved = 0
    max_shift = 0.0
    short_walls = []
    for wall in walls:
        old_a, old_b = before[wall["id"]]
        shift = max(
            math.hypot(wall["a"][0] - old_a[0], wall["a"][1] - old_a[1]),
            math.hypot(wall["b"][0] - old_b[0], wall["b"][1] - old_b[1]),
        )
        if shift > GAP_EPS_M:
            moved += 1
        max_shift = max(max_shift, shift)
        if wall_length(wall) < SHORT_WALL_M:
            short_walls.append({"id": wall["id"], "length_m": round(wall_length(wall), 4)})
    report["moved_walls"] = moved
    report["max_endpoint_shift_m"] = round(max_shift, 4)
    report["walls_shorter_than_3cm"] = short_walls
    report["open_corners_left"] = open_corners(walls, radius)
    report["changed"] = bool(report["aligned_walls"] or report["welded_corners"])
    return report


# --------------------------------------------------------------------------- run wiring


def _endpoints_from_best_estimate(best_estimate: dict[str, Any]) -> tuple[list[float], list[float]] | None:
    """`best_estimate` comes in two shapes: {endpoints: [p, p]} and {left, right}."""
    pair = None
    if isinstance(best_estimate.get("endpoints"), list) and len(best_estimate["endpoints"]) == 2:
        pair = best_estimate["endpoints"]
    elif isinstance(best_estimate.get("left"), list) and isinstance(best_estimate.get("right"), list):
        pair = [best_estimate["left"], best_estimate["right"]]
    if pair is None:
        return None
    try:
        return ([float(pair[0][0]), float(pair[0][1])], [float(pair[1][0]), float(pair[1][1])])
    except (TypeError, ValueError, IndexError):
        return None


def _write_endpoints(best_estimate: dict[str, Any], a: list[float], b: list[float]) -> None:
    """Write endpoints back in whichever shape the record already uses."""
    a = [round(a[0], 4), round(a[1], 4)]
    b = [round(b[0], 4), round(b[1], 4)]
    if isinstance(best_estimate.get("endpoints"), list):
        best_estimate["endpoints"] = [a, b]
    else:
        best_estimate["left"] = a
        best_estimate["right"] = b


def apply_to_wall_candidates(
    candidates_path: Path,
    *,
    tol_deg: float = DEFAULT_TOL_DEG,
    radius: float = DEFAULT_RADIUS,
    backup: bool = True,
) -> dict[str, Any]:
    """Post-process the accepted walls of a wall_candidates.json file in place.

    The untouched file is kept next to it as ``wall_candidates.raw.json`` (written once,
    so re-running finish_layout never overwrites the original agent output).
    """
    candidates_path = Path(candidates_path)
    if not candidates_path.is_file():
        return {"status": "skipped", "reason": "wall_candidates.json is missing"}
    try:
        payload = json.loads(candidates_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"status": "skipped", "reason": f"wall_candidates.json could not be read: {exc}"}
    records = payload.get("walls") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        return {"status": "skipped", "reason": "wall_candidates.json has no wall list"}

    walls: list[dict[str, Any]] = []
    owners: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict) or record.get("status") != "accepted":
            continue
        best_estimate = record.get("best_estimate")
        if not isinstance(best_estimate, dict):
            continue
        endpoints = _endpoints_from_best_estimate(best_estimate)
        if endpoints is None:
            continue
        walls.append(
            {
                "id": str(record.get("wall_id") or f"wall_{index}"),
                "a": endpoints[0],
                "b": endpoints[1],
            }
        )
        owners.append(best_estimate)

    if not walls:
        return {"status": "skipped", "reason": "no accepted walls with usable geometry"}

    report = postprocess(walls, tol_deg=tol_deg, radius=radius)
    report["status"] = "success"
    report["candidates_path"] = str(candidates_path)

    if not report["changed"]:
        report["backup_path"] = None
        return report

    backup_path = candidates_path.with_name(RAW_BACKUP_NAME)
    if backup and not backup_path.exists():
        shutil.copy2(candidates_path, backup_path)
    report["backup_path"] = str(backup_path) if backup else None

    for wall, best_estimate in zip(walls, owners):
        _write_endpoints(best_estimate, wall["a"], wall["b"])
    candidates_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def apply_to_run(
    workspace_root: Path,
    artifacts_dir: Path | None = None,
    *,
    tol_deg: float = DEFAULT_TOL_DEG,
    radius: float = DEFAULT_RADIUS,
) -> dict[str, Any]:
    """Post-process a run's wall_candidates.json and drop a report into artifacts/."""
    report = apply_to_wall_candidates(
        Path(workspace_root) / "wall_candidates.json",
        tol_deg=tol_deg,
        radius=radius,
    )
    if artifacts_dir is not None:
        artifacts_dir = Path(artifacts_dir)
        try:
            artifacts_dir.mkdir(parents=True, exist_ok=True)
            (artifacts_dir / REPORT_NAME).write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            report["report_path"] = str(artifacts_dir / REPORT_NAME)
        except OSError as exc:
            report["report_error"] = str(exc)
    return report
