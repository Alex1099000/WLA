"""Post-processing of the synth-model layout prior (ScanNet), run in three stages.

Walls are plain dicts ``{"id", "a", "b", "z_min", "z_max", "conf"}`` with ``a``/``b`` the
XY endpoints. The stages run in this order (numbering follows the task, 2 -> 1 -> 3):

``remove_covered`` (stage 2)
    A wall that lies on another one (both of its ends within ``cover_tol`` of the other
    segment) is a duplicate, and one of the two is dropped. A short wall crossing the
    long one at an angle is at most ``2 * cover_tol`` long and is always dropped. For a
    parallel pair the long wall is usually right, but a long prior wall can run straight
    past a notch that the short wall and its neighbours outline (scene0146_01). The
    default ``mesh`` rule keeps the short wall when the long one overshoots it into empty
    space: the long wall's overhang past the short wall has almost no vertical mesh area
    (< ``max_overhang`` of the support where the two overlap). Support is measured on
    axis-snapped copies, on both walls' lines.

``align_and_weld`` (stage 1)
    ``layout_postprocess``: near-axis walls (within ``tol_deg``) are made axis aligned,
    endpoints within ``radius`` are welded into one corner. With a mesh, the axis line is
    the one with the most mesh behind it instead of the wall's midpoint (``align_to_support``).

``merge_collinear`` (stage 3)
    Two parallel walls on one line (every end within ``line_tol`` of it) with a gap of at
    most ``max_gap`` between them become one wall: the prior breaks a wall at doorways,
    the GT does not. A step between parallel walls (0.22 m in scene0084_00) is a real jog
    of the perimeter and is kept.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import layout_postprocess as lp  # noqa: E402

Wall = dict[str, Any]


# --------------------------------------------------------------------------- geometry


def length(wall: Wall) -> float:
    return math.hypot(wall["b"][0] - wall["a"][0], wall["b"][1] - wall["a"][1])


def point_segment_distance(p: list[float], a: list[float], b: list[float]) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    denom = dx * dx + dy * dy
    t = 0.0 if denom == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / denom))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def angle_between(w1: Wall, w2: Wall) -> float:
    """Unsigned angle between two wall directions, degrees in [0, 90]."""
    a1 = math.atan2(w1["b"][1] - w1["a"][1], w1["b"][0] - w1["a"][0])
    a2 = math.atan2(w2["b"][1] - w2["a"][1], w2["b"][0] - w2["a"][0])
    d = abs(math.degrees(a1 - a2)) % 180
    return min(d, 180 - d)


def covers(outer: Wall, inner: Wall, tol: float) -> bool:
    """Every point of ``inner`` lies within ``tol`` of segment ``outer``.

    Distance to a segment is convex along a line, so checking both ends is enough.
    """
    return all(point_segment_distance(p, outer["a"], outer["b"]) <= tol for p in (inner["a"], inner["b"]))


# --------------------------------------------------------------------------- stage 2


def endpoint_connections(wall: Wall, others: list[Wall], radius: float) -> int:
    """How many of ``wall``'s endpoints meet another wall (its end or its body)."""
    return sum(
        any(point_segment_distance(p, o["a"], o["b"]) <= radius for o in others)
        for p in (wall["a"], wall["b"])
    )


def snapped(wall: Wall, tol_deg: float = 10.0) -> Wall:
    """Axis-aligned copy of ``wall`` (stage 1's rotation), used only to measure evidence."""
    copy = dict(wall, a=list(wall["a"]), b=list(wall["b"]))
    lp.align_to_axes([copy], tol_deg)
    return copy


def keep_short_by_mesh(outer: Wall, inner: Wall, support: Any, *, min_support: float, max_overhang: float) -> bool:
    """The long wall overshoots: where the short wall ends, the long one has no mesh behind it.

    Support is measured on axis-snapped copies (a tilted prior wall drifts off the real
    plane towards its ends) and on two lines, the long wall's and the short wall's
    extended to the long one's extent, since either may sit on the real plane.
    """
    outer, inner = snapped(outer), snapped(inner)
    ov_outer, oh_outer = overhang_support(outer, inner, support)
    ov_inner, oh_inner = overhang_support(_extend_to(inner, outer), inner, support)
    reference = max(ov_outer, ov_inner)
    overhang = min(x for x in (oh_outer, oh_inner) if not math.isnan(x)) if not (
        math.isnan(oh_outer) and math.isnan(oh_inner)) else float("nan")
    if math.isnan(overhang) or reference < min_support:
        return False
    return overhang < max_overhang * reference


def _extend_to(inner: Wall, outer: Wall) -> Wall:
    """``inner``'s line, spanning ``outer``'s projection onto it."""
    ax, ay = inner["a"]
    L = length(inner)
    ux, uy = (inner["b"][0] - ax) / L, (inner["b"][1] - ay) / L
    ts = [(p[0] - ax) * ux + (p[1] - ay) * uy for p in (outer["a"], outer["b"])]
    t0, t1 = min(ts + [0.0]), max(ts + [L])
    return dict(inner, a=[ax + t0 * ux, ay + t0 * uy], b=[ax + t1 * ux, ay + t1 * uy])


def remove_covered(
    walls: list[Wall],
    *,
    cover_tol: float = 0.2,
    parallel_deg: float = 10.0,
    connect_radius: float = 0.2,
    rule: str = "mesh",
    support: Any = None,
    min_support: float = 0.3,
    max_overhang: float = 0.15,
) -> tuple[list[Wall], list[dict[str, Any]]]:
    """Drop one wall of every covered pair; ``rule`` decides which (see the module doc).

    ``long``: always keep the covering wall. ``conn_conf``: keep the short wall when it
    closes at least as many corners and the prior is more confident in it. ``mesh``: keep
    the short wall when the long one overshoots it into empty space (needs ``support``).
    """
    walls = [dict(w) for w in walls]
    decisions: list[dict[str, Any]] = []
    while True:
        pairs = []
        for outer in walls:
            for inner in walls:
                if inner is outer or length(inner) > length(outer) or not covers(outer, inner, cover_tol):
                    continue
                pairs.append((length(inner), outer, inner))
        if not pairs:
            return walls, decisions
        # shortest covered wall first: a tiny stub never decides the fate of a real wall
        _, outer, inner = min(pairs, key=lambda item: item[0])
        others = [w for w in walls if w is not outer and w is not inner]
        parallel = angle_between(outer, inner) <= parallel_deg
        conn_outer = endpoint_connections(outer, others, connect_radius)
        conn_inner = endpoint_connections(inner, others, connect_radius)
        keep_inner = False
        if parallel and rule == "conn_conf":
            keep_inner = conn_inner >= conn_outer and (inner.get("conf") or 0) > (outer.get("conf") or 0)
        elif parallel and rule == "mesh":
            keep_inner = keep_short_by_mesh(outer, inner, support, min_support=min_support, max_overhang=max_overhang)
        elif rule not in ("long", "conn_conf", "mesh"):
            raise ValueError(f"unknown rule {rule!r}")
        dropped = outer if keep_inner else inner
        walls = [w for w in walls if w is not dropped]
        decisions.append(
            {
                "dropped": dropped["id"],
                "kept": (inner if keep_inner else outer)["id"],
                "kind": "parallel" if parallel else "crossing",
                "connections": {outer["id"]: conn_outer, inner["id"]: conn_inner},
            }
        )


# --------------------------------------------------------------------------- stage 1


def align_to_support(walls: list[Wall], support: Any, *, tol_deg: float, half_width: float = 0.1,
                     margin: float = 0.05, min_support: float = 0.05) -> list[str]:
    """Put every near-axis wall on the axis-parallel line with the most mesh behind it.

    The line is searched between the wall's two end coordinates (plus ``margin``) in
    1 cm steps; with no support anywhere the wall is rotated around its midpoint, as in
    ``layout_postprocess.align_to_axes``. Rotating around the midpoint moves the ends of a
    tilted wall off the real plane, and welding then drags the neighbours' corners along.
    """
    changed = []
    for wall in walls:
        if lp.axis_deviation(wall) > tol_deg:
            continue
        horizontal = abs(wall["b"][0] - wall["a"][0]) >= abs(wall["b"][1] - wall["a"][1])
        k = 1 if horizontal else 0                      # the coordinate the axis fixes
        lo, hi = sorted([wall["a"][k], wall["b"][k]])
        best_ratio, best_c = -1.0, (lo + hi) / 2
        steps = int(round((hi - lo + 2 * margin) / 0.01))
        for n in range(steps + 1):
            c = lo - margin + 0.01 * n
            a, b = list(wall["a"]), list(wall["b"])
            a[k] = b[k] = c
            ratio = support.ratio(a, b, half_width=half_width)
            if ratio > best_ratio:
                best_ratio, best_c = ratio, c
        target = best_c if best_ratio >= min_support else (lo + hi) / 2
        if abs(wall["a"][k] - target) > 1e-6 or abs(wall["b"][k] - target) > 1e-6:
            changed.append(wall["id"])
        wall["a"][k] = wall["b"][k] = target
    return changed


def align_and_weld(
    walls: list[Wall],
    *,
    tol_deg: float = 10.0,
    radius: float = 0.15,
    support: Any = None,
) -> tuple[list[Wall], dict]:
    """``layout_postprocess.postprocess``, with the axis line taken from the mesh when given."""
    walls = [dict(w, a=list(w["a"]), b=list(w["b"])) for w in walls]
    if support is None:
        return walls, lp.postprocess(walls, tol_deg=tol_deg, radius=radius)
    clusters = lp.pending_merges(walls, radius)      # corners found before straightening
    aligned = align_to_support(walls, support, tol_deg=tol_deg)
    welded, skipped = lp.apply_merges(walls, clusters)
    return walls, {"aligned_walls": aligned, "welded_corners": welded, "skipped_corners": skipped,
                   "open_corners_left": lp.open_corners(walls, radius)}


# --------------------------------------------------------------------------- stage 3


def _line_frame(w1: Wall, w2: Wall) -> tuple[float, float, float, float]:
    """Unit direction of the longer wall and its anchor point."""
    ref = w1 if length(w1) >= length(w2) else w2
    L = length(ref)
    return (ref["b"][0] - ref["a"][0]) / L, (ref["b"][1] - ref["a"][1]) / L, ref["a"][0], ref["a"][1]


def collinear_pair(w1: Wall, w2: Wall, *, parallel_deg: float, line_tol: float, max_gap: float) -> bool:
    if angle_between(w1, w2) > parallel_deg:
        return False
    ux, uy, ox, oy = _line_frame(w1, w2)
    offsets = [abs(-(p[0] - ox) * uy + (p[1] - oy) * ux) for w in (w1, w2) for p in (w["a"], w["b"])]
    if max(offsets) > line_tol:
        return False
    t1 = sorted((p[0] - ox) * ux + (p[1] - oy) * uy for p in (w1["a"], w1["b"]))
    t2 = sorted((p[0] - ox) * ux + (p[1] - oy) * uy for p in (w2["a"], w2["b"]))
    gap = max(t1[0], t2[0]) - min(t1[1], t2[1])       # negative = the walls overlap
    return gap <= max_gap


def merge_two(w1: Wall, w2: Wall) -> Wall:
    ux, uy, ox, oy = _line_frame(w1, w2)
    points = [w1["a"], w1["b"], w2["a"], w2["b"]]
    ts = [(p[0] - ox) * ux + (p[1] - oy) * uy for p in points]
    # the merged line: length-weighted mean offset of the two walls
    weights = [length(w1)] * 2 + [length(w2)] * 2
    offset = sum(wt * (-(p[0] - ox) * uy + (p[1] - oy) * ux) for wt, p in zip(weights, points)) / sum(weights)
    nx, ny = -uy, ux
    lo, hi = min(ts), max(ts)
    a = [ox + lo * ux + offset * nx, oy + lo * uy + offset * ny]
    b = [ox + hi * ux + offset * nx, oy + hi * uy + offset * ny]
    return {
        **w1,
        "id": f"{w1['id']}+{w2['id']}",
        "a": a,
        "b": b,
        "z_min": min(w1["z_min"], w2["z_min"]),
        "z_max": max(w1["z_max"], w2["z_max"]),
        "conf": max(w1.get("conf") or 0.0, w2.get("conf") or 0.0),
    }


def merge_collinear(
    walls: list[Wall],
    *,
    parallel_deg: float = 1.0,
    line_tol: float = 0.08,
    max_gap: float = 1.0,
) -> tuple[list[Wall], list[dict[str, Any]]]:
    walls = [dict(w) for w in walls]
    merges: list[dict[str, Any]] = []
    changed = True
    while changed:
        changed = False
        for i in range(len(walls)):
            for j in range(i + 1, len(walls)):
                if collinear_pair(walls[i], walls[j], parallel_deg=parallel_deg, line_tol=line_tol, max_gap=max_gap):
                    merged = merge_two(walls[i], walls[j])
                    merges.append({"merged": [walls[i]["id"], walls[j]["id"]], "into": merged["id"]})
                    walls = [w for k, w in enumerate(walls) if k not in (i, j)] + [merged]
                    changed = True
                    break
            if changed:
                break
    return walls, merges


# --------------------------------------------------------------------------- io


def walls_from_prior(entry: dict[str, Any]) -> list[Wall]:
    """Prior entry ``{"walls": quads, "confidences": [...]}`` -> wall dicts."""
    quads = entry["walls"] if isinstance(entry, dict) else entry
    confs = entry.get("confidences") if isinstance(entry, dict) else None
    confs = confs if isinstance(confs, list) and len(confs) == len(quads) else [None] * len(quads)
    walls = []
    for i, (quad, conf) in enumerate(zip(quads, confs)):
        zs = [float(p[2]) for p in quad]
        walls.append(
            {
                "id": f"wall_{i}",
                "a": [float(quad[0][0]), float(quad[0][1])],
                "b": [float(quad[1][0]), float(quad[1][1])],
                "z_min": min(zs),
                "z_max": max(zs),
                "conf": conf,
            }
        )
    return walls


def walls_to_prior(walls: list[Wall]) -> dict[str, Any]:
    quads = []
    for w in walls:
        a, b, z0, z1 = w["a"], w["b"], w["z_min"], w["z_max"]
        quads.append([[a[0], a[1], z0], [b[0], b[1], z0], [a[0], a[1], z1], [b[0], b[1], z1]])
    return {"walls": quads, "confidences": [w.get("conf") for w in walls], "ids": [w["id"] for w in walls]}


STAGES = ("dedup", "align_weld", "merge")


def run_pipeline(
    walls: list[Wall],
    stages: tuple[str, ...] = STAGES,
    params: dict | None = None,
    support: Any = None,
) -> tuple[list[Wall], dict]:
    """``support``: a mesh_support.SceneSupport, needed by the ``mesh`` dedup rule."""
    params = params or {}
    report: dict[str, Any] = {}
    for stage in stages:
        if stage == "dedup":
            walls, report["dedup"] = remove_covered(walls, support=support, **params.get("dedup", {}))
        elif stage == "align_weld":
            walls, report["align_weld"] = align_and_weld(walls, support=support, **params.get("align_weld", {}))
        elif stage == "merge":
            walls, report["merge"] = merge_collinear(walls, **params.get("merge", {}))
        else:
            raise ValueError(f"unknown stage {stage!r}")
    return walls, report


# --------------------------------------------------------------------------- mesh evidence


def overhang_support(outer: Wall, inner: Wall, support: Any, slack: float = 0.15) -> tuple[float, float]:
    """Mesh support of ``outer`` where ``inner`` covers it, and where it overhangs ``inner``.

    Returns (overlap ratio, overhang ratio); overhang is length-weighted over both ends and
    ignores the first ``slack`` metres past ``inner``'s ends. Overhang 0.0 with no overhang.
    """
    ax, ay = outer["a"]
    L = length(outer)
    ux, uy = (outer["b"][0] - ax) / L, (outer["b"][1] - ay) / L
    ts = sorted((p[0] - ax) * ux + (p[1] - ay) * uy for p in (inner["a"], inner["b"]))
    lo, hi = max(0.0, ts[0]), min(L, ts[1])

    def at(t: float) -> list[float]:
        return [ax + t * ux, ay + t * uy]

    overlap = support.ratio(at(lo), at(hi)) if hi - lo > 0.05 else 0.0
    pieces = [(0.0, lo - slack), (hi + slack, L)]
    total = weighted = 0.0
    for t0, t1 in pieces:
        if t1 - t0 > 0.1:
            total += t1 - t0
            weighted += (t1 - t0) * support.ratio(at(t0), at(t1))
    return overlap, (weighted / total if total else float("nan"))

