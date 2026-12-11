"""Fuse exploratory wall evidence into small topology-edit proposals.

The layout agent sees many coarse plane/point detections.  This module keeps
those detections out of durable wall memory until several sources agree and a
candidate changes the current perimeter topology.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

LINE_MERGE_DISTANCE = 0.18
ENDPOINT_SNAP_DISTANCE = 0.24
MIN_SEGMENT_LENGTH = 0.35
MAX_SUPPORT_GAP = 0.32
FOUND_DISTANCE = 0.16
FOUND_COVERAGE = 0.78
STRONG_SEGMENT_SCORE = 2.2
SUPPORTING_SEGMENT_SCORE = 1.9
PARTIAL_BOUNDARY_GAP = 0.75
PARTIAL_MIN_PARALLEL_OFFSET = 0.25
PARTIAL_PARALLEL_OFFSET = 1.0
PARTIAL_COMPANION_GAP = 0.35
BOUNDARY_STUB_MAX_LENGTH = 1.2
BOUNDARY_STUB_MAX_GAP = 0.3
SUPPORTING_HINT_HALF_LENGTH = 0.75


@dataclass
class LineSeed:
    axis: str
    coordinate: float
    source: str
    source_id: str
    strength: float
    rough_interval: tuple[float, float] | None = None


@dataclass
class FusedSegment:
    axis: str
    coordinate: float
    interval: tuple[float, float]
    sources: set[str] = field(default_factory=set)
    source_ids: list[str] = field(default_factory=list)
    source_strengths: dict[str, float] = field(default_factory=dict)
    semantic_wall_points: int = 0
    semantic_interval: tuple[float, float] | None = None
    door_labels: list[str] = field(default_factory=list)
    interval_from_fallback: bool = False
    score: float = 0.0

    @property
    def endpoints(self) -> list[list[float]]:
        lo, hi = self.interval
        if self.axis == "x":
            return [[self.coordinate, lo], [self.coordinate, hi]]
        return [[lo, self.coordinate], [hi, self.coordinate]]


def build_topology_candidate_digest(
    *,
    mesh_path: str | Path,
    axis_result: dict[str, Any],
    potential_result: dict[str, Any],
    object_bbox_result: dict[str, Any],
    segmentation_result: dict[str, Any],
    wall_memory: dict[str, Any],
    predictions_path: str | Path | None = None,
    max_proposals: int = 2,
) -> dict[str, Any]:
    """Return only strong, unexplained topology edits for the current layout."""

    current_walls = _memory_walls(wall_memory)
    seeds = _collect_seeds(axis_result, potential_result)
    if not seeds:
        return {"status": "no_candidates", "reason": "candidate tools returned no usable lines"}

    segments = _fuse_seeds(
        seeds,
        fallback_intervals=_fallback_axis_intervals(
            current_walls,
            potential_result=potential_result,
            segmentation_result=segmentation_result,
            mesh_path=mesh_path,
        ),
    )
    if not segments:
        return {"status": "no_candidates", "reason": "candidate tools returned no usable lines"}
    _attach_object_evidence(segments, object_bbox_result)
    _attach_segmentation_evidence(segments, segmentation_result)
    for segment in segments:
        segment.score = _segment_score(segment)

    unexplained = [
        segment
        for segment in segments
        if segment.score >= STRONG_SEGMENT_SCORE
        and not _segment_is_covered(segment.endpoints, current_walls)
    ]
    supporting = [
        segment
        for segment in segments
        if segment.score >= SUPPORTING_SEGMENT_SCORE
        and not _segment_is_covered(segment.endpoints, current_walls)
    ]
    uncovered = [
        segment
        for segment in segments
        if not _segment_is_covered(segment.endpoints, current_walls)
    ]
    if not current_walls:
        proposals = _build_unanchored_region_proposals(
            unexplained,
            supporting,
            uncovered,
            max_proposals=max_proposals,
        )
    else:
        proposals = _build_path_replacement_proposals(unexplained, current_walls)
        if not proposals:
            proposals = _build_investigation_region_proposals(
                unexplained,
                supporting,
                uncovered,
                current_walls,
            )
    proposals = sorted(proposals, key=lambda item: float(item["priority"]), reverse=True)
    proposals = proposals[: max(1, int(max_proposals))]

    if not proposals:
        return {
            "status": "no_unexplained_topology",
            "candidate_segment_count": len(segments),
            "unexplained_segment_count": len(unexplained),
        }
    return {
        "status": "proposals",
        "candidate_segment_count": len(segments),
        "unexplained_segment_count": len(unexplained),
        "proposals": proposals,
    }


def proposal_is_already_found(proposal: dict[str, Any], wall_memory: dict[str, Any]) -> bool:
    """Whether every proposed path segment is represented in wall memory."""

    walls = _memory_walls(wall_memory)
    proposed = proposal.get("proposed_path")
    segments = proposed.get("segments") if isinstance(proposed, dict) else None
    if not isinstance(segments, list) or not segments:
        return False
    return all(
        isinstance(segment, dict)
        and isinstance(segment.get("endpoints"), list)
        and _segment_is_covered(segment["endpoints"], walls)
        for segment in segments
    )


def overlays_for_candidate_digest(
    wall_memory: dict[str, Any],
    proposals: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build current/proposed overlays for a single top-down checkpoint image."""

    affected = {
        wall_id
        for proposal in proposals
        for wall_id in proposal.get("affected_wall_ids", [])
        if isinstance(wall_id, str)
    }
    overlays: list[dict[str, Any]] = []
    for wall in _memory_walls(wall_memory):
        overlays.append(
            {
                "id": str(wall["wall_id"]),
                "label": f"CURRENT {wall['wall_id']}",
                "left": wall["endpoints"][0],
                "right": wall["endpoints"][1],
                "z_min": wall["z_min"],
                "z_max": wall["z_max"],
                "color": "#cc3333" if wall["wall_id"] in affected else "#777777",
            }
        )
    for proposal in proposals:
        for index, segment in enumerate(proposal["proposed_path"]["segments"]):
            overlays.append(
                {
                    "id": f"{proposal['proposal_id']}_segment_{index}",
                    "label": f"PROPOSED {proposal['proposal_id']} {index + 1}",
                    "left": segment["endpoints"][0],
                    "right": segment["endpoints"][1],
                    "z_min": segment.get("z_min", 0.0),
                    "z_max": segment.get("z_max", 2.2),
                    "color": "#00aabb",
                    "proposal_id": proposal["proposal_id"],
                    "segment_id": segment.get("segment_id")
                    or segment.get("role")
                    or f"segment_{index}",
                }
            )
    return overlays


def _collect_seeds(
    axis_result: dict[str, Any],
    potential_result: dict[str, Any],
) -> list[LineSeed]:
    analysis = axis_result.get("analysis") if isinstance(axis_result.get("analysis"), dict) else axis_result
    seeds: list[LineSeed] = []
    for axis, key in (("x", "xplanes_top"), ("y", "yplanes_top")):
        candidates = analysis.get(key) if isinstance(analysis, dict) else None
        values = [item for item in candidates or [] if isinstance(item, dict)]
        max_score = max((float(item.get("score") or 0.0) for item in values), default=1.0)
        for item in values:
            coordinate = item.get("coordinate")
            if not isinstance(coordinate, int | float):
                continue
            seeds.append(
                LineSeed(
                    axis=axis,
                    coordinate=float(coordinate),
                    source="axis",
                    source_id=str(item.get("id") or f"{axis}_candidate"),
                    strength=float(item.get("score") or 0.0) / max(max_score, 1e-9),
                )
            )

    ranked = potential_result.get("ranked_candidates")
    if not isinstance(ranked, list):
        ranked = []
    max_score = max(
        (float(item.get("score") or 0.0) for item in ranked if isinstance(item, dict)),
        default=1.0,
    )
    for item in ranked:
        if not isinstance(item, dict):
            continue
        normal = item.get("dominant_normal_deg")
        candidate = item.get("candidate_point")
        center = candidate.get("center_xy") if isinstance(candidate, dict) else None
        if not isinstance(normal, int | float) or not _is_xy(center):
            continue
        axis = _axis_from_normal(float(normal))
        if axis is None:
            continue
        coordinate = float(center[0] if axis == "x" else center[1])
        rough_interval = _interval_from_endpoints(axis, item.get("approx_endpoints"))
        seeds.append(
            LineSeed(
                axis=axis,
                coordinate=coordinate,
                source="potential",
                source_id=str(candidate.get("id") or f"potential_{item.get('rank')}"),
                strength=float(item.get("score") or 0.0) / max(max_score, 1e-9),
                rough_interval=rough_interval,
            )
        )
    return seeds


def _axis_from_normal(normal_deg: float) -> str | None:
    angle = float(normal_deg) % 180.0
    if min(abs(angle), abs(angle - 180.0)) <= 15.0:
        return "x"
    if abs(angle - 90.0) <= 15.0:
        return "y"
    return None


def _fuse_seeds(
    seeds: list[LineSeed],
    *,
    fallback_intervals: dict[str, tuple[float, float]],
) -> list[FusedSegment]:
    clusters: list[list[LineSeed]] = []
    for seed in sorted(seeds, key=lambda item: (item.axis, item.coordinate)):
        cluster = next(
            (
                existing
                for existing in clusters
                if existing[0].axis == seed.axis
                and abs(np.median([item.coordinate for item in existing]) - seed.coordinate)
                <= LINE_MERGE_DISTANCE
            ),
            None,
        )
        if cluster is None:
            clusters.append([seed])
        else:
            cluster.append(seed)

    fused: list[FusedSegment] = []
    for cluster in clusters:
        axis = cluster[0].axis
        seed_coordinate = float(np.median([item.coordinate for item in cluster]))
        coordinate = seed_coordinate
        rough_intervals = [item.rough_interval for item in cluster if item.rough_interval is not None]
        if rough_intervals:
            intervals = _merge_intervals(rough_intervals, max_gap=MAX_SUPPORT_GAP)
        elif axis in fallback_intervals:
            intervals = [fallback_intervals[axis]]
        else:
            continue
        for interval in intervals:
            if interval[1] - interval[0] < MIN_SEGMENT_LENGTH:
                continue
            segment = FusedSegment(
                axis=axis,
                coordinate=coordinate,
                interval=interval,
                sources={item.source for item in cluster},
                source_ids=[item.source_id for item in cluster],
                interval_from_fallback=not bool(rough_intervals),
            )
            for source in segment.sources:
                segment.source_strengths[source] = max(
                    item.strength for item in cluster if item.source == source
                )
            fused.append(segment)
    return _deduplicate_segments(fused)


def _attach_object_evidence(
    segments: list[FusedSegment],
    object_bbox_result: dict[str, Any],
) -> None:
    payload = object_bbox_result.get("object_bboxes")
    bboxes = payload.get("bboxes") if isinstance(payload, dict) else None
    for item in bboxes or []:
        if not isinstance(item, dict) or item.get("class_name") not in {"door", "window"}:
            continue
        bbox = item.get("bbox_xy")
        if not isinstance(bbox, dict):
            continue
        width = float(bbox["x_max"]) - float(bbox["x_min"])
        height = float(bbox["y_max"]) - float(bbox["y_min"])
        object_axis = "x" if width <= height * 0.35 else "y" if height <= width * 0.35 else None
        if object_axis is None:
            continue
        coordinate = (
            (float(bbox["x_min"]) + float(bbox["x_max"])) / 2.0
            if object_axis == "x"
            else (float(bbox["y_min"]) + float(bbox["y_max"])) / 2.0
        )
        interval = (
            (float(bbox["y_min"]), float(bbox["y_max"]))
            if object_axis == "x"
            else (float(bbox["x_min"]), float(bbox["x_max"]))
        )
        for segment in segments:
            if (
                segment.axis == object_axis
                and abs(segment.coordinate - coordinate) <= LINE_MERGE_DISTANCE
                and _interval_overlap(segment.interval, interval) > 0.0
            ):
                segment.sources.add("object_bbox")
                segment.door_labels.append(str(item.get("label") or item.get("class_name")))


def _attach_segmentation_evidence(
    segments: list[FusedSegment],
    segmentation_result: dict[str, Any],
) -> None:
    payload = segmentation_result.get("segmentation")
    components = payload.get("wall_axis_components") if isinstance(payload, dict) else None
    for segment in segments:
        matches = [
            item
            for item in components or []
            if isinstance(item, dict)
            and item.get("axis") == segment.axis
            and isinstance(item.get("coordinate"), int | float)
            and abs(float(item["coordinate"]) - segment.coordinate) <= LINE_MERGE_DISTANCE
            and isinstance(item.get("support_interval"), list)
            and len(item["support_interval"]) == 2
            and _interval_overlap(
                segment.interval,
                (
                    float(item["support_interval"][0]),
                    float(item["support_interval"][1]),
                ),
            )
            > 0.0
        ]
        if not matches:
            continue
        best = min(
            matches,
            key=lambda item: (
                abs(float(item["coordinate"]) - segment.coordinate),
                -int(item.get("point_count") or 0),
            ),
        )
        segment.semantic_wall_points = int(best.get("point_count") or 0)
        if segment.semantic_wall_points >= 120:
            segment.sources.add("segmentation")
            semantic_interval = (
                float(best["support_interval"][0]),
                float(best["support_interval"][1]),
            )
            segment.semantic_interval = semantic_interval
            clipped = (
                max(segment.interval[0], semantic_interval[0]),
                min(segment.interval[1], semantic_interval[1]),
            )
            if (
                segment.interval_from_fallback
                and clipped[1] - clipped[0] >= MIN_SEGMENT_LENGTH
            ):
                segment.interval = clipped


def _segment_score(segment: FusedSegment) -> float:
    score = 0.0
    score += 1.5 * segment.source_strengths.get("axis", 0.0)
    score += 1.8 * segment.source_strengths.get("potential", 0.0)
    if "segmentation" in segment.sources:
        score += 1.2
    if "object_bbox" in segment.sources:
        score += 1.7
    if len(segment.sources) >= 3:
        score += 0.8
    return round(score, 4)


def _build_path_replacement_proposals(
    candidates: list[FusedSegment],
    walls: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    proposals: list[dict[str, Any]] = []
    verticals = [item for item in candidates if item.axis == "x"]
    horizontals = [item for item in candidates if item.axis == "y"]
    for vertical in verticals:
        for horizontal in horizontals:
            corner = [vertical.coordinate, horizontal.coordinate]
            if not _point_in_segment_interval(corner, vertical, ENDPOINT_SNAP_DISTANCE):
                continue
            if not _point_in_segment_interval(corner, horizontal, ENDPOINT_SNAP_DISTANCE):
                continue
            for horizontal_wall in _axis_walls(walls, "y"):
                anchor_vertical = [vertical.coordinate, horizontal_wall["coordinate"]]
                if not _point_on_wall(anchor_vertical, horizontal_wall, ENDPOINT_SNAP_DISTANCE):
                    continue
                if not _point_in_segment_interval(
                    anchor_vertical, vertical, ENDPOINT_SNAP_DISTANCE
                ):
                    continue
                for vertical_wall in _axis_walls(walls, "x"):
                    if vertical_wall["wall_id"] == horizontal_wall["wall_id"]:
                        continue
                    anchor_horizontal = [vertical_wall["coordinate"], horizontal.coordinate]
                    if not _point_on_wall(
                        anchor_horizontal, vertical_wall, ENDPOINT_SNAP_DISTANCE
                    ):
                        continue
                    if not _point_in_segment_interval(
                        anchor_horizontal, horizontal, ENDPOINT_SNAP_DISTANCE
                    ):
                        continue
                    current_corner = [
                        vertical_wall["coordinate"],
                        horizontal_wall["coordinate"],
                    ]
                    if not _point_on_wall(
                        current_corner, horizontal_wall, ENDPOINT_SNAP_DISTANCE
                    ) or not _point_on_wall(
                        current_corner, vertical_wall, ENDPOINT_SNAP_DISTANCE
                    ):
                        continue
                    width = abs(float(current_corner[0]) - float(corner[0]))
                    height = abs(float(current_corner[1]) - float(corner[1]))
                    if width < MIN_SEGMENT_LENGTH or height < MIN_SEGMENT_LENGTH:
                        continue
                    if _same_point(current_corner, corner, ENDPOINT_SNAP_DISTANCE):
                        continue
                    proposal_id = (
                        f"topology_{horizontal_wall['wall_id']}_{vertical_wall['wall_id']}"
                    )
                    evidence = sorted(vertical.sources | horizontal.sources)
                    priority = min(
                        0.99,
                        0.42
                        + 0.07 * len(evidence)
                        + 0.05 * (vertical.score + horizontal.score),
                    )
                    proposals.append(
                        {
                            "proposal_id": proposal_id,
                            "type": "replace_boundary_path",
                            "priority": round(priority, 3),
                            "anchors": {
                                "start": _round_point(anchor_vertical),
                                "end": _round_point(anchor_horizontal),
                            },
                            "current_path": {
                                "points": [
                                    _round_point(anchor_vertical),
                                    _round_point(current_corner),
                                    _round_point(anchor_horizontal),
                                ],
                                "wall_ids": [
                                    horizontal_wall["wall_id"],
                                    vertical_wall["wall_id"],
                                ],
                            },
                            "proposed_path": {
                                "points": [
                                    _round_point(anchor_vertical),
                                    _round_point(corner),
                                    _round_point(anchor_horizontal),
                                ],
                                "segments": [
                                    _proposal_segment(
                                        vertical,
                                        anchor_vertical,
                                        corner,
                                    ),
                                    _proposal_segment(
                                        horizontal,
                                        corner,
                                        anchor_horizontal,
                                    ),
                                ],
                            },
                            "affected_wall_ids": [
                                horizontal_wall["wall_id"],
                                vertical_wall["wall_id"],
                            ],
                            "evidence_sources": evidence,
                            "topology_reason": (
                                "A supported two-segment candidate path connects two points on "
                                "the current perimeter and replaces its existing corner path."
                            ),
                            "verification_request": (
                                "Render this corner as one region with both proposed segments and "
                                "the affected current walls. Decide which path matches the room "
                                "boundary and assess all visible endpoints/connections."
                            ),
                        }
                    )
    return _deduplicate_proposals(proposals)


def _build_investigation_region_proposals(
    strong_candidates: list[FusedSegment],
    supporting_candidates: list[FusedSegment],
    all_uncovered_candidates: list[FusedSegment],
    walls: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Promote rough boundary-adjacent segments even before an exact path is known."""

    ranked: list[
        tuple[float, FusedSegment, list[FusedSegment], list[str], str]
    ] = []
    for primary in strong_candidates:
        (
            affected,
            boundary_gap,
            parallel_offset,
            investigation_kind,
        ) = _nearby_boundary_walls(primary, walls)
        if not affected:
            continue
        companions = sorted(
            (
                candidate
                for candidate in supporting_candidates
                if candidate is not primary
                and candidate.axis != primary.axis
                and _segments_meet(primary, candidate, PARTIAL_COMPANION_GAP)
                and not _segment_is_near_current_line(candidate, walls, 0.25)
            ),
            key=lambda item: item.score,
            reverse=True,
        )[:1]
        weak_returns = (
            _find_weak_return_hints(
                primary,
                all_uncovered_candidates,
                walls,
            )
            if investigation_kind == "parallel_boundary_correction"
            and not companions
            else []
        )
        topology_score = primary.score
        topology_score += 0.9 if companions else 0.0
        topology_score += 0.35 if weak_returns else 0.0
        topology_score += max(0.0, 0.7 - boundary_gap)
        topology_score += max(0.0, 0.5 - 0.35 * parallel_offset)
        ranked.append(
            (
                topology_score,
                primary,
                [*companions, *weak_returns],
                affected,
                investigation_kind,
            )
        )

    proposals: list[dict[str, Any]] = []
    used_primary_lines: set[tuple[str, int]] = set()
    for topology_score, primary, companions, affected, investigation_kind in sorted(
        ranked,
        key=lambda item: item[0],
        reverse=True,
    ):
        line_key = (primary.axis, round(primary.coordinate / LINE_MERGE_DISTANCE))
        if line_key in used_primary_lines:
            continue
        used_primary_lines.add(line_key)
        strong_companions = [
            segment
            for segment in companions
            if segment.score >= SUPPORTING_SEGMENT_SCORE
        ]
        weak_returns = [
            segment
            for segment in companions
            if segment.score < SUPPORTING_SEGMENT_SCORE
        ]
        region_segments = [primary, *companions]
        primary_endpoints = (
            _semantic_supported_endpoints(primary)
            if investigation_kind == "parallel_boundary_correction"
            else primary.endpoints
        )
        if strong_companions:
            primary_endpoints = _primary_endpoints_to_companion(
                primary,
                strong_companions[0],
                walls,
            )
        evidence = sorted(
            {
                source
                for segment in region_segments
                for source in segment.sources
            }
        )
        proposal_id = (
            f"investigate_{primary.axis}_{abs(primary.coordinate):.2f}"
            .replace(".", "_")
        )
        priority = min(0.97, 0.48 + 0.06 * topology_score)
        if investigation_kind == "boundary_stub":
            priority = min(priority, 0.69)
        proposals.append(
            {
                "proposal_id": proposal_id,
                "type": "investigate_candidate_region",
                "investigation_kind": investigation_kind,
                "priority": round(priority, 3),
                "anchors": None,
                "current_path": {
                    "wall_ids": affected,
                    "points": None,
                },
                "proposed_path": {
                    "points": None,
                    "segments": [
                        _investigation_segment(
                            primary,
                            role="primary",
                            endpoints=primary_endpoints,
                        ),
                        *[
                            _investigation_segment(
                                segment,
                                role="supporting_hint",
                                endpoints=_localized_supporting_endpoints(
                                    primary,
                                    segment,
                                ),
                            )
                            for segment in strong_companions
                        ],
                        *[
                            _investigation_segment(
                                segment,
                                role="weak_return_hint",
                                endpoints=_weak_return_hint_endpoints(
                                    primary,
                                    segment,
                                    walls,
                                ),
                            )
                            for segment in weak_returns
                        ],
                    ],
                },
                "affected_wall_ids": affected,
                "evidence_sources": evidence,
                "endpoints_are_approximate": True,
                "endpoint_uncertainty_m": 0.6,
                "topology_reason": (
                    "A strong unexplained wall line lies near the current boundary, but the "
                    "available tool endpoints do not yet form an exact replacement path."
                ),
                "verification_request": (
                    "Investigate this local region without assuming the shown endpoints are exact. "
                    "Verify the primary wall line, inspect both ends for a perpendicular return, "
                    "and adjust, extend, or shorten all candidate endpoints from room views."
                ),
            }
        )
    deduplicated = _deduplicate_proposals(proposals)
    primary_correction = next(
        (
            proposal
            for proposal in deduplicated
            if proposal.get("investigation_kind")
            == "parallel_boundary_correction"
        ),
        None,
    )
    secondary_stub = next(
        (
            proposal
            for proposal in deduplicated
            if proposal.get("investigation_kind") == "boundary_stub"
        ),
        None,
    )
    selected = [primary_correction] if primary_correction is not None else []
    if secondary_stub is not None:
        selected.append(secondary_stub)
    if not selected:
        selected = deduplicated[:1]
    return selected


def _build_unanchored_region_proposals(
    strong_candidates: list[FusedSegment],
    supporting_candidates: list[FusedSegment],
    all_uncovered_candidates: list[FusedSegment],
    *,
    max_proposals: int = 2,
) -> list[dict[str, Any]]:
    """Promote strong tool-agreed lines when wall memory is still empty."""

    pool = list(strong_candidates)
    if not pool:
        pool = list(supporting_candidates)
    if not pool:
        pool = sorted(
            all_uncovered_candidates,
            key=lambda item: item.score,
            reverse=True,
        )
    proposals: list[dict[str, Any]] = []
    used_primary_lines: set[tuple[str, int]] = set()
    for primary in sorted(pool, key=lambda item: item.score, reverse=True):
        line_key = (primary.axis, round(primary.coordinate / LINE_MERGE_DISTANCE))
        if line_key in used_primary_lines:
            continue
        used_primary_lines.add(line_key)
        companions = sorted(
            (
                candidate
                for candidate in supporting_candidates
                if candidate is not primary
                and candidate.axis != primary.axis
                and _segments_meet(primary, candidate, PARTIAL_COMPANION_GAP)
            ),
            key=lambda item: item.score,
            reverse=True,
        )[:1]
        region_segments = [primary, *companions]
        evidence = sorted(
            {
                source
                for segment in region_segments
                for source in segment.sources
            }
        )
        proposal_id = (
            f"investigate_{primary.axis}_{abs(primary.coordinate):.2f}"
            .replace(".", "_")
        )
        proposals.append(
            {
                "proposal_id": proposal_id,
                "type": "investigate_candidate_region",
                "investigation_kind": "unanchored_seed",
                "priority": round(min(0.97, 0.50 + 0.08 * primary.score), 3),
                "anchors": None,
                "current_path": {
                    "wall_ids": [],
                    "points": None,
                },
                "proposed_path": {
                    "points": None,
                    "segments": [
                        _investigation_segment(primary, role="primary"),
                        *[
                            _investigation_segment(
                                segment,
                                role="supporting_hint",
                                endpoints=_localized_supporting_endpoints(
                                    primary,
                                    segment,
                                ),
                            )
                            for segment in companions
                        ],
                    ],
                },
                "affected_wall_ids": [],
                "evidence_sources": evidence,
                "endpoints_are_approximate": True,
                "endpoint_uncertainty_m": 0.6,
                "topology_reason": (
                    "No current wall geometry was available in wall_candidates.json, so this is a "
                    "strong tool-agreed wall line to investigate and record as a candidate."
                ),
                "verification_request": (
                    "Investigate this wall line and record it. Treat endpoints as approximate. "
                    "Inspect both ends for a perpendicular return, then write the supported "
                    "segments into wall_candidates.json."
                ),
            }
        )
        if len(proposals) >= max(1, int(max_proposals)):
            break
    return _deduplicate_proposals(proposals)


def _investigation_segment(
    segment: FusedSegment,
    *,
    role: str,
    endpoints: list[list[float]] | None = None,
) -> dict[str, Any]:
    selected_endpoints = endpoints or segment.endpoints
    return {
        **_proposal_segment(
            segment,
            selected_endpoints[0],
            selected_endpoints[1],
        ),
        "role": role,
        "segment_id": role,
        "endpoints_are_approximate": True,
        "endpoint_uncertainty_m": 0.6,
    }


def _find_weak_return_hints(
    primary: FusedSegment,
    candidates: list[FusedSegment],
    walls: list[dict[str, Any]],
) -> list[FusedSegment]:
    """Find a low-score orthogonal line that can explain a short boundary return."""

    parallel_walls = [
        wall
        for wall in _axis_walls(walls, primary.axis)
        if PARTIAL_MIN_PARALLEL_OFFSET
        <= abs(wall["coordinate"] - primary.coordinate)
        <= PARTIAL_PARALLEL_OFFSET
    ]
    if not parallel_walls:
        return []
    matching: list[tuple[float, FusedSegment]] = []
    for candidate in candidates:
        if (
            candidate is primary
            or candidate.axis == primary.axis
            or candidate.score >= SUPPORTING_SEGMENT_SCORE
            or "axis" not in candidate.sources
            or not _segments_meet(primary, candidate, 0.3)
        ):
            continue
        bridge_wall = _return_bridge_wall(primary, candidate, parallel_walls)
        if bridge_wall is None:
            continue
        endpoint_distance = min(
            abs(candidate.coordinate - primary.interval[0]),
            abs(candidate.coordinate - primary.interval[1]),
        )
        matching.append((endpoint_distance - 0.1 * candidate.score, candidate))
    matching.sort(key=lambda item: item[0])
    return [matching[0][1]] if matching else []


def _return_bridge_wall(
    primary: FusedSegment,
    return_hint: FusedSegment,
    parallel_walls: list[dict[str, Any]],
) -> dict[str, Any] | None:
    hint_interval = return_hint.semantic_interval or return_hint.interval
    return next(
        (
            wall
            for wall in sorted(
                parallel_walls,
                key=lambda item: abs(item["coordinate"] - primary.coordinate),
            )
            if (
                hint_interval[0] - PARTIAL_COMPANION_GAP
                <= wall["coordinate"]
                <= hint_interval[1] + PARTIAL_COMPANION_GAP
                and hint_interval[0] - PARTIAL_COMPANION_GAP
                <= primary.coordinate
                <= hint_interval[1] + PARTIAL_COMPANION_GAP
            )
        ),
        None,
    )


def _weak_return_hint_endpoints(
    primary: FusedSegment,
    return_hint: FusedSegment,
    walls: list[dict[str, Any]],
) -> list[list[float]]:
    parallel_walls = [
        wall
        for wall in _axis_walls(walls, primary.axis)
        if PARTIAL_MIN_PARALLEL_OFFSET
        <= abs(wall["coordinate"] - primary.coordinate)
        <= PARTIAL_PARALLEL_OFFSET
    ]
    bridge_wall = _return_bridge_wall(primary, return_hint, parallel_walls)
    if bridge_wall is None:
        return return_hint.endpoints
    outer = float(bridge_wall["coordinate"])
    inner = float(primary.coordinate)
    if return_hint.axis == "x":
        return [
            _round_point([return_hint.coordinate, outer]),
            _round_point([return_hint.coordinate, inner]),
        ]
    return [
        _round_point([outer, return_hint.coordinate]),
        _round_point([inner, return_hint.coordinate]),
    ]


def _localized_supporting_endpoints(
    primary: FusedSegment,
    supporting: FusedSegment,
) -> list[list[float]]:
    """Show an orthogonal hint locally instead of implying its full rough extent."""

    center = primary.coordinate
    interval = (
        center - SUPPORTING_HINT_HALF_LENGTH,
        center + SUPPORTING_HINT_HALF_LENGTH,
    )
    if supporting.axis == "x":
        return [
            _round_point([supporting.coordinate, interval[0]]),
            _round_point([supporting.coordinate, interval[1]]),
        ]
    return [
        _round_point([interval[0], supporting.coordinate]),
        _round_point([interval[1], supporting.coordinate]),
    ]


def _primary_endpoints_to_companion(
    primary: FusedSegment,
    companion: FusedSegment,
    walls: list[dict[str, Any]],
) -> list[list[float]]:
    """Localize a rough primary between a boundary and its strong return hint."""

    perpendicular_axis = "y" if primary.axis == "x" else "x"
    boundary_walls = sorted(
        _axis_walls(walls, perpendicular_axis),
        key=lambda wall: min(
            abs(wall["coordinate"] - primary.interval[0]),
            abs(wall["coordinate"] - primary.interval[1]),
        ),
    )
    if not boundary_walls:
        return primary.endpoints
    boundary_coordinate = float(boundary_walls[0]["coordinate"])
    return_coordinate = float(companion.coordinate)
    if primary.axis == "x":
        return [
            _round_point([primary.coordinate, boundary_coordinate]),
            _round_point([primary.coordinate, return_coordinate]),
        ]
    return [
        _round_point([boundary_coordinate, primary.coordinate]),
        _round_point([return_coordinate, primary.coordinate]),
    ]


def _semantic_supported_endpoints(
    segment: FusedSegment,
) -> list[list[float]]:
    """Prefer the nearest semantic line extent over a short local density fragment."""

    if (
        segment.semantic_interval is None
        or _interval_length(segment.semantic_interval) < MIN_SEGMENT_LENGTH
    ):
        return segment.endpoints
    lo, hi = segment.semantic_interval
    if segment.axis == "x":
        return [
            _round_point([segment.coordinate, lo]),
            _round_point([segment.coordinate, hi]),
        ]
    return [
        _round_point([lo, segment.coordinate]),
        _round_point([hi, segment.coordinate]),
    ]


def _nearby_boundary_walls(
    segment: FusedSegment,
    walls: list[dict[str, Any]],
) -> tuple[list[str], float, float, str]:
    parallel_walls: list[str] = []
    perpendicular_walls: list[str] = []
    stub_perpendicular_walls: list[str] = []
    boundary_gap = math.inf
    stub_boundary_gap = math.inf
    parallel_offset = math.inf
    near_duplicate_parallel = False
    # Topology relevance must come from the local candidate support. A long
    # semantic component may belong to furniture or a different parallel wall;
    # it can refine display endpoints only after the region has been selected.
    support_interval = segment.interval
    for wall in _axis_walls(walls, segment.axis):
        offset = abs(wall["coordinate"] - segment.coordinate)
        overlap = _interval_overlap(wall["interval"], support_interval)
        if offset < PARTIAL_MIN_PARALLEL_OFFSET and overlap > 0.0:
            near_duplicate_parallel = True
        if (
            PARTIAL_MIN_PARALLEL_OFFSET <= offset <= PARTIAL_PARALLEL_OFFSET
            and overlap > 0.0
        ):
            parallel_offset = min(parallel_offset, offset)
            parallel_walls.append(str(wall["wall_id"]))
    perpendicular_axis = "y" if segment.axis == "x" else "x"
    for wall in _axis_walls(walls, perpendicular_axis):
        for endpoint in segment.endpoints:
            gap = _point_to_wall_distance(endpoint, wall)
            boundary_gap = min(boundary_gap, gap)
            if gap <= PARTIAL_BOUNDARY_GAP:
                perpendicular_walls.append(str(wall["wall_id"]))
        for endpoint in segment.endpoints:
            gap = _point_to_wall_distance(endpoint, wall)
            stub_boundary_gap = min(stub_boundary_gap, gap)
            if gap <= BOUNDARY_STUB_MAX_GAP:
                stub_perpendicular_walls.append(str(wall["wall_id"]))
    if not math.isfinite(boundary_gap):
        boundary_gap = PARTIAL_BOUNDARY_GAP + 1.0
    if not math.isfinite(parallel_offset):
        parallel_offset = PARTIAL_PARALLEL_OFFSET + 1.0
    if (
        parallel_walls
        and perpendicular_walls
        and boundary_gap <= PARTIAL_BOUNDARY_GAP
    ):
        return (
            list(dict.fromkeys([*parallel_walls, *perpendicular_walls])),
            boundary_gap,
            parallel_offset,
            "parallel_boundary_correction",
        )
    support_length = _interval_length(segment.interval)
    if (
        not near_duplicate_parallel
        and stub_perpendicular_walls
        and stub_boundary_gap <= BOUNDARY_STUB_MAX_GAP
        and support_length <= BOUNDARY_STUB_MAX_LENGTH
    ):
        return (
            list(dict.fromkeys(stub_perpendicular_walls)),
            stub_boundary_gap,
            parallel_offset,
            "boundary_stub",
        )
    return [], boundary_gap, parallel_offset, "not_boundary_relevant"


def _segments_meet(
    first: FusedSegment,
    second: FusedSegment,
    tolerance: float,
) -> bool:
    if first.axis == second.axis:
        return False
    vertical = first if first.axis == "x" else second
    horizontal = second if first.axis == "x" else first
    corner = [vertical.coordinate, horizontal.coordinate]
    return (
        _point_in_segment_interval(corner, vertical, tolerance)
        and _point_in_segment_interval(corner, horizontal, tolerance)
    )


def _segment_is_near_current_line(
    segment: FusedSegment,
    walls: list[dict[str, Any]],
    tolerance: float,
) -> bool:
    support_interval = segment.semantic_interval or segment.interval
    return any(
        abs(wall["coordinate"] - segment.coordinate) <= tolerance
        and _interval_overlap(wall["interval"], support_interval) > 0.0
        for wall in _axis_walls(walls, segment.axis)
    )


def _point_to_wall_distance(
    point: list[float],
    wall: dict[str, Any],
) -> float:
    cross = point[0] if wall["axis"] == "x" else point[1]
    along = point[1] if wall["axis"] == "x" else point[0]
    cross_distance = abs(cross - wall["coordinate"])
    if wall["interval"][0] <= along <= wall["interval"][1]:
        return cross_distance
    along_distance = min(
        abs(along - wall["interval"][0]),
        abs(along - wall["interval"][1]),
    )
    return math.hypot(cross_distance, along_distance)


def _proposal_segment(
    segment: FusedSegment,
    start: list[float],
    end: list[float],
) -> dict[str, Any]:
    return {
        "endpoints": [_round_point(start), _round_point(end)],
        "score": segment.score,
        "sources": sorted(segment.sources),
        "source_ids": segment.source_ids,
        "semantic_wall_points": segment.semantic_wall_points,
        "semantic_objects": segment.door_labels,
        "z_min": 0.0,
        "z_max": 2.2,
    }


def _memory_walls(memory: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for index, wall in enumerate(memory.get("walls", [])):
        if not isinstance(wall, dict) or wall.get("status") == "rejected":
            continue
        estimate = wall.get("best_estimate")
        if not isinstance(estimate, dict):
            continue
        endpoints = estimate.get("endpoints")
        if not isinstance(endpoints, list) or len(endpoints) != 2:
            if "left" in estimate and "right" in estimate:
                endpoints = [estimate["left"], estimate["right"]]
            else:
                continue
        if not all(_is_xy(point) for point in endpoints):
            continue
        result.append(
            {
                "wall_id": str(wall.get("wall_id") or f"wall_{index}"),
                "status": wall.get("status"),
                "endpoints": [[float(v) for v in point] for point in endpoints],
                "z_min": float(estimate.get("z_min", 0.0)),
                "z_max": float(estimate.get("z_max", 2.2)),
            }
        )
    return result


def _layout_axis_intervals(
    walls: list[dict[str, Any]],
) -> dict[str, tuple[float, float]]:
    points = [
        point
        for wall in walls
        for point in wall.get("endpoints", [])
        if _is_xy(point)
    ]
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    return {
        "x": (min(ys), max(ys)),
        "y": (min(xs), max(xs)),
    }


def _fallback_axis_intervals(
    walls: list[dict[str, Any]],
    *,
    potential_result: dict[str, Any] | None = None,
    segmentation_result: dict[str, Any] | None = None,
    mesh_path: str | Path | None = None,
) -> dict[str, tuple[float, float]]:
    if walls:
        return _layout_axis_intervals(walls)

    xs: list[float] = []
    ys: list[float] = []
    ranked = (
        potential_result.get("ranked_candidates")
        if isinstance(potential_result, dict)
        else None
    )
    for item in ranked or []:
        if not isinstance(item, dict):
            continue
        endpoints = item.get("approx_endpoints")
        if isinstance(endpoints, list):
            for point in endpoints:
                if _is_xy(point):
                    xs.append(float(point[0]))
                    ys.append(float(point[1]))
        candidate = item.get("candidate_point")
        center = candidate.get("center_xy") if isinstance(candidate, dict) else None
        if _is_xy(center):
            xs.append(float(center[0]))
            ys.append(float(center[1]))

    payload = (
        segmentation_result.get("segmentation")
        if isinstance(segmentation_result, dict)
        else None
    )
    components = payload.get("wall_axis_components") if isinstance(payload, dict) else None
    for item in components or []:
        if not isinstance(item, dict):
            continue
        interval = item.get("support_interval")
        coordinate = item.get("coordinate")
        axis = item.get("axis")
        if not isinstance(interval, list | tuple) or len(interval) != 2:
            continue
        lo, hi = float(interval[0]), float(interval[1])
        if axis == "x" and isinstance(coordinate, int | float):
            xs.append(float(coordinate))
            ys.extend([lo, hi])
        elif axis == "y" and isinstance(coordinate, int | float):
            ys.append(float(coordinate))
            xs.extend([lo, hi])

    if mesh_path:
        try:
            from tools.rendering import _mesh_bounds, _read_mesh

            _, mesh = _read_mesh(mesh_path)
            bounds = _mesh_bounds(mesh)
            xs.extend([bounds["min"][0], bounds["max"][0]])
            ys.extend([bounds["min"][1], bounds["max"][1]])
        except Exception:
            pass

    if len(xs) < 2 or len(ys) < 2:
        return {}
    pad = 0.15
    return {
        "x": (min(ys) - pad, max(ys) + pad),
        "y": (min(xs) - pad, max(xs) + pad),
    }


def _axis_walls(walls: list[dict[str, Any]], axis: str) -> list[dict[str, Any]]:
    result = []
    for wall in walls:
        p0, p1 = wall["endpoints"]
        dx, dy = abs(p1[0] - p0[0]), abs(p1[1] - p0[1])
        wall_axis = "x" if dx <= 0.12 and dy > dx else "y" if dy <= 0.12 and dx > dy else None
        if wall_axis != axis:
            continue
        coordinate = (p0[0] + p1[0]) / 2.0 if axis == "x" else (p0[1] + p1[1]) / 2.0
        interval = (
            tuple(sorted((p0[1], p1[1])))
            if axis == "x"
            else tuple(sorted((p0[0], p1[0])))
        )
        result.append({**wall, "axis": axis, "coordinate": coordinate, "interval": interval})
    return result


def _segment_is_covered(
    endpoints: list[list[float]],
    walls: list[dict[str, Any]],
) -> bool:
    if not isinstance(endpoints, list) or len(endpoints) != 2:
        return False
    p0, p1 = endpoints
    axis = "x" if abs(p1[0] - p0[0]) <= abs(p1[1] - p0[1]) else "y"
    coordinate = (p0[0] + p1[0]) / 2.0 if axis == "x" else (p0[1] + p1[1]) / 2.0
    interval = (
        tuple(sorted((p0[1], p1[1])))
        if axis == "x"
        else tuple(sorted((p0[0], p1[0])))
    )
    length = max(interval[1] - interval[0], 1e-9)
    for wall in _axis_walls(walls, axis):
        if abs(wall["coordinate"] - coordinate) > FOUND_DISTANCE:
            continue
        overlap = _interval_overlap(interval, wall["interval"])
        if overlap / length >= FOUND_COVERAGE:
            return True
    return False


def _point_on_wall(point: list[float], wall: dict[str, Any], tolerance: float) -> bool:
    cross = point[0] if wall["axis"] == "x" else point[1]
    along = point[1] if wall["axis"] == "x" else point[0]
    return (
        abs(cross - wall["coordinate"]) <= tolerance
        and wall["interval"][0] - tolerance <= along <= wall["interval"][1] + tolerance
    )


def _point_in_segment_interval(
    point: list[float],
    segment: FusedSegment,
    tolerance: float,
) -> bool:
    along = point[1] if segment.axis == "x" else point[0]
    return segment.interval[0] - tolerance <= along <= segment.interval[1] + tolerance


def _interval_from_endpoints(axis: str, value: Any) -> tuple[float, float] | None:
    if not isinstance(value, list) or len(value) != 2 or not all(_is_xy(item) for item in value):
        return None
    values = [float(item[1] if axis == "x" else item[0]) for item in value]
    return min(values), max(values)


def _merge_intervals(
    intervals: list[tuple[float, float]],
    *,
    max_gap: float,
) -> list[tuple[float, float]]:
    normalized = sorted((min(a, b), max(a, b)) for a, b in intervals)
    if not normalized:
        return []
    merged = [normalized[0]]
    for lo, hi in normalized[1:]:
        previous_lo, previous_hi = merged[-1]
        if lo <= previous_hi + max_gap:
            merged[-1] = (previous_lo, max(previous_hi, hi))
        else:
            merged.append((lo, hi))
    return merged


def _deduplicate_segments(segments: list[FusedSegment]) -> list[FusedSegment]:
    result: list[FusedSegment] = []
    for segment in sorted(segments, key=lambda item: (item.axis, item.coordinate, item.interval)):
        duplicate = next(
            (
                item
                for item in result
                if item.axis == segment.axis
                and abs(item.coordinate - segment.coordinate) <= LINE_MERGE_DISTANCE
                and _interval_overlap(item.interval, segment.interval)
                >= 0.6 * min(_interval_length(item.interval), _interval_length(segment.interval))
            ),
            None,
        )
        if duplicate is None:
            result.append(segment)
            continue
        total = max(_interval_length(duplicate.interval), 1e-9) + max(
            _interval_length(segment.interval), 1e-9
        )
        duplicate.coordinate = (
            duplicate.coordinate * _interval_length(duplicate.interval)
            + segment.coordinate * _interval_length(segment.interval)
        ) / total
        duplicate.interval = (
            min(duplicate.interval[0], segment.interval[0]),
            max(duplicate.interval[1], segment.interval[1]),
        )
        duplicate.sources |= segment.sources
        duplicate.source_ids.extend(
            source_id for source_id in segment.source_ids if source_id not in duplicate.source_ids
        )
        for key, value in segment.source_strengths.items():
            duplicate.source_strengths[key] = max(duplicate.source_strengths.get(key, 0.0), value)
    return result


def _deduplicate_proposals(proposals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, ...], dict[str, Any]] = {}
    for proposal in proposals:
        key = tuple(sorted(str(item) for item in proposal["affected_wall_ids"]))
        current = by_key.get(key)
        if current is None or float(proposal["priority"]) > float(current["priority"]):
            by_key[key] = proposal
    return list(by_key.values())


def _interval_overlap(a: tuple[float, float], b: tuple[float, float]) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def _interval_length(interval: tuple[float, float]) -> float:
    return max(0.0, interval[1] - interval[0])


def _same_point(a: list[float], b: list[float], tolerance: float) -> bool:
    return math.dist(a, b) <= tolerance


def _round_point(point: list[float]) -> list[float]:
    return [round(float(point[0]), 3), round(float(point[1]), 3)]


def _is_xy(value: Any) -> bool:
    return (
        isinstance(value, list | tuple)
        and len(value) == 2
        and all(isinstance(item, int | float) and math.isfinite(float(item)) for item in value)
    )
