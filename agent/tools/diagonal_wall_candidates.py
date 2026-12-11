"""Find non-axis-aligned wall candidates from vertical mesh face normals."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tools.base import (
    BaseDeclarativeTool,
    BaseToolInvocation,
    ToolParamsModel,
    ToolResult,
    make_tool_schema,
    validate_tool_params,
)
from tools.rendering import (
    DEFAULT_RENDER_IMAGE_SIZE,
    DEFAULT_RENDER_PADDING_RATIO,
    _mesh_bounds,
    _read_mesh,
    remove_ceiling_if_present,
    render_topdown_mesh_view,
)
from tools.wall_candidates import (
    DEFAULT_Z_MAX_QUANTILE,
    DEFAULT_Z_MIN_QUANTILE,
    _cell_faces,
    _polygon_area,
    _polygon_normal,
    resolve_z_filter_bounds,
)
from tools.wall_overlays import WallOverlaySpec

OutputModality = Literal["json", "image", "all"]

_PALETTE = [
    "#f58231",
    "#911eb4",
    "#46f0f0",
    "#f032e6",
    "#bcf60c",
    "#fabebe",
    "#008080",
    "#e6beff",
    "#9a6324",
    "#800000",
]

DEFAULT_DIAGONAL_TOP_K = 10
DEFAULT_ANGLE_BIN_DEGREES = 1.0
DEFAULT_PROJECTION_BIN_SIZE = 0.12
DEFAULT_ANGLE_EXCLUDE_AXIS_DEG = 10.0
MIN_EFFECTIVE_ANGLE_EXCLUDE_AXIS_DEG = 15.0
DEFAULT_NORMAL_Z_MAX_ABS = 0.28
DEFAULT_SUPPORT_HALF_WIDTH = 0.16
DEFAULT_MIN_SCORE = 0.03
INTERNAL_ALONG_BIN_SIZE = 0.20
INTERNAL_ALONG_MAX_GAP_BINS = 1
INTERNAL_ENDPOINT_QUANTILE = 0.05
DEFAULT_RENDER_WIDTH, DEFAULT_RENDER_HEIGHT = DEFAULT_RENDER_IMAGE_SIZE


class DiagonalWallCandidateParams(ToolParamsModel):
    """Parameters for find_diagonal_wall_candidates."""

    mesh_path: str
    output_modality: OutputModality = "json"
    output_path: str | None = None
    image_path: str | None = None
    width: int = DEFAULT_RENDER_WIDTH
    height: int = DEFAULT_RENDER_HEIGHT
    padding_ratio: float = DEFAULT_RENDER_PADDING_RATIO
    top_k: int = DEFAULT_DIAGONAL_TOP_K
    known_walls: list[dict[str, Any]] | None = None
    angle_exclude_axis_deg: float = DEFAULT_ANGLE_EXCLUDE_AXIS_DEG
    angle_bin_degrees: float = DEFAULT_ANGLE_BIN_DEGREES
    projection_bin_size: float = DEFAULT_PROJECTION_BIN_SIZE
    support_half_width: float = DEFAULT_SUPPORT_HALF_WIDTH
    min_score: float = DEFAULT_MIN_SCORE
    normal_z_max_abs: float = DEFAULT_NORMAL_Z_MAX_ABS
    z_min: float | None = None
    z_max: float | None = None
    z_min_quantile: float = DEFAULT_Z_MIN_QUANTILE
    z_max_quantile: float = DEFAULT_Z_MAX_QUANTILE
    remove_ceiling: bool = True
    ceiling_z_quantile: float = 0.97
    min_ceiling_xy_coverage: float = 0.2


def _default_image_path(mesh_path: str) -> str:
    source = Path(mesh_path).expanduser().resolve()
    return str(source.with_name(f"{source.stem}_diagonal_wall_candidates.png"))


def _default_json_path(mesh_path: str) -> str:
    source = Path(mesh_path).expanduser().resolve()
    return str(source.with_name(f"{source.stem}_diagonal_wall_candidates.json"))


def _angle_distance_mod_180(a: float, b: float) -> float:
    diff = abs((a - b) % 180.0)
    return min(diff, 180.0 - diff)


def _is_near_axis(angle_deg: float, threshold: float) -> bool:
    return (
        _angle_distance_mod_180(angle_deg, 0.0) <= threshold
        or _angle_distance_mod_180(angle_deg, 90.0) <= threshold
    )


def _weighted_histogram_peaks(
    values: list[tuple[float, float]],
    *,
    bin_size: float,
    top_k: int,
    circular_period: float | None = None,
    exclude_axis_deg: float | None = None,
) -> list[dict[str, Any]]:
    bins: dict[int, float] = {}
    for value, weight in values:
        raw = float(value)
        if circular_period is not None:
            raw = raw % circular_period
        bin_index = int(math.floor(raw / bin_size))
        bins[bin_index] = bins.get(bin_index, 0.0) + float(weight)

    peaks: list[dict[str, Any]] = []
    for bin_index, score in sorted(bins.items(), key=lambda item: item[1], reverse=True):
        center = (bin_index * bin_size) + bin_size / 2.0
        if circular_period is not None:
            center = center % circular_period
        if exclude_axis_deg is not None and _is_near_axis(center, exclude_axis_deg):
            continue
        peaks.append(
            {
                "bin_index": int(bin_index),
                "bin_min": float(bin_index * bin_size),
                "bin_max": float((bin_index + 1) * bin_size),
                "center": float(center),
                "score": float(score),
            }
        )
        if len(peaks) >= top_k:
            break
    return peaks


def _wall_frame_from_angle(normal_direction_deg: float) -> tuple[np.ndarray, np.ndarray]:
    angle_rad = math.radians(float(normal_direction_deg))
    normal = np.array([math.cos(angle_rad), math.sin(angle_rad)], dtype=float)
    tangent = np.array([-normal[1], normal[0]], dtype=float)
    return normal, tangent


def _face_records(
    mesh_path: str | Path,
    *,
    normal_z_max_abs: float,
    z_min: float | None,
    z_max: float | None,
    z_min_quantile: float,
    z_max_quantile: float,
    remove_ceiling: bool,
    ceiling_z_quantile: float,
    min_ceiling_xy_coverage: float,
) -> tuple[str, Any, dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    source_path, mesh = _read_mesh(mesh_path)
    ceiling_filter = None
    if remove_ceiling:
        mesh, ceiling_filter = remove_ceiling_if_present(
            mesh,
            z_quantile=ceiling_z_quantile,
            min_xy_coverage=min_ceiling_xy_coverage,
        )

    poly = mesh.extract_surface(algorithm="dataset_surface").triangulate()
    points = np.asarray(poly.points)
    z_filter = resolve_z_filter_bounds(
        np.asarray(mesh.points),
        z_min=z_min,
        z_max=z_max,
        z_min_quantile=z_min_quantile,
        z_max_quantile=z_max_quantile,
    )
    records: list[dict[str, Any]] = []
    for face in _cell_faces(poly):
        face_points = points[face]
        if len(face_points) < 3:
            continue
        normal = _polygon_normal(face_points)
        if abs(float(normal[2])) >= normal_z_max_abs:
            continue
        centroid = face_points.mean(axis=0)
        if not z_filter["z_min"] < float(centroid[2]) < z_filter["z_max"]:
            continue
        area = _polygon_area(face_points)
        if area <= 0.0:
            continue
        nx = float(normal[0])
        ny = float(normal[1])
        angle = math.degrees(math.atan2(ny, nx)) % 180.0
        records.append(
            {
                "centroid": centroid,
                "normal": normal,
                "area": float(area),
                "normal_direction_deg": float(angle),
                "z_min": float(np.min(face_points[:, 2])),
                "z_max": float(np.max(face_points[:, 2])),
            }
        )
    return str(source_path), mesh, z_filter, {"ceiling_filter": ceiling_filter}, records


def _known_wall_mask(
    records: list[dict[str, Any]],
    known_walls: list[dict[str, Any]] | None,
    *,
    support_half_width: float,
) -> list[dict[str, Any]]:
    if not known_walls:
        return records
    wall_specs = [WallOverlaySpec(**wall) for wall in known_walls]
    filtered: list[dict[str, Any]] = []
    for record in records:
        point = np.asarray(record["centroid"][:2], dtype=float)
        excluded = False
        for wall in wall_specs:
            left = np.array(wall.left, dtype=float)
            right = np.array(wall.right, dtype=float)
            direction = right - left
            length = float(np.linalg.norm(direction))
            if length <= 1e-9:
                continue
            unit = direction / length
            rel = point - left
            along = float(np.dot(rel, unit))
            perpendicular = float(abs(unit[0] * rel[1] - unit[1] * rel[0]))
            if -support_half_width <= along <= length + support_half_width and perpendicular <= support_half_width:
                excluded = True
                break
        if not excluded:
            filtered.append(record)
    return filtered


def _best_supported_along_run(
    supporting: list[dict[str, Any]],
    tangent: np.ndarray,
    *,
    bin_size: float = INTERNAL_ALONG_BIN_SIZE,
    max_gap_bins: int = INTERNAL_ALONG_MAX_GAP_BINS,
    endpoint_quantile: float = INTERNAL_ENDPOINT_QUANTILE,
) -> tuple[list[dict[str, Any]], float, float]:
    """Keep the strongest contiguous along-wall support run and drop distant outliers."""

    bins: dict[int, float] = {}
    record_bins: list[tuple[dict[str, Any], int, float]] = []
    for record in supporting:
        along = float(np.dot(np.asarray(record["centroid"][:2], dtype=float), tangent))
        bin_index = int(math.floor(along / bin_size))
        bins[bin_index] = bins.get(bin_index, 0.0) + float(record["area"])
        record_bins.append((record, bin_index, along))
    if not bins:
        raise ValueError("supporting records must not be empty")

    runs: list[list[int]] = []
    current: list[int] = []
    previous: int | None = None
    for bin_index in sorted(bins):
        if previous is None or bin_index - previous <= max_gap_bins + 1:
            current.append(bin_index)
        else:
            runs.append(current)
            current = [bin_index]
        previous = bin_index
    if current:
        runs.append(current)

    best_bins = max(
        runs,
        key=lambda run: (
            sum(bins[idx] for idx in run),
            len(run),
        ),
    )
    best_bin_set = set(best_bins)
    run_records = [record for record, bin_index, _along in record_bins if bin_index in best_bin_set]
    run_alongs = np.array([along for _record, bin_index, along in record_bins if bin_index in best_bin_set], dtype=float)
    if run_alongs.size == 0:
        raise ValueError("best support run must not be empty")
    if run_alongs.size >= 8:
        along_min = float(np.quantile(run_alongs, endpoint_quantile))
        along_max = float(np.quantile(run_alongs, 1.0 - endpoint_quantile))
    else:
        along_min = float(np.min(run_alongs))
        along_max = float(np.max(run_alongs))
    return run_records, along_min, along_max


def _deduplicate_wall_candidates(
    candidates: list[dict[str, Any]],
    *,
    angle_threshold_deg: float,
    offset_threshold: float,
    top_k: int,
) -> list[dict[str, Any]]:
    """Suppress nearby same-angle candidates, keeping the highest-score representative."""

    kept: list[dict[str, Any]] = []
    for candidate in sorted(candidates, key=lambda item: item["score"], reverse=True):
        duplicate = False
        for existing in kept:
            if (
                _angle_distance_mod_180(
                    float(candidate["normal_direction_deg"]),
                    float(existing["normal_direction_deg"]),
                )
                <= angle_threshold_deg
                and abs(float(candidate["offset"]) - float(existing["offset"])) <= offset_threshold
            ):
                duplicate = True
                break
        if duplicate:
            continue
        kept.append(candidate)
        if len(kept) >= top_k:
            break
    for idx, candidate in enumerate(kept, start=1):
        candidate["id"] = f"D{idx:02d}"
        candidate["color"] = _PALETTE[(idx - 1) % len(_PALETTE)]
    return kept


def find_diagonal_wall_candidates(
    mesh_path: str | Path,
    *,
    top_k: int = DEFAULT_DIAGONAL_TOP_K,
    known_walls: list[dict[str, Any]] | None = None,
    angle_exclude_axis_deg: float = DEFAULT_ANGLE_EXCLUDE_AXIS_DEG,
    angle_bin_degrees: float = DEFAULT_ANGLE_BIN_DEGREES,
    projection_bin_size: float = DEFAULT_PROJECTION_BIN_SIZE,
    support_half_width: float = DEFAULT_SUPPORT_HALF_WIDTH,
    min_score: float = DEFAULT_MIN_SCORE,
    normal_z_max_abs: float = DEFAULT_NORMAL_Z_MAX_ABS,
    z_min: float | None = None,
    z_max: float | None = None,
    z_min_quantile: float = DEFAULT_Z_MIN_QUANTILE,
    z_max_quantile: float = DEFAULT_Z_MAX_QUANTILE,
    remove_ceiling: bool = True,
    ceiling_z_quantile: float = 0.97,
    min_ceiling_xy_coverage: float = 0.2,
) -> dict[str, Any]:
    """Find non-axis-aligned wall candidates using normal and projection histograms."""

    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if angle_bin_degrees <= 0:
        raise ValueError("angle_bin_degrees must be positive")
    if projection_bin_size <= 0:
        raise ValueError("projection_bin_size must be positive")
    if support_half_width <= 0:
        raise ValueError("support_half_width must be positive")
    if angle_exclude_axis_deg < 0:
        raise ValueError("angle_exclude_axis_deg must be non-negative")
    if min_score < 0:
        raise ValueError("min_score must be non-negative")

    source_path, mesh, z_filter, extra, all_records = _face_records(
        mesh_path,
        normal_z_max_abs=normal_z_max_abs,
        z_min=z_min,
        z_max=z_max,
        z_min_quantile=z_min_quantile,
        z_max_quantile=z_max_quantile,
        remove_ceiling=remove_ceiling,
        ceiling_z_quantile=ceiling_z_quantile,
        min_ceiling_xy_coverage=min_ceiling_xy_coverage,
    )
    records = _known_wall_mask(all_records, known_walls, support_half_width=support_half_width)
    effective_angle_exclude_axis_deg = max(
        float(angle_exclude_axis_deg),
        MIN_EFFECTIVE_ANGLE_EXCLUDE_AXIS_DEG,
    )
    angle_values = [(record["normal_direction_deg"], record["area"]) for record in records]
    angle_peaks = _weighted_histogram_peaks(
        angle_values,
        bin_size=angle_bin_degrees,
        top_k=max(top_k * 3, top_k),
        circular_period=180.0,
        exclude_axis_deg=effective_angle_exclude_axis_deg,
    )

    raw_candidates: list[dict[str, Any]] = []
    raw_candidate_limit = top_k
    for angle_peak in angle_peaks:
        normal_direction = float(angle_peak["center"])
        normal, tangent = _wall_frame_from_angle(normal_direction)
        projection_values = []
        for record in records:
            normal_dist = _angle_distance_mod_180(record["normal_direction_deg"], normal_direction)
            if normal_dist > max(angle_bin_degrees * 2.0, 2.0):
                continue
            centroid_xy = np.asarray(record["centroid"][:2], dtype=float)
            d = float(np.dot(centroid_xy, normal))
            projection_values.append((d, float(record["area"])))
        projection_peaks = _weighted_histogram_peaks(
            projection_values,
            bin_size=projection_bin_size,
            top_k=top_k,
        )
        for projection_peak in projection_peaks:
            offset = float(projection_peak["center"])
            supporting: list[dict[str, Any]] = []
            for record in records:
                normal_dist = _angle_distance_mod_180(record["normal_direction_deg"], normal_direction)
                if normal_dist > max(angle_bin_degrees * 2.0, 2.0):
                    continue
                centroid_xy = np.asarray(record["centroid"][:2], dtype=float)
                distance = abs(float(np.dot(centroid_xy, normal)) - offset)
                if distance <= support_half_width:
                    supporting.append(record)
            if not supporting:
                continue
            run_supporting, along_min, along_max = _best_supported_along_run(supporting, tangent)
            score = float(sum(record["area"] for record in run_supporting))
            if score < min_score:
                continue
            if along_max - along_min <= 1e-6:
                continue
            start = normal * offset + tangent * along_min
            end = normal * offset + tangent * along_max
            z0 = min(float(record["z_min"]) for record in run_supporting)
            z1 = max(float(record["z_max"]) for record in run_supporting)
            wall_direction = (normal_direction + 90.0) % 180.0
            raw_candidates.append(
                {
                    "id": f"D{len(raw_candidates) + 1:02d}",
                    "normal_direction_deg": float(normal_direction),
                    "wall_direction_deg": float(wall_direction),
                    "offset": float(offset),
                    "score": score,
                    "endpoints": [
                        [float(start[0]), float(start[1])],
                        [float(end[0]), float(end[1])],
                    ],
                    "z_min": float(z0),
                    "z_max": float(z1),
                    "supporting_triangle_count": int(len(run_supporting)),
                    "raw_supporting_triangle_count": int(len(supporting)),
                    "color": _PALETTE[len(raw_candidates) % len(_PALETTE)],
                }
            )
            if len(raw_candidates) >= raw_candidate_limit:
                break
        if len(raw_candidates) >= raw_candidate_limit:
            break

    bounds = _mesh_bounds(mesh)
    candidates = _deduplicate_wall_candidates(
        raw_candidates,
        angle_threshold_deg=max(10.0, angle_bin_degrees * 3.0),
        offset_threshold=max(support_half_width * 2.0, projection_bin_size * 2.0),
        top_k=top_k,
    )
    return {
        "mesh_path": source_path,
        "bounds": [
            bounds["min"][0],
            bounds["max"][0],
            bounds["min"][1],
            bounds["max"][1],
            bounds["min"][2],
            bounds["max"][2],
        ],
        "vertical_faces": int(len(all_records)),
        "faces_after_known_wall_mask": int(len(records)),
        "parameters": {
            "top_k": int(top_k),
            "known_wall_count": len(known_walls or []),
            "angle_exclude_axis_deg": float(angle_exclude_axis_deg),
            "effective_angle_exclude_axis_deg": float(effective_angle_exclude_axis_deg),
            "angle_bin_degrees": float(angle_bin_degrees),
            "projection_bin_size": float(projection_bin_size),
            "support_half_width": float(support_half_width),
            "min_score": float(min_score),
            "normal_z_max_abs": float(normal_z_max_abs),
            "postprocess": {
                "along_bin_size": INTERNAL_ALONG_BIN_SIZE,
                "along_max_gap_bins": INTERNAL_ALONG_MAX_GAP_BINS,
                "endpoint_quantile": INTERNAL_ENDPOINT_QUANTILE,
                "dedupe_angle_threshold_deg": float(max(10.0, angle_bin_degrees * 3.0)),
                "dedupe_offset_threshold": float(max(support_half_width * 2.0, projection_bin_size * 2.0)),
            },
            "z_filter": z_filter,
        },
        "ceiling_filter": extra["ceiling_filter"],
        "angle_peaks": angle_peaks[:top_k],
        "raw_candidate_count": int(len(raw_candidates)),
        "deduplicated_candidate_count": int(len(candidates)),
        "candidates": candidates,
    }


def _world_to_image(
    x: float,
    y: float,
    *,
    bounds: list[float],
    width: int,
    height: int,
    padding_ratio: float = DEFAULT_RENDER_PADDING_RATIO,
) -> tuple[int, int]:
    xmin, xmax, ymin, ymax, *_ = bounds
    x_extent = max(xmax - xmin, 1e-9)
    y_extent = max(ymax - ymin, 1e-9)
    xy_extent = max(x_extent, y_extent)
    x_center = (xmin + xmax) / 2.0
    y_center = (ymin + ymax) / 2.0
    frame_extent = xy_extent * (1.0 + padding_ratio)
    frame_xmin = x_center - frame_extent / 2.0
    frame_ymin = y_center - frame_extent / 2.0
    px = int(round((x - frame_xmin) / frame_extent * (width - 1)))
    py = int(round((1.0 - (y - frame_ymin) / frame_extent) * (height - 1)))
    return px, py


def render_diagonal_wall_candidates_overlay(
    analysis: dict[str, Any],
    *,
    base_image_path: str | Path,
    output_path: str | Path,
    padding_ratio: float = DEFAULT_RENDER_PADDING_RATIO,
) -> dict[str, Any]:
    image_path = Path(base_image_path).expanduser().resolve()
    target_path = Path(output_path).expanduser().resolve()
    target_path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    font_size = max(14, int(round(min(image.size) / 32)))
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()
    width, height = image.size
    bounds = analysis["bounds"]
    line_width = max(5, int(round(min(width, height) / 110)))
    labels: list[dict[str, Any]] = []

    for candidate in analysis["candidates"]:
        color = candidate["color"]
        start, end = candidate["endpoints"]
        p0 = _world_to_image(start[0], start[1], bounds=bounds, width=width, height=height, padding_ratio=padding_ratio)
        p1 = _world_to_image(end[0], end[1], bounds=bounds, width=width, height=height, padding_ratio=padding_ratio)
        draw.line([p0, p1], fill=(0, 0, 0), width=line_width + 3)
        draw.line([p0, p1], fill=color, width=line_width)
        mid = ((p0[0] + p1[0]) // 2, (p0[1] + p1[1]) // 2)
        label = f"{candidate['id']} {candidate['normal_direction_deg']:.1f}°"
        bbox = draw.textbbox(mid, label, font=font, stroke_width=1)
        pad = max(3, int(round(font_size * 0.20)))
        rect = (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad)
        draw.rounded_rectangle(rect, radius=3, fill=(255, 255, 255), outline=color, width=2)
        draw.text(mid, label, fill=color, font=font, stroke_width=1, stroke_fill=(0, 0, 0))
        labels.append({"id": candidate["id"], "pixel": [int(mid[0]), int(mid[1])]})
    image.save(target_path)
    return {"path": str(target_path), "base_image_path": str(image_path), "label_positions": labels}


def run_diagonal_wall_candidate_tool(
    mesh_path: str | Path,
    *,
    output_modality: OutputModality = "json",
    output_path: str | None = None,
    image_path: str | None = None,
    width: int = DEFAULT_RENDER_WIDTH,
    height: int = DEFAULT_RENDER_HEIGHT,
    padding_ratio: float = DEFAULT_RENDER_PADDING_RATIO,
    top_k: int = DEFAULT_DIAGONAL_TOP_K,
    known_walls: list[dict[str, Any]] | None = None,
    angle_exclude_axis_deg: float = DEFAULT_ANGLE_EXCLUDE_AXIS_DEG,
    angle_bin_degrees: float = DEFAULT_ANGLE_BIN_DEGREES,
    projection_bin_size: float = DEFAULT_PROJECTION_BIN_SIZE,
    support_half_width: float = DEFAULT_SUPPORT_HALF_WIDTH,
    min_score: float = DEFAULT_MIN_SCORE,
    normal_z_max_abs: float = DEFAULT_NORMAL_Z_MAX_ABS,
    z_min: float | None = None,
    z_max: float | None = None,
    z_min_quantile: float = DEFAULT_Z_MIN_QUANTILE,
    z_max_quantile: float = DEFAULT_Z_MAX_QUANTILE,
    remove_ceiling: bool = True,
    ceiling_z_quantile: float = 0.97,
    min_ceiling_xy_coverage: float = 0.2,
) -> dict[str, Any]:
    if output_modality not in {"json", "image", "all"}:
        raise ValueError("output_modality must be one of: json, image, all")
    analysis = find_diagonal_wall_candidates(
        mesh_path,
        top_k=top_k,
        known_walls=known_walls,
        angle_exclude_axis_deg=angle_exclude_axis_deg,
        angle_bin_degrees=angle_bin_degrees,
        projection_bin_size=projection_bin_size,
        support_half_width=support_half_width,
        min_score=min_score,
        normal_z_max_abs=normal_z_max_abs,
        z_min=z_min,
        z_max=z_max,
        z_min_quantile=z_min_quantile,
        z_max_quantile=z_max_quantile,
        remove_ceiling=remove_ceiling,
        ceiling_z_quantile=ceiling_z_quantile,
        min_ceiling_xy_coverage=min_ceiling_xy_coverage,
    )
    result: dict[str, Any] = {}
    if output_modality in {"json", "all"}:
        result["analysis"] = analysis
    if output_modality in {"image", "all"}:
        overlay_path = image_path or _default_image_path(str(mesh_path))
        base_path = Path(overlay_path).expanduser().resolve().with_name(f"{Path(overlay_path).stem}_base.png")
        render_topdown_mesh_view(
            mesh_path,
            base_path,
            image_size=(width, height),
            padding_ratio=padding_ratio,
            remove_ceiling=remove_ceiling,
            ceiling_z_quantile=ceiling_z_quantile,
            min_ceiling_xy_coverage=min_ceiling_xy_coverage,
        )
        result["image"] = render_diagonal_wall_candidates_overlay(
            analysis,
            base_image_path=base_path,
            output_path=overlay_path,
            padding_ratio=padding_ratio,
        )
        if output_modality == "image":
            result["summary"] = {
                "mesh_path": analysis["mesh_path"],
                "bounds": analysis["bounds"],
                "vertical_faces": analysis["vertical_faces"],
                "candidate_count": len(analysis["candidates"]),
                "ceiling_filter": analysis["ceiling_filter"],
            }
    if output_path and output_modality in {"json", "all"}:
        json_path = Path(output_path).expanduser().resolve()
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
        result["json_path"] = str(json_path)
    return result


class DiagonalWallCandidateInvocation(
    BaseToolInvocation[DiagonalWallCandidateParams, dict[str, Any]]
):
    """Invocation for finding diagonal wall candidates."""

    def get_description(self) -> str:
        return f"Find diagonal wall candidates in {self.params.mesh_path!r}"

    async def execute(self) -> ToolResult:
        try:
            output_path = self.params.output_path
            if output_path is None and self.params.output_modality == "all":
                output_path = _default_json_path(self.params.mesh_path)
            result = await asyncio.to_thread(
                run_diagonal_wall_candidate_tool,
                self.params.mesh_path,
                output_modality=self.params.output_modality,
                output_path=output_path,
                image_path=self.params.image_path,
                width=self.params.width,
                height=self.params.height,
                padding_ratio=self.params.padding_ratio,
                top_k=self.params.top_k,
                known_walls=self.params.known_walls,
                angle_exclude_axis_deg=self.params.angle_exclude_axis_deg,
                angle_bin_degrees=self.params.angle_bin_degrees,
                projection_bin_size=self.params.projection_bin_size,
                support_half_width=self.params.support_half_width,
                min_score=self.params.min_score,
                normal_z_max_abs=self.params.normal_z_max_abs,
                z_min=self.params.z_min,
                z_max=self.params.z_max,
                z_min_quantile=self.params.z_min_quantile,
                z_max_quantile=self.params.z_max_quantile,
                remove_ceiling=self.params.remove_ceiling,
                ceiling_z_quantile=self.params.ceiling_z_quantile,
                min_ceiling_xy_coverage=self.params.min_ceiling_xy_coverage,
            )
            return ToolResult(output=result)
        except (FileNotFoundError, ValueError) as exc:
            return ToolResult(error=str(exc))
        except Exception as exc:
            return ToolResult(error=f"Error finding diagonal wall candidates: {exc}")


class DiagonalWallCandidateTool(BaseDeclarativeTool):
    """Declarative tool for diagonal wall candidate extraction."""

    def __init__(self) -> None:
        schema = make_tool_schema(
            name="find_diagonal_wall_candidates",
            description=(
                "Find non-axis-aligned candidate wall segments by using vertical face normals "
                "to detect dominant diagonal orientations, then fitting wall planes and endpoints. "
                "Use alongside find_axis_aligned_wall_candidates when top-down evidence suggests angled walls."
            ),
            parameters={
                "mesh_path": {"type": "string", "description": "Path to an aligned .ply mesh."},
                "output_modality": {
                    "type": "string",
                    "enum": ["json", "image", "all"],
                    "description": "Return JSON, annotated image, or both. Defaults to json.",
                },
                "output_path": {"type": "string", "description": "Optional path for persisted JSON output."},
                "image_path": {"type": "string", "description": "Optional path for annotated image output."},
                "width": {"type": "integer", "description": "Annotated image width. Defaults to 2048."},
                "height": {"type": "integer", "description": "Annotated image height. Defaults to 2048."},
                "padding_ratio": {"type": "number", "description": "Extra XY framing around the scene. Defaults to 0.06."},
                "top_k": {"type": "integer", "description": "Maximum number of diagonal candidates to return."},
                "known_walls": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Optional accepted wall overlays to mask before diagonal search.",
                },
                "angle_bin_degrees": {"type": "number", "description": "Normal-angle histogram bin size in degrees."},
                "projection_bin_size": {"type": "number", "description": "Plane-offset histogram bin size in meters."},
                "support_half_width": {"type": "number", "description": "Max distance from plane for supporting faces."},
                "min_score": {"type": "number", "description": "Minimum supported surface area score."},
                "normal_z_max_abs": {"type": "number", "description": "Max abs normal Z for vertical faces."},
                "z_min": {"type": "number", "description": "Optional absolute minimum face centroid Z override."},
                "z_max": {"type": "number", "description": "Optional absolute maximum face centroid Z override."},
                "z_min_quantile": {"type": "number", "description": "Minimum Z quantile when z_min is omitted."},
                "z_max_quantile": {"type": "number", "description": "Maximum Z quantile when z_max is omitted."},
                "remove_ceiling": {"type": "boolean", "description": "Remove detected ceiling before analysis/rendering."},
                "ceiling_z_quantile": {"type": "number", "description": "Upper z quantile used as ceiling cut threshold."},
                "min_ceiling_xy_coverage": {
                    "type": "number",
                    "description": "Minimum upper-band XY coverage required to remove ceiling.",
                },
            },
            required=["mesh_path"],
        )
        super().__init__("find_diagonal_wall_candidates", schema)

    async def build(self, params: dict[str, Any]) -> DiagonalWallCandidateInvocation:
        validated = validate_tool_params(DiagonalWallCandidateParams, params)
        return DiagonalWallCandidateInvocation(validated)


async def _run_cli(args: argparse.Namespace) -> int:
    invocation = await DiagonalWallCandidateTool().build(
        {
            "mesh_path": args.mesh_path,
            "output_modality": args.output_modality,
            "output_path": args.output_path,
            "image_path": args.image_path,
            "width": args.width,
            "height": args.height,
            "padding_ratio": args.padding_ratio,
            "top_k": args.top_k,
            "known_walls": json.loads(args.known_walls) if args.known_walls else None,
            "angle_exclude_axis_deg": args.angle_exclude_axis_deg,
            "angle_bin_degrees": args.angle_bin_degrees,
            "projection_bin_size": args.projection_bin_size,
            "support_half_width": args.support_half_width,
            "min_score": args.min_score,
            "normal_z_max_abs": args.normal_z_max_abs,
            "z_min": args.z_min,
            "z_max": args.z_max,
            "z_min_quantile": args.z_min_quantile,
            "z_max_quantile": args.z_max_quantile,
            "remove_ceiling": not args.keep_ceiling,
            "ceiling_z_quantile": args.ceiling_z_quantile,
            "min_ceiling_xy_coverage": args.min_ceiling_xy_coverage,
        }
    )
    result = await invocation.execute()
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    return 0 if result.is_success() else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Find diagonal wall candidates.")
    parser.add_argument("mesh_path", help="Path to an aligned .ply mesh")
    parser.add_argument("--output-modality", choices=["json", "image", "all"], default="json")
    parser.add_argument("--output-path", help="Optional JSON output path")
    parser.add_argument("--image-path", help="Optional annotated image output path")
    parser.add_argument("--width", type=int, default=DEFAULT_RENDER_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_RENDER_HEIGHT)
    parser.add_argument("--padding-ratio", type=float, default=DEFAULT_RENDER_PADDING_RATIO)
    parser.add_argument("--top-k", type=int, default=DEFAULT_DIAGONAL_TOP_K)
    parser.add_argument("--known-walls", help="JSON array of accepted wall overlays to mask")
    parser.add_argument("--angle-exclude-axis-deg", type=float, default=DEFAULT_ANGLE_EXCLUDE_AXIS_DEG)
    parser.add_argument("--angle-bin-degrees", type=float, default=DEFAULT_ANGLE_BIN_DEGREES)
    parser.add_argument("--projection-bin-size", type=float, default=DEFAULT_PROJECTION_BIN_SIZE)
    parser.add_argument("--support-half-width", type=float, default=DEFAULT_SUPPORT_HALF_WIDTH)
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    parser.add_argument("--normal-z-max-abs", type=float, default=DEFAULT_NORMAL_Z_MAX_ABS)
    parser.add_argument("--z-min", type=float, default=None)
    parser.add_argument("--z-max", type=float, default=None)
    parser.add_argument("--z-min-quantile", type=float, default=DEFAULT_Z_MIN_QUANTILE)
    parser.add_argument("--z-max-quantile", type=float, default=DEFAULT_Z_MAX_QUANTILE)
    parser.add_argument("--keep-ceiling", action="store_true")
    parser.add_argument("--ceiling-z-quantile", type=float, default=0.97)
    parser.add_argument("--min-ceiling-xy-coverage", type=float, default=0.2)
    args = parser.parse_args()
    return asyncio.run(_run_cli(args))


if __name__ == "__main__":
    raise SystemExit(main())
