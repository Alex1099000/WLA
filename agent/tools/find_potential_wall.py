"""Find a high-density potential wall not covered by known walls."""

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
from tools.image_grid import draw_coordinate_grid
from tools.rendering import (
    DEFAULT_RENDER_IMAGE_SIZE,
    DEFAULT_RENDER_PADDING_RATIO,
    _read_mesh,
    remove_ceiling_if_present,
    render_topdown_mesh_view,
)
from tools.wall_candidates import (
    DEFAULT_Z_MAX_QUANTILE,
    resolve_z_filter_bounds,
)
from tools.wall_samples import collect_wall_like_samples
from tools.wall_density_map import build_wall_density_map
from tools.wall_overlays import WallOverlaySpec, validate_wall_overlays

DEFAULT_POTENTIAL_Z_MIN_QUANTILE = 0.60
DEFAULT_POTENTIAL_WALL_BIN_SIZE = 0.30
DEFAULT_IGNORE_RADIUS = 0.60
DEFAULT_TOP_K = 8
LOCAL_NORMAL_BIN_DEGREES = 1.0
LOCAL_NORMAL_PEAK_WINDOW_DEGREES = 10.0
LOCAL_NORMAL_OUTPUT_STEP_DEGREES = 5.0
LOCAL_ENDPOINT_SUPPORT_HALF_WIDTH = 0.16
LOCAL_ENDPOINT_ALONG_RADIUS_MULTIPLIER = 2.0
LOCAL_ENDPOINT_QUANTILE = 0.05
MIN_LOCAL_WALL_LIKE_TRIANGLES = 50
DEFAULT_RENDER_WIDTH, DEFAULT_RENDER_HEIGHT = DEFAULT_RENDER_IMAGE_SIZE

OutputModality = Literal["json", "image", "all"]


class FindPotentialWallParams(ToolParamsModel):
    """Parameters for find_potential_wall."""

    mesh_path: str
    output_modality: OutputModality = "json"
    output_path: str | None = None
    image_path: str | None = None
    width: int = DEFAULT_RENDER_WIDTH
    height: int = DEFAULT_RENDER_HEIGHT
    padding_ratio: float = DEFAULT_RENDER_PADDING_RATIO
    grid: bool = True
    known_walls: list[dict[str, Any]] | None = None
    ignored_regions: list[dict[str, Any]] | None = None
    bin_size: float = DEFAULT_POTENTIAL_WALL_BIN_SIZE
    ignore_radius: float = DEFAULT_IGNORE_RADIUS
    top_k: int = DEFAULT_TOP_K
    z_min: float | None = None
    z_max: float | None = None
    z_min_quantile: float = DEFAULT_POTENTIAL_Z_MIN_QUANTILE
    z_max_quantile: float = DEFAULT_Z_MAX_QUANTILE
    normal_z_max_abs: float = 0.28
    remove_ceiling: bool = True
    ceiling_z_quantile: float = 0.97
    min_ceiling_xy_coverage: float = 0.2


def _distance_to_wall_segment(
    x: float,
    y: float,
    wall: WallOverlaySpec,
    *,
    bounds: list[float],
) -> float:
    del bounds
    left = np.array(wall.left, dtype=float)
    right = np.array(wall.right, dtype=float)
    point = np.array([x, y], dtype=float)
    segment = right - left
    length_sq = float(np.dot(segment, segment))
    if length_sq <= 1e-12:
        return float(np.linalg.norm(point - left))
    t = float(np.clip(np.dot(point - left, segment) / length_sq, 0.0, 1.0))
    closest = left + t * segment
    return float(np.linalg.norm(point - closest))


def _cell_is_covered(
    x: float,
    y: float,
    known_walls: list[WallOverlaySpec],
    *,
    min_distance: float,
    bounds: list[float],
) -> bool:
    for wall in known_walls:
        if _distance_to_wall_segment(x, y, wall, bounds=bounds) <= min_distance:
            return True
    return False


def _validate_ignored_regions(raw_regions: list[dict[str, Any]] | None, default_radius: float) -> list[dict[str, Any]]:
    regions = []
    for index, raw_region in enumerate(raw_regions or []):
        center = raw_region.get("center_xy")
        if not isinstance(center, (list, tuple)) or len(center) != 2:
            raise ValueError(f"ignored_regions[{index}].center_xy must be a two-item array")
        radius = float(raw_region.get("radius", default_radius))
        if radius < 0:
            raise ValueError(f"ignored_regions[{index}].radius must be non-negative")
        regions.append(
            {
                "center_xy": [float(center[0]), float(center[1])],
                "radius": radius,
                "reason": raw_region.get("reason"),
            }
        )
    return regions


def _cell_is_ignored(x: float, y: float, ignored_regions: list[dict[str, Any]]) -> bool:
    for region in ignored_regions:
        cx, cy = region["center_xy"]
        if (x - cx) ** 2 + (y - cy) ** 2 <= region["radius"] ** 2:
            return True
    return False


def _wall_like_face_records(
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
) -> list[dict[str, Any]]:
    _, mesh = _read_mesh(mesh_path)
    if remove_ceiling:
        mesh, _ = remove_ceiling_if_present(
            mesh,
            z_quantile=ceiling_z_quantile,
            min_xy_coverage=min_ceiling_xy_coverage,
        )

    z_filter = resolve_z_filter_bounds(
        np.asarray(mesh.points),
        z_min=z_min,
        z_max=z_max,
        z_min_quantile=z_min_quantile,
        z_max_quantile=z_max_quantile,
    )
    samples = collect_wall_like_samples(
        mesh,
        normal_z_max_abs=normal_z_max_abs,
        z_min=z_filter["z_min"],
        z_max=z_filter["z_max"],
    )
    records: list[dict[str, Any]] = []
    for xyz, normal in zip(samples.xyz, samples.normals):
        angle = math.degrees(math.atan2(float(normal[1]), float(normal[0]))) % 180.0
        records.append(
            {
                "centroid_xy": np.asarray(xyz[:2], dtype=float),
                "normal_direction_deg": float(angle),
            }
        )
    return records


def _dominant_normal_near(
    records: list[dict[str, Any]],
    *,
    center_xy: list[float],
    radius: float,
) -> dict[str, Any]:
    center = np.asarray(center_xy, dtype=float)
    radius_sq = float(radius) ** 2
    angles = [
        float(record["normal_direction_deg"])
        for record in records
        if float(np.sum((np.asarray(record["centroid_xy"], dtype=float) - center) ** 2)) <= radius_sq
    ]
    triangle_count = len(angles)
    if triangle_count < MIN_LOCAL_WALL_LIKE_TRIANGLES:
        return {
            "dominant_normal_deg": None,
            "normal_peak_strength": 0.0,
            "wall_like_triangle_count": int(triangle_count),
        }

    bin_count = max(1, int(math.ceil(180.0 / LOCAL_NORMAL_BIN_DEGREES)))
    bins = np.zeros(bin_count, dtype=int)
    for angle in angles:
        index = int(math.floor((angle % 180.0) / LOCAL_NORMAL_BIN_DEGREES)) % bin_count
        bins[index] += 1
    half_window_bins = max(0, int(round(LOCAL_NORMAL_PEAK_WINDOW_DEGREES / LOCAL_NORMAL_BIN_DEGREES / 2.0)))
    smoothed = np.zeros_like(bins)
    for index in range(bin_count):
        smoothed[index] = sum(int(bins[(index + offset) % bin_count]) for offset in range(-half_window_bins, half_window_bins + 1))
    peak_index = int(np.argmax(smoothed))
    peak_count = int(smoothed[peak_index])
    rounded_angle = (
        round(((peak_index + 0.5) * LOCAL_NORMAL_BIN_DEGREES) / LOCAL_NORMAL_OUTPUT_STEP_DEGREES)
        * LOCAL_NORMAL_OUTPUT_STEP_DEGREES
    ) % 180.0
    return {
        "dominant_normal_deg": float(rounded_angle),
        "normal_peak_strength": float(peak_count / triangle_count),
        "wall_like_triangle_count": int(triangle_count),
    }


def _angle_distance_mod_180(a: float, b: float) -> float:
    diff = abs((float(a) - float(b)) % 180.0)
    return min(diff, 180.0 - diff)


def _wall_frame_from_normal(normal_direction_deg: float) -> tuple[np.ndarray, np.ndarray]:
    angle = math.radians(float(normal_direction_deg))
    normal = np.array([math.cos(angle), math.sin(angle)], dtype=float)
    tangent = np.array([-normal[1], normal[0]], dtype=float)
    return normal, tangent


def _approx_endpoints_near(
    records: list[dict[str, Any]],
    *,
    center_xy: list[float],
    normal_direction_deg: float | None,
    search_radius: float,
) -> dict[str, Any]:
    if normal_direction_deg is None:
        return {}
    center = np.asarray(center_xy, dtype=float)
    normal, tangent = _wall_frame_from_normal(normal_direction_deg)
    along_values: list[float] = []
    for record in records:
        if _angle_distance_mod_180(float(record["normal_direction_deg"]), float(normal_direction_deg)) > LOCAL_NORMAL_PEAK_WINDOW_DEGREES:
            continue
        rel = np.asarray(record["centroid_xy"], dtype=float) - center
        if abs(float(np.dot(rel, normal))) > LOCAL_ENDPOINT_SUPPORT_HALF_WIDTH:
            continue
        along = float(np.dot(rel, tangent))
        if abs(along) > search_radius:
            continue
        along_values.append(along)
    if len(along_values) < 2:
        return {}

    lower = float(np.quantile(along_values, LOCAL_ENDPOINT_QUANTILE))
    upper = float(np.quantile(along_values, 1.0 - LOCAL_ENDPOINT_QUANTILE))
    if upper - lower <= 1e-6:
        return {}
    start = center + tangent * lower
    end = center + tangent * upper
    return {
        "approx_endpoints": [
            [float(start[0]), float(start[1])],
            [float(end[0]), float(end[1])],
        ],
        "approx_length": float(upper - lower),
        "endpoint_estimate_method": "local_support_segment",
    }


def _world_to_image(
    x: float,
    y: float,
    *,
    bounds: list[float],
    width: int,
    height: int,
    padding_ratio: float,
) -> tuple[int, int]:
    xmin, xmax, ymin, ymax, *_ = bounds
    x_extent = max(float(xmax) - float(xmin), 1e-9)
    y_extent = max(float(ymax) - float(ymin), 1e-9)
    xy_extent = max(x_extent, y_extent)
    x_center = (float(xmin) + float(xmax)) / 2.0
    y_center = (float(ymin) + float(ymax)) / 2.0
    frame_extent = xy_extent * (1.0 + padding_ratio)
    frame_xmin = x_center - frame_extent / 2.0
    frame_ymin = y_center - frame_extent / 2.0
    px = int(round((float(x) - frame_xmin) / frame_extent * (width - 1)))
    py = int(round((1.0 - (float(y) - frame_ymin) / frame_extent) * (height - 1)))
    return px, py


def _draw_label(
    draw: ImageDraw.ImageDraw,
    position: tuple[int, int],
    label: str,
    *,
    color: str,
    font: ImageFont.ImageFont,
    font_size: int,
    image_size: tuple[int, int],
) -> None:
    pad = max(3, int(round(font_size * 0.20)))
    bbox = draw.textbbox(position, label, font=font, stroke_width=1)
    x, y = position
    if bbox[2] + pad >= image_size[0]:
        x -= (bbox[2] + pad) - image_size[0] + pad
    if bbox[0] - pad < 0:
        x += pad - bbox[0]
    if bbox[3] + pad >= image_size[1]:
        y -= (bbox[3] + pad) - image_size[1] + pad
    if bbox[1] - pad < 0:
        y += pad - bbox[1]
    position = (int(x), int(y))
    bbox = draw.textbbox(position, label, font=font, stroke_width=1)
    rect = (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad)
    draw.rounded_rectangle(rect, radius=3, fill=(255, 255, 255), outline=color, width=2)
    draw.text(position, label, fill=color, font=font, stroke_width=1, stroke_fill=(0, 0, 0))


def render_potential_wall_overlay(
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
    width, height = image.size
    font_size = max(12, int(round(min(image.size) / 55)))
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()

    bounds = analysis["bounds"]
    marker_radius = max(8, int(round(min(width, height) / 115)))
    line_width = max(5, int(round(min(width, height) / 130)))
    segment_length = max(
        float(analysis.get("bin_size", DEFAULT_POTENTIAL_WALL_BIN_SIZE)),
        float(analysis.get("ignore_radius", DEFAULT_IGNORE_RADIUS)) * 2.0,
    )
    labels: list[dict[str, Any]] = []

    for item in analysis.get("ranked_candidates", []):
        if not isinstance(item, dict):
            continue
        candidate = item.get("candidate_point") if isinstance(item.get("candidate_point"), dict) else {}
        center = candidate.get("center_xy")
        if not isinstance(center, list) or len(center) != 2:
            continue
        color = str(candidate.get("color") or "#ff9900")
        cx, cy = float(center[0]), float(center[1])
        point = _world_to_image(cx, cy, bounds=bounds, width=width, height=height, padding_ratio=padding_ratio)
        normal_deg = item.get("dominant_normal_deg")
        endpoints = item.get("approx_endpoints")
        if isinstance(endpoints, list) and len(endpoints) == 2:
            p0 = _world_to_image(
                endpoints[0][0],
                endpoints[0][1],
                bounds=bounds,
                width=width,
                height=height,
                padding_ratio=padding_ratio,
            )
            p1 = _world_to_image(
                endpoints[1][0],
                endpoints[1][1],
                bounds=bounds,
                width=width,
                height=height,
                padding_ratio=padding_ratio,
            )
            draw.line([p0, p1], fill=(0, 0, 0), width=line_width + 3)
            draw.line([p0, p1], fill=color, width=line_width)
        elif isinstance(normal_deg, (int, float)):
            wall_deg = (float(normal_deg) + 90.0) % 180.0
            angle = math.radians(wall_deg)
            dx = math.cos(angle) * segment_length / 2.0
            dy = math.sin(angle) * segment_length / 2.0
            p0 = _world_to_image(cx - dx, cy - dy, bounds=bounds, width=width, height=height, padding_ratio=padding_ratio)
            p1 = _world_to_image(cx + dx, cy + dy, bounds=bounds, width=width, height=height, padding_ratio=padding_ratio)
            draw.line([p0, p1], fill=(0, 0, 0), width=line_width + 3)
            draw.line([p0, p1], fill=color, width=line_width)
        draw.ellipse(
            (
                point[0] - marker_radius,
                point[1] - marker_radius,
                point[0] + marker_radius,
                point[1] + marker_radius,
            ),
            fill=color,
            outline=(0, 0, 0),
            width=max(2, line_width // 2),
        )
        label = str(candidate.get("id") or f"rank_{item.get('rank')}").replace("potential_wall_", "pw_")
        label_pos = (point[0] + marker_radius + 4, point[1] - marker_radius)
        _draw_label(draw, label_pos, label, color=color, font=font, font_size=font_size, image_size=image.size)
        labels.append({"id": str(candidate.get("id") or item.get("rank")), "pixel": [int(point[0]), int(point[1])]})

    image.save(target_path)
    return {"path": str(target_path), "base_image_path": str(image_path), "label_positions": labels}


def _masked_density(
    density: np.ndarray,
    bounds: list[float],
    bin_size: float,
    known_walls: list[WallOverlaySpec],
    ignored_regions: list[dict[str, Any]],
    *,
    wall_coverage_distance: float,
) -> np.ndarray:
    xmin, _, ymin, *_ = bounds
    masked = density.copy()
    for iy in range(masked.shape[0]):
        for ix in range(masked.shape[1]):
            if masked[iy, ix] <= 0.0:
                continue
            x = xmin + (ix + 0.5) * bin_size
            y = ymin + (iy + 0.5) * bin_size
            if _cell_is_covered(x, y, known_walls, min_distance=wall_coverage_distance, bounds=bounds) or _cell_is_ignored(
                x,
                y,
                ignored_regions,
            ):
                masked[iy, ix] = 0.0
    return masked


def find_potential_wall(
    mesh_path: str | Path,
    *,
    known_walls: list[dict[str, Any]] | None = None,
    ignored_regions: list[dict[str, Any]] | None = None,
    bin_size: float = DEFAULT_POTENTIAL_WALL_BIN_SIZE,
    ignore_radius: float = DEFAULT_IGNORE_RADIUS,
    top_k: int = DEFAULT_TOP_K,
    z_min: float | None = None,
    z_max: float | None = None,
    z_min_quantile: float = DEFAULT_POTENTIAL_Z_MIN_QUANTILE,
    z_max_quantile: float = DEFAULT_Z_MAX_QUANTILE,
    normal_z_max_abs: float = 0.28,
    remove_ceiling: bool = True,
    ceiling_z_quantile: float = 0.97,
    min_ceiling_xy_coverage: float = 0.2,
) -> dict[str, Any]:
    """Find the highest density cell not covered by existing wall hypotheses."""

    if bin_size <= 0:
        raise ValueError("bin_size must be positive")
    if ignore_radius < 0:
        raise ValueError("ignore_radius must be non-negative")
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    walls = validate_wall_overlays(known_walls)
    ignored = _validate_ignored_regions(ignored_regions, ignore_radius)
    density_result = build_wall_density_map(
        mesh_path,
        bin_size=bin_size,
        normal_z_max_abs=normal_z_max_abs,
        z_min=z_min,
        z_max=z_max,
        z_min_quantile=z_min_quantile,
        z_max_quantile=z_max_quantile,
        remove_ceiling=remove_ceiling,
        ceiling_z_quantile=ceiling_z_quantile,
        min_ceiling_xy_coverage=min_ceiling_xy_coverage,
    )
    density = np.asarray(density_result["density"], dtype=float)
    bounds = density_result["bounds"]
    xmin, xmax, ymin, ymax, *_ = bounds
    wall_coverage_distance = bin_size / 2.0
    masked = _masked_density(
        density,
        bounds,
        bin_size,
        walls,
        ignored,
        wall_coverage_distance=wall_coverage_distance,
    )

    candidate_indices = np.argwhere(masked > 0.0)
    if candidate_indices.size == 0:
        return {
            "mesh_path": density_result["mesh_path"],
            "found": False,
            "reason": "all nonzero density cells are covered by known_walls/ignored_regions or density is empty",
            "bounds": bounds,
            "z_filter": density_result["z_filter"],
            "known_wall_count": len(walls),
            "ignored_region_count": len(ignored),
        }

    sorted_indices = sorted(
        ((float(masked[iy, ix]), int(iy), int(ix)) for iy, ix in candidate_indices),
        key=lambda item: item[0],
        reverse=True,
    )
    wall_like_records = _wall_like_face_records(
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
    ranked_candidates = []
    for rank, (score, iy, ix) in enumerate(sorted_indices[:top_k], start=1):
        x = xmin + (ix + 0.5) * bin_size
        y = ymin + (iy + 0.5) * bin_size
        orientation = _dominant_normal_near(
            wall_like_records,
            center_xy=[float(x), float(y)],
            radius=max(float(ignore_radius), float(bin_size) / 2.0),
        )
        endpoint_estimate = _approx_endpoints_near(
            wall_like_records,
            center_xy=[float(x), float(y)],
            normal_direction_deg=orientation["dominant_normal_deg"] if isinstance(orientation["dominant_normal_deg"], (int, float)) else None,
            search_radius=max(float(ignore_radius), float(bin_size)) * LOCAL_ENDPOINT_ALONG_RADIUS_MULTIPLIER,
        )
        ignore_region_hint = {
            "center_xy": [float(x), float(y)],
            "radius": float(ignore_radius),
            "reason": f"reject potential_wall_{rank - 1} after visual inspection",
        }
        candidate_point = {
            "id": f"potential_wall_{rank - 1}",
            "center_xy": [float(x), float(y)],
            "color": "#ff9900",
        }
        density_peak = {
            "score": score,
            "grid_index": [int(iy), int(ix)],
            "center_xy": [float(x), float(y)],
            "bin_bounds": [
                float(xmin + ix * bin_size),
                float(xmin + (ix + 1) * bin_size),
                float(ymin + iy * bin_size),
                float(ymin + (iy + 1) * bin_size),
            ],
            **orientation,
            **endpoint_estimate,
        }
        ranked_candidates.append(
            {
                "rank": rank,
                "candidate_point": candidate_point,
                "score": score,
                **orientation,
                **endpoint_estimate,
                "density_peak": density_peak,
                "ignore_region_hint": ignore_region_hint,
            }
        )

    best = ranked_candidates[0]
    return {
        "mesh_path": density_result["mesh_path"],
        "found": True,
        "candidate_point": best["candidate_point"],
        "density_peak": best["density_peak"],
        "score": best["score"],
        "dominant_normal_deg": best["dominant_normal_deg"],
        "normal_peak_strength": best["normal_peak_strength"],
        "wall_like_triangle_count": best["wall_like_triangle_count"],
        **(
            {
                "approx_endpoints": best["approx_endpoints"],
                "approx_length": best["approx_length"],
                "endpoint_estimate_method": best["endpoint_estimate_method"],
            }
            if "approx_endpoints" in best
            else {}
        ),
        "ignore_region_hint": best["ignore_region_hint"],
        "ranked_candidates": ranked_candidates,
        "bounds": bounds,
        "bin_size": float(bin_size),
        "wall_coverage_distance": float(wall_coverage_distance),
        "ignore_radius": float(ignore_radius),
        "candidate_center_method": "center of the uncovered density-map bin with maximum score",
        "z_filter": density_result["z_filter"],
        "known_wall_count": len(walls),
        "ignored_region_count": len(ignored),
        "note": "This is an approximate center of a coarse high-density bin; verify with renders and support scoring.",
    }


def _default_image_path(mesh_path: str) -> str:
    source = Path(mesh_path).expanduser().resolve()
    return str(source.with_name(f"{source.stem}_potential_wall.png"))


def _default_json_path(mesh_path: str) -> str:
    source = Path(mesh_path).expanduser().resolve()
    return str(source.with_name(f"{source.stem}_potential_wall.json"))


def run_potential_wall_tool(
    mesh_path: str | Path,
    *,
    output_modality: OutputModality = "json",
    output_path: str | None = None,
    image_path: str | None = None,
    width: int = DEFAULT_RENDER_WIDTH,
    height: int = DEFAULT_RENDER_HEIGHT,
    padding_ratio: float = DEFAULT_RENDER_PADDING_RATIO,
    grid: bool = True,
    known_walls: list[dict[str, Any]] | None = None,
    ignored_regions: list[dict[str, Any]] | None = None,
    bin_size: float = DEFAULT_POTENTIAL_WALL_BIN_SIZE,
    ignore_radius: float = DEFAULT_IGNORE_RADIUS,
    top_k: int = DEFAULT_TOP_K,
    z_min: float | None = None,
    z_max: float | None = None,
    z_min_quantile: float = DEFAULT_POTENTIAL_Z_MIN_QUANTILE,
    z_max_quantile: float = DEFAULT_Z_MAX_QUANTILE,
    normal_z_max_abs: float = 0.28,
    remove_ceiling: bool = True,
    ceiling_z_quantile: float = 0.97,
    min_ceiling_xy_coverage: float = 0.2,
) -> dict[str, Any]:
    if output_modality not in {"json", "image", "all"}:
        raise ValueError("output_modality must be one of: json, image, all")
    analysis = find_potential_wall(
        mesh_path,
        known_walls=known_walls,
        ignored_regions=ignored_regions,
        bin_size=bin_size,
        ignore_radius=ignore_radius,
        top_k=top_k,
        z_min=z_min,
        z_max=z_max,
        z_min_quantile=z_min_quantile,
        z_max_quantile=z_max_quantile,
        normal_z_max_abs=normal_z_max_abs,
        remove_ceiling=remove_ceiling,
        ceiling_z_quantile=ceiling_z_quantile,
        min_ceiling_xy_coverage=min_ceiling_xy_coverage,
    )
    result: dict[str, Any] = dict(analysis) if output_modality in {"json", "all"} else {
        "found": analysis.get("found"),
        "candidate_count": len(analysis.get("ranked_candidates", [])) if isinstance(analysis.get("ranked_candidates"), list) else 0,
    }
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
        grid_result = {"enabled": False}
        if grid:
            x_center = analysis["bounds"][0] + (analysis["bounds"][1] - analysis["bounds"][0]) / 2.0
            y_center = analysis["bounds"][2] + (analysis["bounds"][3] - analysis["bounds"][2]) / 2.0
            xy_extent = max(
                float(analysis["bounds"][1]) - float(analysis["bounds"][0]),
                float(analysis["bounds"][3]) - float(analysis["bounds"][2]),
            )
            frame_extent = xy_extent * (1.0 + padding_ratio)
            grid_result = draw_coordinate_grid(
                base_path,
                x_min=x_center - frame_extent / 2.0,
                x_max=x_center + frame_extent / 2.0,
                y_min=y_center - frame_extent / 2.0,
                y_max=y_center + frame_extent / 2.0,
                style="dark",
            )
        result["image"] = render_potential_wall_overlay(
            analysis,
            base_image_path=base_path,
            output_path=overlay_path,
            padding_ratio=padding_ratio,
        )
        result["image"]["grid"] = grid_result
    if output_path and output_modality in {"json", "all"}:
        json_path = Path(output_path).expanduser().resolve()
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
        result["json_path"] = str(json_path)
    return result


class FindPotentialWallInvocation(BaseToolInvocation[FindPotentialWallParams, dict[str, Any]]):
    """Invocation for find_potential_wall."""

    def get_description(self) -> str:
        return f"Find potential missed wall in {self.params.mesh_path!r}"

    async def execute(self) -> ToolResult:
        try:
            result = await asyncio.to_thread(
                run_potential_wall_tool,
                self.params.mesh_path,
                output_modality=self.params.output_modality,
                output_path=self.params.output_path,
                image_path=self.params.image_path,
                width=self.params.width,
                height=self.params.height,
                padding_ratio=self.params.padding_ratio,
                grid=self.params.grid,
                known_walls=self.params.known_walls,
                ignored_regions=self.params.ignored_regions,
                bin_size=self.params.bin_size,
                ignore_radius=self.params.ignore_radius,
                top_k=self.params.top_k,
                z_min=self.params.z_min,
                z_max=self.params.z_max,
                z_min_quantile=self.params.z_min_quantile,
                z_max_quantile=self.params.z_max_quantile,
                normal_z_max_abs=self.params.normal_z_max_abs,
                remove_ceiling=self.params.remove_ceiling,
                ceiling_z_quantile=self.params.ceiling_z_quantile,
                min_ceiling_xy_coverage=self.params.min_ceiling_xy_coverage,
            )
            return ToolResult(output=result)
        except (FileNotFoundError, ValueError) as exc:
            return ToolResult(error=str(exc))
        except Exception as exc:
            return ToolResult(error=f"Error finding potential wall: {exc}")


class FindPotentialWallTool(BaseDeclarativeTool):
    """Declarative tool for finding missed wall hints."""

    def __init__(self) -> None:
        schema = make_tool_schema(
            name="find_potential_wall",
            description=(
                "Find the highest coarse density-map bin that is not covered by known wall "
                "hypotheses. Each candidate includes a local dominant normal direction estimate "
                "when enough wall-like triangles are present. Uses a higher default z_min_quantile "
                "to avoid low furniture."
            ),
            parameters={
                "mesh_path": {"type": "string", "description": "Path to an aligned .ply mesh."},
                "output_modality": {
                    "type": "string",
                    "enum": ["json", "image", "all"],
                    "description": "Return JSON only, image only, or both JSON and annotated top-down image.",
                },
                "output_path": {"type": "string", "description": "Optional JSON output path. Runner-managed."},
                "image_path": {"type": "string", "description": "Optional annotated image output path. Runner-managed."},
                "width": {"type": "integer", "description": "Annotated image width in pixels."},
                "height": {"type": "integer", "description": "Annotated image height in pixels."},
                "padding_ratio": {"type": "number", "description": "Top-down render padding ratio."},
                "grid": {
                    "type": "boolean",
                    "description": "Draw a coordinate grid under candidate annotations. Defaults to true.",
                },
                "known_walls": {"type": "array", "items": {"type": "object"}, "description": "Existing wall specs to ignore."},
                "ignored_regions": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Previously rejected regions to ignore, each with center_xy and optional radius.",
                },
                "bin_size": {"type": "number", "description": "Density grid bin size in meters."},
                "ignore_radius": {"type": "number", "description": "Default radius for ignored regions and returned ignore_region_hint."},
                "top_k": {"type": "integer", "description": "Number of ranked candidates to return."},
                "z_min": {"type": "number", "description": "Optional absolute z minimum."},
                "z_max": {"type": "number", "description": "Optional absolute z maximum."},
                "z_min_quantile": {"type": "number", "description": "Default 0.60 to reduce furniture hits."},
                "z_max_quantile": {"type": "number", "description": "Default 0.99."},
                "normal_z_max_abs": {"type": "number", "description": "Max abs normal Z for vertical faces."},
                "remove_ceiling": {"type": "boolean", "description": "Remove detected ceiling first."},
                "ceiling_z_quantile": {"type": "number", "description": "Upper z quantile for ceiling removal."},
                "min_ceiling_xy_coverage": {"type": "number", "description": "Minimum upper-band XY coverage for ceiling removal."},
            },
            required=["mesh_path"],
        )
        super().__init__("find_potential_wall", schema)

    async def build(self, params: dict[str, Any]) -> FindPotentialWallInvocation:
        validated = validate_tool_params(FindPotentialWallParams, params)
        return FindPotentialWallInvocation(validated)


async def _run_cli(args: argparse.Namespace) -> int:
    invocation = await FindPotentialWallTool().build(
        {
            "mesh_path": args.mesh_path,
            "output_modality": args.output_modality,
            "output_path": args.output_path,
            "image_path": args.image_path,
            "width": args.width,
            "height": args.height,
            "padding_ratio": args.padding_ratio,
            "grid": args.grid,
            "known_walls": json.loads(args.known_walls) if args.known_walls else None,
            "ignored_regions": json.loads(args.ignored_regions) if args.ignored_regions else None,
            "bin_size": args.bin_size,
            "ignore_radius": args.ignore_radius,
            "top_k": args.top_k,
            "z_min": args.z_min,
            "z_max": args.z_max,
            "z_min_quantile": args.z_min_quantile,
            "z_max_quantile": args.z_max_quantile,
            "normal_z_max_abs": args.normal_z_max_abs,
            "remove_ceiling": not args.keep_ceiling,
            "ceiling_z_quantile": args.ceiling_z_quantile,
            "min_ceiling_xy_coverage": args.min_ceiling_xy_coverage,
        }
    )
    result = await invocation.execute()
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    return 0 if result.is_success() else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Find potential missed wall.")
    parser.add_argument("mesh_path")
    parser.add_argument("--output-modality", choices=["json", "image", "all"], default="json")
    parser.add_argument("--output-path", help="Optional JSON output path")
    parser.add_argument("--image-path", help="Optional annotated image output path")
    parser.add_argument("--width", type=int, default=DEFAULT_RENDER_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_RENDER_HEIGHT)
    parser.add_argument("--padding-ratio", type=float, default=DEFAULT_RENDER_PADDING_RATIO)
    parser.add_argument("--grid", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--known-walls", help="JSON array of known wall specs")
    parser.add_argument("--ignored-regions", help="JSON array of rejected regions with center_xy and optional radius")
    parser.add_argument("--bin-size", type=float, default=DEFAULT_POTENTIAL_WALL_BIN_SIZE)
    parser.add_argument("--ignore-radius", type=float, default=DEFAULT_IGNORE_RADIUS)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--z-min", type=float, default=None)
    parser.add_argument("--z-max", type=float, default=None)
    parser.add_argument("--z-min-quantile", type=float, default=DEFAULT_POTENTIAL_Z_MIN_QUANTILE)
    parser.add_argument("--z-max-quantile", type=float, default=DEFAULT_Z_MAX_QUANTILE)
    parser.add_argument("--normal-z-max-abs", type=float, default=0.28)
    parser.add_argument("--keep-ceiling", action="store_true")
    parser.add_argument("--ceiling-z-quantile", type=float, default=0.97)
    parser.add_argument("--min-ceiling-xy-coverage", type=float, default=0.2)
    return asyncio.run(_run_cli(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
