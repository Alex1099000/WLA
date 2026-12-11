"""Diagnostic tools for evaluating proposed room walls."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np

from tools.base import (
    BaseDeclarativeTool,
    BaseToolInvocation,
    ToolParamsModel,
    ToolResult,
    make_tool_schema,
    validate_tool_params,
)
from tools.rendering import _read_mesh, remove_ceiling_if_present
from tools.wall_samples import collect_wall_like_samples, sample_summary
from tools.wall_overlays import WallOverlaySpec

DEFAULT_SUPPORT_HALF_WIDTH = 0.20
DEFAULT_NORMAL_Z_MAX_ABS = 0.28
DEFAULT_SEGMENT_LENGTH = 0.25
DEFAULT_MIN_SEGMENT_SUPPORT_AREA = 0.01


class ScoreWallSupportParams(ToolParamsModel):
    """Parameters for score_wall_support."""

    mesh_path: str
    wall: dict[str, Any]
    z_min: float | None = None
    z_max: float | None = None
    support_half_width: float = DEFAULT_SUPPORT_HALF_WIDTH
    normal_z_max_abs: float = DEFAULT_NORMAL_Z_MAX_ABS
    segment_length: float = DEFAULT_SEGMENT_LENGTH
    min_segment_support_area: float = DEFAULT_MIN_SEGMENT_SUPPORT_AREA
    remove_ceiling: bool = True
    ceiling_z_quantile: float = 0.97
    min_ceiling_xy_coverage: float = 0.2


def _wall_segment_frame(wall: WallOverlaySpec) -> tuple[np.ndarray, np.ndarray, float]:
    left = np.array(wall.left, dtype=float)
    right = np.array(wall.right, dtype=float)
    direction = right - left
    length = float(np.linalg.norm(direction))
    if length <= 1e-9:
        raise ValueError("wall length must be positive")
    return left, direction / length, length


def _project_point_to_wall(point_xy: np.ndarray, left: np.ndarray, unit: np.ndarray) -> tuple[float, float]:
    relative = point_xy - left
    along = float(np.dot(relative, unit))
    perpendicular = float(abs(unit[0] * relative[1] - unit[1] * relative[0]))
    return along, perpendicular


def score_wall_support(
    mesh_path: str | Path,
    *,
    wall: dict[str, Any],
    z_min: float | None = None,
    z_max: float | None = None,
    support_half_width: float = DEFAULT_SUPPORT_HALF_WIDTH,
    normal_z_max_abs: float = DEFAULT_NORMAL_Z_MAX_ABS,
    segment_length: float = DEFAULT_SEGMENT_LENGTH,
    min_segment_support_area: float = DEFAULT_MIN_SEGMENT_SUPPORT_AREA,
    remove_ceiling: bool = True,
    ceiling_z_quantile: float = 0.97,
    min_ceiling_xy_coverage: float = 0.2,
) -> dict[str, Any]:
    """Score how much vertical mesh area or point density supports a proposed wall."""

    wall_spec = WallOverlaySpec(**wall)
    resolved_z_min = float(z_min if z_min is not None else wall_spec.z_min)
    resolved_z_max = float(z_max if z_max is not None else wall_spec.z_max)
    if resolved_z_min >= resolved_z_max:
        raise ValueError("z_min must be smaller than z_max")
    if support_half_width <= 0:
        raise ValueError("support_half_width must be positive")
    if not 0.0 < normal_z_max_abs <= 1.0:
        raise ValueError("normal_z_max_abs must be in the (0, 1] range")
    if segment_length <= 0:
        raise ValueError("segment_length must be positive")
    if min_segment_support_area < 0:
        raise ValueError("min_segment_support_area must be non-negative")

    source_path, mesh = _read_mesh(mesh_path)
    ceiling_filter = None
    if remove_ceiling:
        mesh, ceiling_filter = remove_ceiling_if_present(
            mesh,
            z_quantile=ceiling_z_quantile,
            min_xy_coverage=min_ceiling_xy_coverage,
        )

    left, unit, wall_length = _wall_segment_frame(wall_spec)
    wall_z_min = resolved_z_min
    wall_z_max = resolved_z_max
    wall_height = float(resolved_z_max - resolved_z_min)
    wall_area = wall_length * wall_height
    if wall_area <= 0.0:
        raise ValueError("resolved wall area must be positive")

    samples = collect_wall_like_samples(
        mesh,
        normal_z_max_abs=normal_z_max_abs,
        z_min=resolved_z_min,
        z_max=resolved_z_max,
    )
    supporting_area = 0.0
    candidate_face_count = 0
    accepted_face_count = 0
    segment_count = max(1, int(np.ceil(wall_length / segment_length)))
    segment_area = np.zeros(segment_count, dtype=float)

    for xyz, normal, weight in zip(samples.xyz, samples.normals, samples.weights):
        along, distance = _project_point_to_wall(np.asarray(xyz[:2], dtype=float), left, unit)
        if distance > support_half_width or not 0.0 <= along <= wall_length:
            continue

        candidate_face_count += 1
        if float(weight) <= 0.0:
            continue
        normal_xy_strength = float(np.linalg.norm(normal[:2]))
        weighted_area = float(weight) * normal_xy_strength
        supporting_area += weighted_area
        accepted_face_count += 1
        segment_idx = min(segment_count - 1, max(0, int(along / wall_length * segment_count)))
        segment_area[segment_idx] += weighted_area

    support_ratio = supporting_area / wall_area
    supported_segments = int(np.count_nonzero(segment_area >= min_segment_support_area))
    return {
        "mesh_path": str(source_path),
        "wall": {
            "id": wall_spec.id,
            "left": [float(value) for value in wall_spec.left],
            "right": [float(value) for value in wall_spec.right],
            "z_min": wall_z_min,
            "z_max": wall_z_max,
        },
        "z_range": [float(resolved_z_min), float(resolved_z_max)],
        "support_half_width": float(support_half_width),
        "wall_length": float(wall_length),
        "wall_height": float(wall_height),
        "wall_area": float(wall_area),
        "wall_area_formula": "wall_length * (z_max - z_min)",
        "supporting_face_area": float(supporting_area),
        **sample_summary(samples),
        "support_area_method": (
            "triangle_area * normal_xy_strength"
            if samples.geometry_kind == "mesh_faces"
            else "point_surfel_area * normal_xy_strength"
        )
        + ", for vertical samples whose z is inside z_range and whose xy is within support_half_width of the wall segment",
        "support_ratio": float(support_ratio),
        "supported_segments": supported_segments,
        "total_segments": int(segment_count),
        "segment_length": float(segment_length),
        "min_segment_support_area": float(min_segment_support_area),
        "candidate_face_count": int(candidate_face_count),
        "accepted_face_count": int(accepted_face_count),
        "ceiling_filter": ceiling_filter,
        "note": (
            "Low support_ratio is diagnostic evidence, not a hard rejection: scan noise, "
            "occlusions, and reconstruction gaps can hide a geometrically valid wall."
        ),
    }


class ScoreWallSupportInvocation(BaseToolInvocation[ScoreWallSupportParams, dict[str, Any]]):
    """Invocation for score_wall_support."""

    def get_description(self) -> str:
        return f"Score wall support for {self.params.wall.get('id', '<unnamed>')!r}"

    async def execute(self) -> ToolResult:
        try:
            result = await asyncio.to_thread(
                score_wall_support,
                self.params.mesh_path,
                wall=self.params.wall,
                z_min=self.params.z_min,
                z_max=self.params.z_max,
                support_half_width=self.params.support_half_width,
                normal_z_max_abs=self.params.normal_z_max_abs,
                segment_length=self.params.segment_length,
                min_segment_support_area=self.params.min_segment_support_area,
                remove_ceiling=self.params.remove_ceiling,
                ceiling_z_quantile=self.params.ceiling_z_quantile,
                min_ceiling_xy_coverage=self.params.min_ceiling_xy_coverage,
            )
            return ToolResult(output=result)
        except (FileNotFoundError, ValueError) as exc:
            return ToolResult(error=str(exc))
        except Exception as exc:
            return ToolResult(error=f"Error scoring wall support: {exc}")


class ScoreWallSupportTool(BaseDeclarativeTool):
    """Declarative tool for wall support scoring."""

    def __init__(self) -> None:
        schema = make_tool_schema(
            name="score_wall_support",
            description=(
                "Score how much vertical mesh area or point-cloud density supports a proposed wall segment. "
                "This is diagnostic evidence and should not be used as a hard rejection."
            ),
            parameters={
                "mesh_path": {"type": "string", "description": "Path to an aligned .ply mesh."},
                "wall": {"type": "object", "description": "Wall spec with id, left, right, z_min, and z_max."},
                "z_min": {"type": "number", "description": "Optional override for wall.z_min."},
                "z_max": {"type": "number", "description": "Optional override for wall.z_max."},
                "support_half_width": {
                    "type": "number",
                    "description": "Distance from wall center to each side of support band. Defaults to 0.20m.",
                },
                "normal_z_max_abs": {"type": "number", "description": "Max abs normal Z for vertical faces."},
                "segment_length": {"type": "number", "description": "Wall length segment size used for internal support bins."},
                "min_segment_support_area": {"type": "number", "description": "Minimum supported area for a segment to count as covered."},
                "remove_ceiling": {"type": "boolean", "description": "Remove detected ceiling before scoring."},
                "ceiling_z_quantile": {"type": "number", "description": "Upper z quantile for ceiling removal."},
                "min_ceiling_xy_coverage": {"type": "number", "description": "Minimum upper-band XY coverage for ceiling removal."},
            },
            required=["mesh_path", "wall"],
        )
        super().__init__("score_wall_support", schema)

    async def build(self, params: dict[str, Any]) -> ScoreWallSupportInvocation:
        validated = validate_tool_params(ScoreWallSupportParams, params)
        return ScoreWallSupportInvocation(validated)


async def _run_score_cli(args: argparse.Namespace) -> int:
    invocation = await ScoreWallSupportTool().build(
        {
            "mesh_path": args.mesh_path,
            "wall": json.loads(args.wall),
            "z_min": args.z_min,
            "z_max": args.z_max,
            "support_half_width": args.support_half_width,
            "normal_z_max_abs": args.normal_z_max_abs,
            "segment_length": args.segment_length,
            "min_segment_support_area": args.min_segment_support_area,
            "remove_ceiling": not args.keep_ceiling,
            "ceiling_z_quantile": args.ceiling_z_quantile,
            "min_ceiling_xy_coverage": args.min_ceiling_xy_coverage,
        }
    )
    result = await invocation.execute()
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    return 0 if result.is_success() else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Score proposed wall support.")
    parser.add_argument("mesh_path")
    parser.add_argument("--wall", required=True, help="JSON wall spec")
    parser.add_argument("--z-min", type=float)
    parser.add_argument("--z-max", type=float)
    parser.add_argument("--support-half-width", type=float, default=DEFAULT_SUPPORT_HALF_WIDTH)
    parser.add_argument("--normal-z-max-abs", type=float, default=DEFAULT_NORMAL_Z_MAX_ABS)
    parser.add_argument("--segment-length", type=float, default=DEFAULT_SEGMENT_LENGTH)
    parser.add_argument("--min-segment-support-area", type=float, default=DEFAULT_MIN_SEGMENT_SUPPORT_AREA)
    parser.add_argument("--keep-ceiling", action="store_true")
    parser.add_argument("--ceiling-z-quantile", type=float, default=0.97)
    parser.add_argument("--min-ceiling-xy-coverage", type=float, default=0.2)
    return asyncio.run(_run_score_cli(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
