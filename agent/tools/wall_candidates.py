"""Find axis-aligned wall plane candidates from vertical mesh faces."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyvista as pv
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
from tools.wall_geometry import cell_faces, polygon_area, polygon_normal
from tools.wall_samples import collect_wall_like_samples, sample_summary

OutputModality = Literal["json", "image", "all"]

_PALETTE = [
    "#e6194b",
    "#3cb44b",
    "#4363d8",
    "#f58231",
    "#911eb4",
    "#46f0f0",
    "#f032e6",
    "#bcf60c",
    "#fabebe",
    "#008080",
    "#e6beff",
    "#9a6324",
    "#fffac8",
    "#800000",
    "#aaffc3",
    "#808000",
]

DEFAULT_WALL_BIN_SIZE = 0.16
DEFAULT_WALL_TOP_K = 4
DEFAULT_Z_MIN_QUANTILE = 0.15
DEFAULT_Z_MAX_QUANTILE = 0.99
DEFAULT_RENDER_WIDTH, DEFAULT_RENDER_HEIGHT = DEFAULT_RENDER_IMAGE_SIZE


class AxisAlignedWallCandidateParams(ToolParamsModel):
    """Parameters for find_axis_aligned_wall_candidates."""

    mesh_path: str
    output_modality: OutputModality = "all"
    output_path: str | None = None
    image_path: str | None = None
    width: int = DEFAULT_RENDER_WIDTH
    height: int = DEFAULT_RENDER_HEIGHT
    padding_ratio: float = DEFAULT_RENDER_PADDING_RATIO
    bin_size: float = DEFAULT_WALL_BIN_SIZE
    top_k: int = DEFAULT_WALL_TOP_K
    normal_z_max_abs: float = 0.28
    z_min: float | None = None
    z_max: float | None = None
    z_min_quantile: float = DEFAULT_Z_MIN_QUANTILE
    z_max_quantile: float = DEFAULT_Z_MAX_QUANTILE
    axis_dominance_ratio: float = 1.4
    axis_normal_min_abs: float = 0.65
    remove_ceiling: bool = True
    ceiling_z_quantile: float = 0.97
    min_ceiling_xy_coverage: float = 0.2


def _default_image_path(mesh_path: str) -> str:
    source = Path(mesh_path).expanduser().resolve()
    return str(source.with_name(f"{source.stem}_wall_candidates.png"))


def _default_json_path(mesh_path: str) -> str:
    source = Path(mesh_path).expanduser().resolve()
    return str(source.with_name(f"{source.stem}_wall_candidates.json"))


def _cell_faces(poly: pv.PolyData) -> list[np.ndarray]:
    return cell_faces(poly)


def _polygon_area(points: np.ndarray) -> float:
    return polygon_area(points)


def _polygon_normal(points: np.ndarray) -> np.ndarray:
    return polygon_normal(points)


def _histogram_candidates(
    values: list[tuple[float, float]],
    *,
    axis: str,
    bin_size: float,
    top_k: int,
) -> list[dict[str, Any]]:
    bins: dict[int, float] = {}
    for value, weight in values:
        bin_index = int(np.floor(value / bin_size))
        bins[bin_index] = bins.get(bin_index, 0.0) + weight

    candidates = []
    for idx, (bin_index, score) in enumerate(
        sorted(bins.items(), key=lambda item: item[1], reverse=True)[:top_k],
        start=1,
    ):
        candidate_id = f"{axis.upper()}{idx:02d}"
        bin_min = bin_index * bin_size
        bin_max = bin_min + bin_size
        coordinate = bin_min + bin_size / 2.0
        candidates.append(
            {
                "id": candidate_id,
                "axis": axis,
                "coordinate": float(coordinate),
                "bin_min": float(bin_min),
                "bin_max": float(bin_max),
                "score": float(score),
                "color": _PALETTE[(idx - 1) % len(_PALETTE)],
            }
        )
    return candidates


def resolve_z_filter_bounds(
    points: np.ndarray,
    *,
    z_min: float | None = None,
    z_max: float | None = None,
    z_min_quantile: float = DEFAULT_Z_MIN_QUANTILE,
    z_max_quantile: float = DEFAULT_Z_MAX_QUANTILE,
) -> dict[str, Any]:
    """Resolve vertical face centroid filter bounds from absolute values or quantiles."""

    if points.size == 0:
        raise ValueError("points must not be empty")
    if z_min is None:
        if not 0.0 <= z_min_quantile <= 1.0:
            raise ValueError("z_min_quantile must be in the [0, 1] range")
        resolved_z_min = float(np.quantile(points[:, 2], z_min_quantile))
        z_min_source = "quantile"
    else:
        resolved_z_min = float(z_min)
        z_min_source = "absolute"

    if z_max is None:
        if not 0.0 <= z_max_quantile <= 1.0:
            raise ValueError("z_max_quantile must be in the [0, 1] range")
        resolved_z_max = float(np.quantile(points[:, 2], z_max_quantile))
        z_max_source = "quantile"
    else:
        resolved_z_max = float(z_max)
        z_max_source = "absolute"

    if resolved_z_min >= resolved_z_max:
        raise ValueError("resolved z_min must be smaller than resolved z_max")

    return {
        "z_min": resolved_z_min,
        "z_max": resolved_z_max,
        "z_min_source": z_min_source,
        "z_max_source": z_max_source,
        "z_min_quantile": float(z_min_quantile),
        "z_max_quantile": float(z_max_quantile),
        "z_min_absolute": float(z_min) if z_min is not None else None,
        "z_max_absolute": float(z_max) if z_max is not None else None,
    }


def find_axis_aligned_wall_candidates(
    mesh_path: str | Path,
    *,
    bin_size: float = DEFAULT_WALL_BIN_SIZE,
    top_k: int = DEFAULT_WALL_TOP_K,
    normal_z_max_abs: float = 0.28,
    z_min: float | None = None,
    z_max: float | None = None,
    z_min_quantile: float = DEFAULT_Z_MIN_QUANTILE,
    z_max_quantile: float = DEFAULT_Z_MAX_QUANTILE,
    axis_dominance_ratio: float = 1.4,
    axis_normal_min_abs: float = 0.65,
    remove_ceiling: bool = True,
    ceiling_z_quantile: float = 0.97,
    min_ceiling_xy_coverage: float = 0.2,
) -> dict[str, Any]:
    """Find X/Y axis-aligned wall candidates using vertical-sample histograms."""

    if bin_size <= 0:
        raise ValueError("bin_size must be positive")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    source_path, mesh = _read_mesh(mesh_path)
    ceiling_filter = None
    if remove_ceiling:
        mesh, ceiling_filter = remove_ceiling_if_present(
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
    x_values = []
    y_values = []
    for xyz, normal, weight in zip(samples.xyz, samples.normals, samples.weights):
        nx = abs(float(normal[0]))
        ny = abs(float(normal[1]))
        if nx > ny * axis_dominance_ratio and nx > axis_normal_min_abs:
            x_values.append((float(xyz[0]), float(weight) * nx))
        if ny > nx * axis_dominance_ratio and ny > axis_normal_min_abs:
            y_values.append((float(xyz[1]), float(weight) * ny))

    bounds = _mesh_bounds(mesh)
    return {
        "mesh_path": str(source_path),
        "bounds": [
            bounds["min"][0],
            bounds["max"][0],
            bounds["min"][1],
            bounds["max"][1],
            bounds["min"][2],
            bounds["max"][2],
        ],
        "vertical_faces": int(samples.n_samples),
        **sample_summary(samples),
        "parameters": {
            "bin_size": float(bin_size),
            "top_k": int(top_k),
            "normal_z_max_abs": float(normal_z_max_abs),
            "z_filter": z_filter,
            "axis_dominance_ratio": float(axis_dominance_ratio),
            "axis_normal_min_abs": float(axis_normal_min_abs),
        },
        "ceiling_filter": ceiling_filter,
        "xplanes_top": _histogram_candidates(
            x_values,
            axis="x",
            bin_size=bin_size,
            top_k=top_k,
        ),
        "yplanes_top": _histogram_candidates(
            y_values,
            axis="y",
            bin_size=bin_size,
            top_k=top_k,
        ),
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


def render_wall_candidates_overlay(
    analysis: dict[str, Any],
    *,
    base_image_path: str | Path,
    output_path: str | Path,
    padding_ratio: float = DEFAULT_RENDER_PADDING_RATIO,
) -> dict[str, Any]:
    """Draw colored candidate wall lines and labels over a top-down image."""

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
    xmin, xmax, ymin, ymax, *_ = bounds

    labels: list[dict[str, Any]] = []
    line_width = max(4, int(round(min(width, height) / 128)))
    margin = max(8, int(round(min(width, height) / 64)))

    def draw_label(text: str, xy: tuple[int, int], color: str) -> tuple[int, int]:
        bbox = draw.textbbox(xy, text, font=font, stroke_width=1)
        pad_x = max(3, int(round(font_size * 0.25)))
        pad_y = max(2, int(round(font_size * 0.15)))
        label_width = bbox[2] - bbox[0] + pad_x * 2
        label_height = bbox[3] - bbox[1] + pad_y * 2
        x = min(max(xy[0], margin), max(margin, width - label_width - margin))
        y = min(max(xy[1], margin), max(margin, height - label_height - margin))
        rect = (x, y, x + label_width, y + label_height)
        draw.rounded_rectangle(rect, radius=3, fill=(255, 255, 255), outline=color, width=2)
        draw.text(
            (x + pad_x, y + pad_y),
            text,
            fill=color,
            font=font,
            stroke_width=1,
            stroke_fill=(0, 0, 0),
        )
        return x, y

    for candidate in analysis["xplanes_top"]:
        x = candidate["coordinate"]
        color = candidate["color"]
        x0, y0 = _world_to_image(
            x,
            ymin,
            bounds=bounds,
            width=width,
            height=height,
            padding_ratio=padding_ratio,
        )
        x1, y1 = _world_to_image(
            x,
            ymax,
            bounds=bounds,
            width=width,
            height=height,
            padding_ratio=padding_ratio,
        )
        draw.line([(x0, y0), (x1, y1)], fill=(0, 0, 0), width=line_width + 2)
        draw.line([(x0, y0), (x1, y1)], fill=color, width=line_width)
        label_pos = draw_label(
            candidate["id"],
            (x0 + margin, margin + (font_size + margin) * (len(labels) % 4)),
            color,
        )
        labels.append({"id": candidate["id"], "pixel": [int(label_pos[0]), int(label_pos[1])]})

    for candidate in analysis["yplanes_top"]:
        y = candidate["coordinate"]
        color = candidate["color"]
        x0, y0 = _world_to_image(
            xmin,
            y,
            bounds=bounds,
            width=width,
            height=height,
            padding_ratio=padding_ratio,
        )
        x1, y1 = _world_to_image(
            xmax,
            y,
            bounds=bounds,
            width=width,
            height=height,
            padding_ratio=padding_ratio,
        )
        draw.line([(x0, y0), (x1, y1)], fill=(0, 0, 0), width=line_width + 2)
        draw.line([(x0, y0), (x1, y1)], fill=color, width=line_width)
        label_pos = draw_label(
            candidate["id"],
            (margin + (font_size * 3) * ((len(labels) - len(analysis["xplanes_top"])) % 4), y0 + margin),
            color,
        )
        labels.append({"id": candidate["id"], "pixel": [int(label_pos[0]), int(label_pos[1])]})

    image.save(target_path)
    return {
        "path": str(target_path),
        "base_image_path": str(image_path),
        "label_positions": labels,
    }


def run_axis_aligned_wall_candidate_tool(
    mesh_path: str | Path,
    *,
    output_modality: OutputModality = "all",
    output_path: str | None = None,
    image_path: str | None = None,
    width: int = DEFAULT_RENDER_WIDTH,
    height: int = DEFAULT_RENDER_HEIGHT,
    padding_ratio: float = DEFAULT_RENDER_PADDING_RATIO,
    bin_size: float = DEFAULT_WALL_BIN_SIZE,
    top_k: int = DEFAULT_WALL_TOP_K,
    normal_z_max_abs: float = 0.28,
    z_min: float | None = None,
    z_max: float | None = None,
    z_min_quantile: float = DEFAULT_Z_MIN_QUANTILE,
    z_max_quantile: float = DEFAULT_Z_MAX_QUANTILE,
    axis_dominance_ratio: float = 1.4,
    axis_normal_min_abs: float = 0.65,
    remove_ceiling: bool = True,
    ceiling_z_quantile: float = 0.97,
    min_ceiling_xy_coverage: float = 0.2,
) -> dict[str, Any]:
    if output_modality not in {"json", "image", "all"}:
        raise ValueError("output_modality must be one of: json, image, all")

    analysis = find_axis_aligned_wall_candidates(
        mesh_path,
        bin_size=bin_size,
        top_k=top_k,
        normal_z_max_abs=normal_z_max_abs,
        z_min=z_min,
        z_max=z_max,
        z_min_quantile=z_min_quantile,
        z_max_quantile=z_max_quantile,
        axis_dominance_ratio=axis_dominance_ratio,
        axis_normal_min_abs=axis_normal_min_abs,
        remove_ceiling=remove_ceiling,
        ceiling_z_quantile=ceiling_z_quantile,
        min_ceiling_xy_coverage=min_ceiling_xy_coverage,
    )

    result: dict[str, Any] = {}
    if output_modality in {"json", "all"}:
        result["analysis"] = analysis

    if output_modality in {"image", "all"}:
        overlay_path = image_path or _default_image_path(str(mesh_path))
        base_path = Path(overlay_path).expanduser().resolve().with_name(
            f"{Path(overlay_path).stem}_base.png"
        )
        render_topdown_mesh_view(
            mesh_path,
            base_path,
            image_size=(width, height),
            padding_ratio=padding_ratio,
            remove_ceiling=remove_ceiling,
            ceiling_z_quantile=ceiling_z_quantile,
            min_ceiling_xy_coverage=min_ceiling_xy_coverage,
        )
        overlay = render_wall_candidates_overlay(
            analysis,
            base_image_path=base_path,
            output_path=overlay_path,
            padding_ratio=padding_ratio,
        )
        result["image"] = overlay
        if output_modality == "image":
            result["summary"] = {
                "mesh_path": analysis["mesh_path"],
                "bounds": analysis["bounds"],
                "vertical_faces": analysis["vertical_faces"],
                "x_candidate_count": len(analysis["xplanes_top"]),
                "y_candidate_count": len(analysis["yplanes_top"]),
                "ceiling_filter": analysis["ceiling_filter"],
            }

    if output_path and output_modality in {"json", "all"}:
        json_path = Path(output_path).expanduser().resolve()
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
        result["json_path"] = str(json_path)

    return result


class AxisAlignedWallCandidateInvocation(
    BaseToolInvocation[AxisAlignedWallCandidateParams, dict[str, Any]]
):
    """Invocation for finding axis-aligned wall candidates."""

    def get_description(self) -> str:
        return f"Find axis-aligned wall candidates in {self.params.mesh_path!r}"

    async def execute(self) -> ToolResult:
        try:
            output_path = self.params.output_path
            if output_path is None and self.params.output_modality == "all":
                output_path = _default_json_path(self.params.mesh_path)
            result = await asyncio.to_thread(
                run_axis_aligned_wall_candidate_tool,
                self.params.mesh_path,
                output_modality=self.params.output_modality,
                output_path=output_path,
                image_path=self.params.image_path,
                width=self.params.width,
                height=self.params.height,
                padding_ratio=self.params.padding_ratio,
                bin_size=self.params.bin_size,
                top_k=self.params.top_k,
                normal_z_max_abs=self.params.normal_z_max_abs,
                z_min=self.params.z_min,
                z_max=self.params.z_max,
                z_min_quantile=self.params.z_min_quantile,
                z_max_quantile=self.params.z_max_quantile,
                axis_dominance_ratio=self.params.axis_dominance_ratio,
                axis_normal_min_abs=self.params.axis_normal_min_abs,
                remove_ceiling=self.params.remove_ceiling,
                ceiling_z_quantile=self.params.ceiling_z_quantile,
                min_ceiling_xy_coverage=self.params.min_ceiling_xy_coverage,
            )
            return ToolResult(output=result)
        except (FileNotFoundError, ValueError) as exc:
            return ToolResult(error=str(exc))
        except Exception as exc:
            return ToolResult(error=f"Error finding wall candidates: {exc}")


class AxisAlignedWallCandidateTool(BaseDeclarativeTool):
    """Declarative tool for axis-aligned wall candidate extraction."""

    def __init__(self) -> None:
        schema = make_tool_schema(
            name="find_axis_aligned_wall_candidates",
            description=(
                "Find candidate wall planes parallel to the X and Y axes by selecting vertical "
                "mesh faces and building weighted histograms over face centroids. Optionally "
                "return an annotated top-down image with candidate IDs matching the JSON."
            ),
            parameters={
                "mesh_path": {"type": "string", "description": "Path to an aligned .ply mesh."},
                "output_modality": {
                    "type": "string",
                    "enum": ["json", "image", "all"],
                    "description": "Return JSON, annotated image, or both. Defaults to json.",
                },
                "output_path": {
                    "type": "string",
                    "description": "Optional path for persisted JSON output.",
                },
                "image_path": {
                    "type": "string",
                    "description": "Optional path for annotated image output.",
                },
                "width": {
                    "type": "integer",
                    "description": "Annotated image width. Defaults to 2048.",
                },
                "height": {
                    "type": "integer",
                    "description": "Annotated image height. Defaults to 2048.",
                },
                "padding_ratio": {
                    "type": "number",
                    "description": "Extra XY framing around the scene. Defaults to 0.06.",
                },
                "bin_size": {"type": "number", "description": "Histogram bin size in meters."},
                "top_k": {
                    "type": "integer",
                    "description": "Max candidates per axis. Defaults to 4.",
                },
                "normal_z_max_abs": {
                    "type": "number",
                    "description": "Max abs normal Z for vertical faces.",
                },
                "z_min": {
                    "type": "number",
                    "description": "Optional absolute minimum face centroid Z override.",
                },
                "z_max": {
                    "type": "number",
                    "description": "Optional absolute maximum face centroid Z override.",
                },
                "z_min_quantile": {
                    "type": "number",
                    "description": "Minimum Z quantile used when z_min is omitted. Defaults to 0.15.",
                },
                "z_max_quantile": {
                    "type": "number",
                    "description": "Maximum Z quantile used when z_max is omitted. Defaults to 0.99.",
                },
                "axis_dominance_ratio": {
                    "type": "number",
                    "description": "Required dominant normal component ratio.",
                },
                "axis_normal_min_abs": {
                    "type": "number",
                    "description": "Minimum abs dominant normal component.",
                },
                "remove_ceiling": {
                    "type": "boolean",
                    "description": "Remove detected ceiling before analysis/rendering.",
                },
                "ceiling_z_quantile": {
                    "type": "number",
                    "description": "Upper z quantile used as ceiling cut threshold.",
                },
                "min_ceiling_xy_coverage": {
                    "type": "number",
                    "description": "Minimum upper-band XY coverage required to remove ceiling.",
                },
            },
            required=["mesh_path"],
        )
        super().__init__("find_axis_aligned_wall_candidates", schema)

    async def build(self, params: dict[str, Any]) -> AxisAlignedWallCandidateInvocation:
        validated = validate_tool_params(AxisAlignedWallCandidateParams, params)
        return AxisAlignedWallCandidateInvocation(validated)


async def _run_cli(args: argparse.Namespace) -> int:
    invocation = await AxisAlignedWallCandidateTool().build(
        {
            "mesh_path": args.mesh_path,
            "output_modality": args.output_modality,
            "output_path": args.output_path,
            "image_path": args.image_path,
            "width": args.width,
            "height": args.height,
            "padding_ratio": args.padding_ratio,
            "bin_size": args.bin_size,
            "top_k": args.top_k,
            "normal_z_max_abs": args.normal_z_max_abs,
            "z_min": args.z_min,
            "z_max": args.z_max,
            "z_min_quantile": args.z_min_quantile,
            "z_max_quantile": args.z_max_quantile,
            "axis_dominance_ratio": args.axis_dominance_ratio,
            "axis_normal_min_abs": args.axis_normal_min_abs,
            "remove_ceiling": not args.keep_ceiling,
            "ceiling_z_quantile": args.ceiling_z_quantile,
            "min_ceiling_xy_coverage": args.min_ceiling_xy_coverage,
        }
    )
    result = await invocation.execute()
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    return 0 if result.is_success() else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Find axis-aligned wall candidates.")
    parser.add_argument("mesh_path", help="Path to an aligned .ply mesh")
    parser.add_argument(
        "--output-modality",
        choices=["json", "image", "all"],
        default="all",
        help="Return JSON, annotated image, or both",
    )
    parser.add_argument("--output-path", help="Optional JSON output path")
    parser.add_argument("--image-path", help="Optional annotated image output path")
    parser.add_argument(
        "--width",
        type=int,
        default=DEFAULT_RENDER_WIDTH,
        help="Annotated image width",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=DEFAULT_RENDER_HEIGHT,
        help="Annotated image height",
    )
    parser.add_argument(
        "--padding-ratio",
        type=float,
        default=DEFAULT_RENDER_PADDING_RATIO,
        help="Extra XY framing around the scene",
    )
    parser.add_argument(
        "--bin-size",
        type=float,
        default=DEFAULT_WALL_BIN_SIZE,
        help="Histogram bin size in meters; candidate coordinate is the bin center",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_WALL_TOP_K,
        help="Max candidates per axis",
    )
    parser.add_argument("--normal-z-max-abs", type=float, default=0.28)
    parser.add_argument("--z-min", type=float, default=None)
    parser.add_argument("--z-max", type=float, default=None)
    parser.add_argument("--z-min-quantile", type=float, default=DEFAULT_Z_MIN_QUANTILE)
    parser.add_argument("--z-max-quantile", type=float, default=DEFAULT_Z_MAX_QUANTILE)
    parser.add_argument("--axis-dominance-ratio", type=float, default=1.4)
    parser.add_argument("--axis-normal-min-abs", type=float, default=0.65)
    parser.add_argument("--keep-ceiling", action="store_true")
    parser.add_argument("--ceiling-z-quantile", type=float, default=0.97)
    parser.add_argument("--min-ceiling-xy-coverage", type=float, default=0.2)
    args = parser.parse_args()
    return asyncio.run(_run_cli(args))


if __name__ == "__main__":
    raise SystemExit(main())
