"""Render a 2D density map of vertical wall-like mesh surfaces."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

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
    _mesh_bounds,
    _read_mesh,
    remove_ceiling_if_present,
)
from tools.wall_candidates import (
    DEFAULT_WALL_BIN_SIZE,
    DEFAULT_Z_MAX_QUANTILE,
    DEFAULT_Z_MIN_QUANTILE,
    resolve_z_filter_bounds,
)
from tools.wall_samples import collect_wall_like_samples, sample_summary

DEFAULT_RENDER_WIDTH, DEFAULT_RENDER_HEIGHT = DEFAULT_RENDER_IMAGE_SIZE


class WallDensityMapParams(ToolParamsModel):
    """Parameters for render_wall_density_map."""

    mesh_path: str
    output_path: str | None = None
    width: int = DEFAULT_RENDER_WIDTH
    height: int = DEFAULT_RENDER_HEIGHT
    padding_ratio: float = DEFAULT_RENDER_PADDING_RATIO
    bin_size: float = DEFAULT_WALL_BIN_SIZE
    normal_z_max_abs: float = 0.28
    z_min: float | None = None
    z_max: float | None = None
    z_min_quantile: float = DEFAULT_Z_MIN_QUANTILE
    z_max_quantile: float = DEFAULT_Z_MAX_QUANTILE
    remove_ceiling: bool = True
    ceiling_z_quantile: float = 0.97
    min_ceiling_xy_coverage: float = 0.2
    log_scale: bool = True
    grid: bool = False


def _default_output_path(mesh_path: str) -> str:
    source = Path(mesh_path).expanduser().resolve()
    return str(source.with_name(f"{source.stem}_wall_density_map.png"))


def build_wall_density_map(
    mesh_path: str | Path,
    *,
    bin_size: float = DEFAULT_WALL_BIN_SIZE,
    normal_z_max_abs: float = 0.28,
    z_min: float | None = None,
    z_max: float | None = None,
    z_min_quantile: float = DEFAULT_Z_MIN_QUANTILE,
    z_max_quantile: float = DEFAULT_Z_MAX_QUANTILE,
    remove_ceiling: bool = True,
    ceiling_z_quantile: float = 0.97,
    min_ceiling_xy_coverage: float = 0.2,
) -> dict[str, Any]:
    """Aggregate vertical wall-like sample votes into a 2D XY grid."""

    if bin_size <= 0:
        raise ValueError("bin_size must be positive")

    source_path, mesh = _read_mesh(mesh_path)
    ceiling_filter = None
    if remove_ceiling:
        mesh, ceiling_filter = remove_ceiling_if_present(
            mesh,
            z_quantile=ceiling_z_quantile,
            min_xy_coverage=min_ceiling_xy_coverage,
        )

    bounds = _mesh_bounds(mesh)
    xmin, ymin = bounds["min"][0], bounds["min"][1]
    xmax, ymax = bounds["max"][0], bounds["max"][1]
    x_bins = int(np.ceil((xmax - xmin) / bin_size))
    y_bins = int(np.ceil((ymax - ymin) / bin_size))
    if x_bins <= 0 or y_bins <= 0:
        raise ValueError("mesh XY bounds are too small for density grid")

    density = np.zeros((y_bins, x_bins), dtype=float)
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
    for xyz, normal, weight in zip(samples.xyz, samples.normals, samples.weights):
        ix = int(np.floor((float(xyz[0]) - xmin) / bin_size))
        iy = int(np.floor((float(xyz[1]) - ymin) / bin_size))
        if 0 <= ix < x_bins and 0 <= iy < y_bins:
            density[iy, ix] += float(weight) * float(np.linalg.norm(normal[:2]))

    return {
        "mesh_path": str(source_path),
        "bounds": [xmin, xmax, ymin, ymax, bounds["min"][2], bounds["max"][2]],
        "bin_size": float(bin_size),
        "grid_shape": [int(y_bins), int(x_bins)],
        "vertical_faces": int(samples.n_samples),
        **sample_summary(samples),
        "max_score": float(density.max()) if density.size else 0.0,
        "total_score": float(density.sum()),
        "nonzero_cells": int(np.count_nonzero(density)),
        "z_filter": z_filter,
        "ceiling_filter": ceiling_filter,
        "density": density,
    }


def _colormap_turbo(value: np.ndarray) -> np.ndarray:
    """Approximate matplotlib turbo colormap without adding a matplotlib dependency."""

    value = np.clip(value, 0.0, 1.0)
    stops = np.array(
        [
            [48, 18, 59],
            [50, 97, 214],
            [59, 177, 255],
            [85, 220, 150],
            [222, 226, 49],
            [242, 145, 31],
            [180, 34, 38],
        ],
        dtype=float,
    )
    scaled = value * (len(stops) - 1)
    lo = np.floor(scaled).astype(int)
    hi = np.clip(lo + 1, 0, len(stops) - 1)
    frac = (scaled - lo)[..., None]
    rgb = stops[lo] * (1.0 - frac) + stops[hi] * frac
    return rgb.astype(np.uint8)


def render_wall_density_map_image(
    density_result: dict[str, Any],
    output_path: str | Path,
    *,
    width: int = DEFAULT_RENDER_WIDTH,
    height: int = DEFAULT_RENDER_HEIGHT,
    padding_ratio: float = DEFAULT_RENDER_PADDING_RATIO,
    log_scale: bool = True,
    grid: bool = False,
) -> dict[str, Any]:
    """Render the 2D density grid as an image."""

    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")

    density = np.asarray(density_result["density"], dtype=float)
    if log_scale:
        values = np.log1p(density)
    else:
        values = density
    max_value = float(values.max()) if values.size else 0.0
    normalized = values / max_value if max_value > 0 else values
    if padding_ratio < 0:
        raise ValueError("padding_ratio must be non-negative")
    pad_x = int(np.ceil(density.shape[1] * padding_ratio / 2.0))
    pad_y = int(np.ceil(density.shape[0] * padding_ratio / 2.0))
    padded = np.pad(normalized, ((pad_y, pad_y), (pad_x, pad_x)), mode="constant", constant_values=0)
    # Flip Y so image coordinates match top-down convention: +Y is up.
    heatmap = _colormap_turbo(np.flipud(padded))
    image = Image.fromarray(heatmap, mode="RGB").resize((width, height), Image.Resampling.NEAREST)

    target_path = Path(output_path).expanduser().resolve()
    target_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(target_path)

    return {
        "path": str(target_path),
        "image_size": [int(width), int(height)],
        "padded_grid": {
            "shape": [int(padded.shape[0]), int(padded.shape[1])],
            "pad_y_cells": int(pad_y),
            "pad_x_cells": int(pad_x),
            "padding_ratio": float(padding_ratio),
        },
        "log_scale": bool(log_scale),
    }


def run_wall_density_map_tool(
    mesh_path: str | Path,
    *,
    output_path: str | None = None,
    width: int = DEFAULT_RENDER_WIDTH,
    height: int = DEFAULT_RENDER_HEIGHT,
    padding_ratio: float = DEFAULT_RENDER_PADDING_RATIO,
    bin_size: float = DEFAULT_WALL_BIN_SIZE,
    normal_z_max_abs: float = 0.28,
    z_min: float | None = None,
    z_max: float | None = None,
    z_min_quantile: float = DEFAULT_Z_MIN_QUANTILE,
    z_max_quantile: float = DEFAULT_Z_MAX_QUANTILE,
    remove_ceiling: bool = True,
    ceiling_z_quantile: float = 0.97,
    min_ceiling_xy_coverage: float = 0.2,
    log_scale: bool = True,
    grid: bool = False,
) -> dict[str, Any]:
    density = build_wall_density_map(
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
    image_path = output_path or _default_output_path(str(mesh_path))
    image = render_wall_density_map_image(
        density,
        image_path,
        width=width,
        height=height,
        padding_ratio=padding_ratio,
        log_scale=log_scale,
    )

    metadata = {key: value for key, value in density.items() if key != "density"}
    metadata["image"] = image
    if grid:
        xmin, xmax, ymin, ymax, *_ = metadata["bounds"]
        x_pad = (xmax - xmin) * padding_ratio / 2.0
        y_pad = (ymax - ymin) * padding_ratio / 2.0
        metadata["grid"] = draw_coordinate_grid(
            image["path"],
            x_min=xmin - x_pad,
            x_max=xmax + x_pad,
            y_min=ymin - y_pad,
            y_max=ymax + y_pad,
            style="light",
        )
    else:
        metadata["grid"] = {"enabled": False}
    return metadata


class WallDensityMapInvocation(BaseToolInvocation[WallDensityMapParams, dict[str, Any]]):
    """Invocation for rendering a 2D wall density map."""

    def get_description(self) -> str:
        output_path = self.params.output_path or _default_output_path(self.params.mesh_path)
        return f"Render 2D wall density map for {self.params.mesh_path!r} to {output_path!r}"

    async def execute(self) -> ToolResult:
        try:
            result = await asyncio.to_thread(
                run_wall_density_map_tool,
                self.params.mesh_path,
                output_path=self.params.output_path,
                width=self.params.width,
                height=self.params.height,
                padding_ratio=self.params.padding_ratio,
                bin_size=self.params.bin_size,
                normal_z_max_abs=self.params.normal_z_max_abs,
                z_min=self.params.z_min,
                z_max=self.params.z_max,
                z_min_quantile=self.params.z_min_quantile,
                z_max_quantile=self.params.z_max_quantile,
                remove_ceiling=self.params.remove_ceiling,
                ceiling_z_quantile=self.params.ceiling_z_quantile,
                min_ceiling_xy_coverage=self.params.min_ceiling_xy_coverage,
                log_scale=self.params.log_scale,
                grid=self.params.grid,
            )
            return ToolResult(output=result)
        except (FileNotFoundError, ValueError) as exc:
            return ToolResult(error=str(exc))
        except Exception as exc:
            return ToolResult(error=f"Error rendering wall density map: {exc}")


class WallDensityMapTool(BaseDeclarativeTool):
    """Declarative tool for 2D wall density maps."""

    def __init__(self) -> None:
        schema = make_tool_schema(
            name="render_wall_density_map",
            description=(
                "Aggregate vertical wall-like mesh faces into a 2D XY density grid and render "
                "the grid as a heatmap image. This is similar to wall candidate extraction, "
                "but votes into 2D bins instead of separate X/Y histograms."
            ),
            parameters={
                "mesh_path": {"type": "string", "description": "Path to an aligned .ply mesh."},
                "output_path": {
                    "type": "string",
                    "description": "Optional output heatmap image path.",
                },
                "width": {"type": "integer", "description": "Image width. Defaults to 2048."},
                "height": {"type": "integer", "description": "Image height. Defaults to 2048."},
                "padding_ratio": {
                    "type": "number",
                    "description": "Extra XY framing added to the density grid. Defaults to 0.06.",
                },
                "bin_size": {"type": "number", "description": "2D grid bin size in meters."},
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
                "remove_ceiling": {
                    "type": "boolean",
                    "description": "Remove detected ceiling before aggregation.",
                },
                "ceiling_z_quantile": {
                    "type": "number",
                    "description": "Upper z quantile used as ceiling cut threshold.",
                },
                "min_ceiling_xy_coverage": {
                    "type": "number",
                    "description": "Minimum upper-band XY coverage required to remove ceiling.",
                },
                "log_scale": {
                    "type": "boolean",
                    "description": "Use log scaling for heatmap contrast. Defaults to true.",
                },
                "grid": {
                    "type": "boolean",
                    "description": "Overlay a 10x10 coordinate grid and report cell size in meters.",
                },
            },
            required=["mesh_path"],
        )
        super().__init__("render_wall_density_map", schema)

    async def build(self, params: dict[str, Any]) -> WallDensityMapInvocation:
        validated = validate_tool_params(WallDensityMapParams, params)
        return WallDensityMapInvocation(validated)


async def _run_cli(args: argparse.Namespace) -> int:
    invocation = await WallDensityMapTool().build(
        {
            "mesh_path": args.mesh_path,
            "output_path": args.output_path,
            "width": args.width,
            "height": args.height,
            "padding_ratio": args.padding_ratio,
            "bin_size": args.bin_size,
            "normal_z_max_abs": args.normal_z_max_abs,
            "z_min": args.z_min,
            "z_max": args.z_max,
            "z_min_quantile": args.z_min_quantile,
            "z_max_quantile": args.z_max_quantile,
            "remove_ceiling": not args.keep_ceiling,
            "ceiling_z_quantile": args.ceiling_z_quantile,
            "min_ceiling_xy_coverage": args.min_ceiling_xy_coverage,
            "log_scale": not args.linear_scale,
            "grid": args.grid,
        }
    )
    result = await invocation.execute()
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    return 0 if result.is_success() else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Render a 2D wall density map.")
    parser.add_argument("mesh_path", help="Path to an aligned .ply mesh")
    parser.add_argument("--output-path", help="Output heatmap image path")
    parser.add_argument("--width", type=int, default=DEFAULT_RENDER_WIDTH, help="Image width")
    parser.add_argument("--height", type=int, default=DEFAULT_RENDER_HEIGHT, help="Image height")
    parser.add_argument(
        "--padding-ratio",
        type=float,
        default=DEFAULT_RENDER_PADDING_RATIO,
        help="Extra XY framing added to the density grid",
    )
    parser.add_argument("--bin-size", type=float, default=DEFAULT_WALL_BIN_SIZE)
    parser.add_argument("--normal-z-max-abs", type=float, default=0.28)
    parser.add_argument("--z-min", type=float, default=None)
    parser.add_argument("--z-max", type=float, default=None)
    parser.add_argument("--z-min-quantile", type=float, default=DEFAULT_Z_MIN_QUANTILE)
    parser.add_argument("--z-max-quantile", type=float, default=DEFAULT_Z_MAX_QUANTILE)
    parser.add_argument("--keep-ceiling", action="store_true")
    parser.add_argument("--ceiling-z-quantile", type=float, default=0.97)
    parser.add_argument("--min-ceiling-xy-coverage", type=float, default=0.2)
    parser.add_argument("--linear-scale", action="store_true", help="Disable log heatmap scaling")
    parser.add_argument("--grid", action="store_true", help="Overlay a 10x10 coordinate grid")
    args = parser.parse_args()
    return asyncio.run(_run_cli(args))


if __name__ == "__main__":
    raise SystemExit(main())
