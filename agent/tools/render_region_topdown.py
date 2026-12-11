"""Render a high-resolution top-down crop of a local room region."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from pydantic import field_validator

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
    _read_mesh,
    build_topdown_camera_for_region,
    remove_ceiling_if_present,
    _render_mesh_dataset_view,
)
from tools.wall_overlays import validate_wall_overlays

DEFAULT_RENDER_WIDTH, DEFAULT_RENDER_HEIGHT = DEFAULT_RENDER_IMAGE_SIZE
DEFAULT_REGION_PADDING_RATIO = 0.15
DEFAULT_MIN_REGION_EXTENT = 1.0


def parse_region_bbox_xy(value: Any) -> tuple[float, float, float, float]:
    """Parse bbox_xy as a dict, [x_min, y_min, x_max, y_max], or two corners."""

    if isinstance(value, dict):
        try:
            x_min = float(value["x_min"])
            y_min = float(value["y_min"])
            x_max = float(value["x_max"])
            y_max = float(value["y_max"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "bbox_xy object must include numeric x_min, y_min, x_max, y_max"
            ) from exc
    elif isinstance(value, list | tuple) and len(value) == 4:
        try:
            x_min, y_min, x_max, y_max = (float(item) for item in value)
        except (TypeError, ValueError) as exc:
            raise ValueError("bbox_xy list must contain four numbers") from exc
    elif (
        isinstance(value, list | tuple)
        and len(value) == 2
        and all(isinstance(point, list | tuple) and len(point) == 2 for point in value)
    ):
        try:
            xs = [float(value[0][0]), float(value[1][0])]
            ys = [float(value[0][1]), float(value[1][1])]
        except (TypeError, ValueError) as exc:
            raise ValueError("bbox_xy corners must be numeric [x, y] points") from exc
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
    else:
        raise ValueError(
            "bbox_xy must be {x_min, y_min, x_max, y_max}, [x_min, y_min, x_max, y_max], "
            "or [[x0, y0], [x1, y1]]"
        )
    if x_max <= x_min or y_max <= y_min:
        raise ValueError("bbox_xy must have x_max > x_min and y_max > y_min")
    return x_min, y_min, x_max, y_max


class RenderRegionTopdownParams(ToolParamsModel):
    """Parameters for render_region_topdown."""

    mesh_path: str
    bbox_xy: Any
    output_path: str | None = None
    width: int = DEFAULT_RENDER_WIDTH
    height: int = DEFAULT_RENDER_HEIGHT
    padding_ratio: float = DEFAULT_REGION_PADDING_RATIO
    min_extent: float = DEFAULT_MIN_REGION_EXTENT
    background: list[float] = [1.0, 1.0, 1.0]
    mesh_color: list[float] | None = None
    show_edges: bool = False
    remove_ceiling: bool = True
    ceiling_z_quantile: float = 0.97
    min_ceiling_xy_coverage: float = 0.2
    wall_overlays: list[dict[str, Any]] | None = None
    grid: bool = True

    @field_validator("bbox_xy")
    @classmethod
    def validate_bbox(cls, value: Any) -> dict[str, float]:
        x_min, y_min, x_max, y_max = parse_region_bbox_xy(value)
        return {
            "x_min": x_min,
            "y_min": y_min,
            "x_max": x_max,
            "y_max": y_max,
        }


def _default_output_path(mesh_path: str) -> str:
    source = Path(mesh_path).expanduser().resolve()
    return str(source.with_name(f"{source.stem}_region_topdown.png"))


def render_region_topdown_mesh_view(
    mesh_path: str | Path,
    output_path: str | Path,
    bbox_xy: tuple[float, float, float, float],
    *,
    image_size: tuple[int, int] = DEFAULT_RENDER_IMAGE_SIZE,
    padding_ratio: float = DEFAULT_REGION_PADDING_RATIO,
    min_extent: float = DEFAULT_MIN_REGION_EXTENT,
    background: tuple[float, float, float] = (1.0, 1.0, 1.0),
    mesh_color: tuple[float, float, float] | None = None,
    show_edges: bool = False,
    wall_overlays: list[Any] | None = None,
    remove_ceiling: bool = True,
    ceiling_z_quantile: float = 0.97,
    min_ceiling_xy_coverage: float = 0.2,
) -> dict[str, Any]:
    """Render a top-down orthographic crop of an XY region."""

    source_path, mesh = _read_mesh(mesh_path)
    ceiling_filter = None
    if remove_ceiling:
        mesh, ceiling_filter = remove_ceiling_if_present(
            mesh,
            z_quantile=ceiling_z_quantile,
            min_xy_coverage=min_ceiling_xy_coverage,
        )
    camera = build_topdown_camera_for_region(
        mesh,
        bbox_xy,
        padding_ratio=padding_ratio,
        min_extent=min_extent,
    )
    result = _render_mesh_dataset_view(
        mesh,
        source_path,
        output_path,
        camera_position=camera["position"],
        camera_target=camera["target"],
        camera_up=camera["up"],
        image_size=image_size,
        parallel_projection=True,
        parallel_scale=camera["parallel_scale"],
        background=background,
        mesh_color=mesh_color,
        show_edges=show_edges,
        wall_overlays=wall_overlays,
        ceiling_filter=ceiling_filter,
    )
    result["region"] = {
        "requested_bbox_xy": {
            "x_min": float(bbox_xy[0]),
            "y_min": float(bbox_xy[1]),
            "x_max": float(bbox_xy[2]),
            "y_max": float(bbox_xy[3]),
        },
        "framed_bbox_xy": {
            "x_min": camera["target"][0] - camera["parallel_scale"],
            "y_min": camera["target"][1] - camera["parallel_scale"],
            "x_max": camera["target"][0] + camera["parallel_scale"],
            "y_max": camera["target"][1] + camera["parallel_scale"],
        },
        "padding_ratio": float(padding_ratio),
        "min_extent": float(min_extent),
    }
    return result


class RenderRegionTopdownInvocation(
    BaseToolInvocation[RenderRegionTopdownParams, dict[str, Any]]
):
    """Invocation for rendering a local top-down crop."""

    def get_description(self) -> str:
        output_path = self.params.output_path or _default_output_path(self.params.mesh_path)
        return f"Render region top-down of {self.params.mesh_path!r} to {output_path!r}"

    async def execute(self) -> ToolResult:
        try:
            output_path = self.params.output_path or _default_output_path(self.params.mesh_path)
            bbox = self.params.bbox_xy
            bbox_xy = (bbox["x_min"], bbox["y_min"], bbox["x_max"], bbox["y_max"])
            result = await asyncio.to_thread(
                render_region_topdown_mesh_view,
                self.params.mesh_path,
                output_path,
                bbox_xy,
                image_size=(self.params.width, self.params.height),
                padding_ratio=self.params.padding_ratio,
                min_extent=self.params.min_extent,
                background=tuple(self.params.background),
                mesh_color=tuple(self.params.mesh_color) if self.params.mesh_color else None,
                show_edges=self.params.show_edges,
                wall_overlays=validate_wall_overlays(self.params.wall_overlays),
                remove_ceiling=self.params.remove_ceiling,
                ceiling_z_quantile=self.params.ceiling_z_quantile,
                min_ceiling_xy_coverage=self.params.min_ceiling_xy_coverage,
            )
            if self.params.grid:
                framed = result["region"]["framed_bbox_xy"]
                result["grid"] = draw_coordinate_grid(
                    result["output_path"],
                    x_min=framed["x_min"],
                    x_max=framed["x_max"],
                    y_min=framed["y_min"],
                    y_max=framed["y_max"],
                    style="dark",
                )
            else:
                result["grid"] = {"enabled": False}
            return ToolResult(output=result)
        except (FileNotFoundError, ValueError) as exc:
            return ToolResult(error=str(exc))
        except Exception as exc:
            return ToolResult(error=f"Error rendering region top-down view: {exc}")


class RenderRegionTopdownTool(BaseDeclarativeTool):
    """Declarative tool for local high-resolution top-down crops."""

    def __init__(self) -> None:
        schema = make_tool_schema(
            name="render_region_topdown",
            description=(
                "Render a high-resolution top-down crop of a local XY region. Use this to "
                "inspect plan topology, corners, protrusions, and object-layout conflicts "
                "when a global top-down is too coarse or a room view is occluded."
            ),
            parameters={
                "mesh_path": {
                    "type": "string",
                    "description": "Path to an aligned room scan mesh, usually a .ply file.",
                },
                "bbox_xy": {
                    "description": (
                        "XY crop to frame. Accepts {x_min, y_min, x_max, y_max}, "
                        "[x_min, y_min, x_max, y_max], or [[x0, y0], [x1, y1]]."
                    ),
                },
                "output_path": {
                    "type": "string",
                    "description": (
                        "Optional output image path. Defaults to "
                        "'<mesh_stem>_region_topdown.png' next to the input mesh."
                    ),
                },
                "width": {
                    "type": "integer",
                    "description": "Output image width in pixels. Defaults to 2048.",
                },
                "height": {
                    "type": "integer",
                    "description": "Output image height in pixels. Defaults to 2048.",
                },
                "padding_ratio": {
                    "type": "number",
                    "description": (
                        "Extra framing around the requested bbox as a fraction of the "
                        "region extent. Defaults to 0.15."
                    ),
                },
                "min_extent": {
                    "type": "number",
                    "description": (
                        "Minimum framed XY extent in meters so tiny crops stay readable. "
                        "Defaults to 1.0."
                    ),
                },
                "background": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "RGB background color with values in [0, 1].",
                },
                "mesh_color": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": (
                        "Optional RGB override with values in [0, 1]. Omit this to render "
                        "the scan's vertex colors when available."
                    ),
                },
                "show_edges": {
                    "type": "boolean",
                    "description": "Whether to draw mesh cell edges. Defaults to false.",
                },
                "remove_ceiling": {
                    "type": "boolean",
                    "description": (
                        "Whether to detect and remove a top occluding ceiling before rendering. "
                        "Defaults to true."
                    ),
                },
                "wall_overlays": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": (
                        "Optional wall segment boxes to render as wireframe 3D overlays "
                        "with visible tube edges and labels."
                    ),
                },
                "grid": {
                    "type": "boolean",
                    "description": (
                        "Overlay a coordinate grid for the cropped frame. Defaults to true."
                    ),
                },
                "ceiling_z_quantile": {
                    "type": "number",
                    "description": (
                        "Upper z quantile used as the ceiling cut threshold. Defaults to 0.97."
                    ),
                },
                "min_ceiling_xy_coverage": {
                    "type": "number",
                    "description": (
                        "Minimum XY bounding-box coverage of the upper z band required to treat it "
                        "as a ceiling. Defaults to 0.2."
                    ),
                },
            },
            required=["mesh_path", "bbox_xy"],
        )
        super().__init__("render_region_topdown", schema)

    async def build(self, params: dict[str, Any]) -> RenderRegionTopdownInvocation:
        validated = validate_tool_params(RenderRegionTopdownParams, params)
        return RenderRegionTopdownInvocation(validated)


async def _run_cli(args: argparse.Namespace) -> int:
    params = {
        "mesh_path": args.mesh_path,
        "bbox_xy": json.loads(args.bbox_xy),
        "output_path": args.output_path,
        "width": args.width,
        "height": args.height,
        "padding_ratio": args.padding_ratio,
        "min_extent": args.min_extent,
        "background": args.background,
        "mesh_color": args.mesh_color,
        "show_edges": args.show_edges,
        "remove_ceiling": not args.keep_ceiling,
        "wall_overlays": json.loads(args.wall_overlays) if args.wall_overlays else None,
        "grid": not args.no_grid,
        "ceiling_z_quantile": args.ceiling_z_quantile,
        "min_ceiling_xy_coverage": args.min_ceiling_xy_coverage,
    }
    invocation = await RenderRegionTopdownTool().build(params)
    result = await invocation.execute()
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    return 0 if result.is_success() else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Render a local high-resolution top-down crop.")
    parser.add_argument("mesh_path", help="Path to a mesh file, e.g. .ply")
    parser.add_argument(
        "--bbox-xy",
        required=True,
        help='JSON bbox: {"x_min":0,"y_min":0,"x_max":1,"y_max":1} or [x_min,y_min,x_max,y_max]',
    )
    parser.add_argument("--output-path", help="Output image path")
    parser.add_argument("--width", type=int, default=DEFAULT_RENDER_WIDTH, help="Output image width")
    parser.add_argument(
        "--height",
        type=int,
        default=DEFAULT_RENDER_HEIGHT,
        help="Output image height",
    )
    parser.add_argument(
        "--padding-ratio",
        type=float,
        default=DEFAULT_REGION_PADDING_RATIO,
        help="Extra framing around the requested bbox",
    )
    parser.add_argument(
        "--min-extent",
        type=float,
        default=DEFAULT_MIN_REGION_EXTENT,
        help="Minimum framed XY extent in meters",
    )
    parser.add_argument(
        "--background",
        type=float,
        nargs=3,
        default=[1.0, 1.0, 1.0],
        metavar=("R", "G", "B"),
        help="RGB background color in [0, 1]",
    )
    parser.add_argument(
        "--mesh-color",
        type=float,
        nargs=3,
        default=None,
        metavar=("R", "G", "B"),
        help="Optional RGB color override in [0, 1]; omit to use vertex colors",
    )
    parser.add_argument("--show-edges", action="store_true", help="Draw mesh cell edges")
    parser.add_argument("--wall-overlays", help="JSON array of wall overlay specs")
    parser.add_argument("--no-grid", action="store_true", help="Disable the coordinate grid")
    parser.add_argument(
        "--keep-ceiling",
        action="store_true",
        help="Disable automatic top-band ceiling removal",
    )
    parser.add_argument(
        "--ceiling-z-quantile",
        type=float,
        default=0.97,
        help="Upper z quantile used as the ceiling cut threshold",
    )
    parser.add_argument(
        "--min-ceiling-xy-coverage",
        type=float,
        default=0.2,
        help="Minimum upper-band XY coverage required to remove ceiling",
    )
    args = parser.parse_args()
    return asyncio.run(_run_cli(args))


if __name__ == "__main__":
    raise SystemExit(main())
