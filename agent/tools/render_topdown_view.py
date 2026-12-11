"""Render a top-down view of an aligned room mesh."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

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
    render_topdown_mesh_view,
)
from tools.wall_overlays import validate_wall_overlays

DEFAULT_RENDER_WIDTH, DEFAULT_RENDER_HEIGHT = DEFAULT_RENDER_IMAGE_SIZE


class RenderTopdownViewParams(ToolParamsModel):
    """Parameters for render_topdown_view."""

    mesh_path: str
    output_path: str | None = None
    width: int = DEFAULT_RENDER_WIDTH
    height: int = DEFAULT_RENDER_HEIGHT
    padding_ratio: float = DEFAULT_RENDER_PADDING_RATIO
    background: list[float] = [1.0, 1.0, 1.0]
    mesh_color: list[float] | None = None
    show_edges: bool = False
    remove_ceiling: bool = True
    ceiling_z_quantile: float = 0.97
    min_ceiling_xy_coverage: float = 0.2
    wall_overlays: list[dict[str, Any]] | None = None
    grid: bool = False


def _default_output_path(mesh_path: str) -> str:
    source = Path(mesh_path).expanduser().resolve()
    return str(source.with_name(f"{source.stem}_topdown.png"))


class RenderTopdownViewInvocation(
    BaseToolInvocation[RenderTopdownViewParams, dict[str, Any]]
):
    """Invocation for rendering a top-down mesh view."""

    def get_description(self) -> str:
        output_path = self.params.output_path or _default_output_path(self.params.mesh_path)
        return f"Render top-down view of {self.params.mesh_path!r} to {output_path!r}"

    async def execute(self) -> ToolResult:
        try:
            output_path = self.params.output_path or _default_output_path(self.params.mesh_path)
            result = await asyncio.to_thread(
                render_topdown_mesh_view,
                self.params.mesh_path,
                output_path,
                image_size=(self.params.width, self.params.height),
                padding_ratio=self.params.padding_ratio,
                background=tuple(self.params.background),
                mesh_color=tuple(self.params.mesh_color) if self.params.mesh_color else None,
                show_edges=self.params.show_edges,
                wall_overlays=validate_wall_overlays(self.params.wall_overlays),
                remove_ceiling=self.params.remove_ceiling,
                ceiling_z_quantile=self.params.ceiling_z_quantile,
                min_ceiling_xy_coverage=self.params.min_ceiling_xy_coverage,
            )
            if self.params.grid:
                bounds = result["mesh"]["bounds"]
                center = bounds["center"]
                frame_extent = result["camera"]["parallel_scale"] * 2.0
                result["grid"] = draw_coordinate_grid(
                    result["output_path"],
                    x_min=center[0] - frame_extent / 2.0,
                    x_max=center[0] + frame_extent / 2.0,
                    y_min=center[1] - frame_extent / 2.0,
                    y_max=center[1] + frame_extent / 2.0,
                    style="dark",
                )
            else:
                result["grid"] = {"enabled": False}
            return ToolResult(output=result)
        except (FileNotFoundError, ValueError) as exc:
            return ToolResult(error=str(exc))
        except Exception as exc:
            return ToolResult(error=f"Error rendering top-down view: {exc}")


class RenderTopdownViewTool(BaseDeclarativeTool):
    """Declarative tool for top-down mesh rendering."""

    def __init__(self) -> None:
        schema = make_tool_schema(
            name="render_topdown_view",
            description=(
                "Render an aligned room mesh from a top-down orthographic camera and save "
                "the screenshot as an image. Use this to visually inspect scan alignment, "
                "room footprint, and wall-like structures before layout extraction."
            ),
            parameters={
                "mesh_path": {
                    "type": "string",
                    "description": "Path to an aligned room scan mesh, usually a .ply file.",
                },
                "output_path": {
                    "type": "string",
                    "description": (
                        "Optional output image path. Defaults to '<mesh_stem>_topdown.png' "
                        "next to the input mesh."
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
                        "Extra XY framing around the scene as a fraction of max XY extent. "
                        "Defaults to 0.06."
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
                    "description": "Overlay a 10x10 coordinate grid and report cell size in meters.",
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
            required=["mesh_path"],
        )
        super().__init__("render_topdown_view", schema)

    async def build(self, params: dict[str, Any]) -> RenderTopdownViewInvocation:
        validated = validate_tool_params(RenderTopdownViewParams, params)
        return RenderTopdownViewInvocation(validated)


async def _run_cli(args: argparse.Namespace) -> int:
    params = {
        "mesh_path": args.mesh_path,
        "output_path": args.output_path,
        "width": args.width,
        "height": args.height,
        "padding_ratio": args.padding_ratio,
        "background": args.background,
        "mesh_color": args.mesh_color,
        "show_edges": args.show_edges,
        "remove_ceiling": not args.keep_ceiling,
        "wall_overlays": json.loads(args.wall_overlays) if args.wall_overlays else None,
        "grid": args.grid,
        "ceiling_z_quantile": args.ceiling_z_quantile,
        "min_ceiling_xy_coverage": args.min_ceiling_xy_coverage,
    }
    invocation = await RenderTopdownViewTool().build(params)
    result = await invocation.execute()
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    return 0 if result.is_success() else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Render a top-down room mesh view.")
    parser.add_argument("mesh_path", help="Path to a mesh file, e.g. .ply")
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
        default=DEFAULT_RENDER_PADDING_RATIO,
        help="Top-down camera padding as a fraction of max XY extent",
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
    parser.add_argument("--grid", action="store_true", help="Overlay a 10x10 coordinate grid")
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
