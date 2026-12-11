"""Render a perspective view from inside an aligned room mesh."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
from pydantic import model_validator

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
    render_mesh_view,
    render_topdown_mesh_view,
)
from tools.wall_overlays import validate_wall_overlays

DEFAULT_RENDER_WIDTH = DEFAULT_RENDER_IMAGE_SIZE[0]
DEFAULT_RENDER_HEIGHT = 2028
DEFAULT_CAMERA_HEIGHT = 1.65
DEFAULT_PITCH_DEGREES = -15.0
DEFAULT_FOV_DEGREES = 115.0
DEFAULT_MINIMAP_SIZE_RATIO = 0.30


class RenderRoomViewParams(ToolParamsModel):
    """Parameters for render_room_view."""

    mesh_path: str
    question: str
    position: list[float]
    heading_degrees: float | None = None
    look_at: list[float] | None = None
    output_path: str | None = None
    camera_height: float = DEFAULT_CAMERA_HEIGHT
    pitch_degrees: float = DEFAULT_PITCH_DEGREES
    fov_degrees: float = DEFAULT_FOV_DEGREES
    width: int = DEFAULT_RENDER_WIDTH
    height: int = DEFAULT_RENDER_HEIGHT
    remove_ceiling: bool = True
    ceiling_z_quantile: float = 0.97
    min_ceiling_xy_coverage: float = 0.2
    include_minimap: bool = True
    minimap_size_ratio: float = DEFAULT_MINIMAP_SIZE_RATIO
    wall_overlays: list[dict[str, Any]] | None = None

    @model_validator(mode="after")
    def validate_view(self) -> "RenderRoomViewParams":
        if not self.question.strip():
            raise ValueError("question must be a non-empty description of what this render should answer")
        if len(self.position) != 2:
            raise ValueError("position must contain exactly two values: [x, y]")
        if self.look_at is not None and len(self.look_at) != 2:
            raise ValueError("look_at must contain exactly two values: [x, y]")
        if self.heading_degrees is None and self.look_at is None:
            raise ValueError("provide either heading_degrees or look_at")
        if self.heading_degrees is not None and self.look_at is not None:
            raise ValueError("provide only one of heading_degrees or look_at")
        if self.camera_height <= 0:
            raise ValueError("camera_height must be positive")
        if not -89.0 < self.pitch_degrees < 89.0:
            raise ValueError("pitch_degrees must be in the (-89, 89) range")
        if not 1.0 <= self.fov_degrees <= 179.0:
            raise ValueError("fov_degrees must be in the [1, 179] range")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width and height must be positive")
        if not 0.12 <= self.minimap_size_ratio <= 0.45:
            raise ValueError("minimap_size_ratio must be in the [0.12, 0.45] range")
        return self


def _default_output_path(mesh_path: str) -> str:
    source = Path(mesh_path).expanduser().resolve()
    return str(source.with_name(f"{source.stem}_room_view.png"))


def _build_room_camera(
    mesh_path: str | Path,
    *,
    position: list[float],
    heading_degrees: float | None,
    look_at: list[float] | None,
    camera_height: float,
    pitch_degrees: float,
) -> dict[str, Any]:
    _, mesh = _read_mesh(mesh_path)
    bounds = _mesh_bounds(mesh)
    floor_z = bounds["min"][2]
    camera_z = floor_z + camera_height
    camera_position = (float(position[0]), float(position[1]), float(camera_z))

    pitch_rad = math.radians(float(pitch_degrees))
    if look_at is not None:
        dx = float(look_at[0]) - camera_position[0]
        dy = float(look_at[1]) - camera_position[1]
        horizontal_distance = math.hypot(dx, dy)
        if horizontal_distance <= 1e-6:
            raise ValueError("look_at must be different from position")
        heading = math.degrees(math.atan2(dy, dx))
        target_xy = (float(look_at[0]), float(look_at[1]))
    else:
        heading = float(heading_degrees)
        heading_rad = math.radians(heading)
        look_distance = 1.0
        dx = math.cos(heading_rad) * look_distance
        dy = math.sin(heading_rad) * look_distance
        horizontal_distance = look_distance
        target_xy = (camera_position[0] + dx, camera_position[1] + dy)

    target_z = camera_z + horizontal_distance * math.tan(pitch_rad)
    return {
        "position": camera_position,
        "target": (target_xy[0], target_xy[1], float(target_z)),
        "up": (0.0, 0.0, 1.0),
        "heading_degrees": float(heading),
        "pitch_degrees": float(pitch_degrees),
        "camera_height": float(camera_height),
        "floor_z": float(floor_z),
    }


def _world_to_minimap_pixel(
    x: float,
    y: float,
    *,
    bounds: dict[str, list[float]],
    width: int,
    height: int,
    padding_ratio: float = DEFAULT_RENDER_PADDING_RATIO,
) -> tuple[float, float]:
    xmin, ymin, _ = bounds["min"]
    xmax, ymax, _ = bounds["max"]
    extent = bounds["extent"]
    xy_extent = max(float(extent[0]), float(extent[1]), 1e-6)
    frame_extent = xy_extent * (1.0 + padding_ratio)
    x_center = (float(xmin) + float(xmax)) / 2.0
    y_center = (float(ymin) + float(ymax)) / 2.0
    frame_xmin = x_center - frame_extent / 2.0
    frame_ymin = y_center - frame_extent / 2.0
    px = (float(x) - frame_xmin) / frame_extent * width
    py = height - ((float(y) - frame_ymin) / frame_extent * height)
    return px, py


def _draw_minimap_overlay(
    image_path: str | Path,
    *,
    minimap_path: str | Path,
    bounds: dict[str, list[float]],
    room_view: dict[str, Any],
    minimap_size_ratio: float,
    fov_degrees: float,
    wall_overlays: list[dict[str, Any]] | None = None,
    grid: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Paste a top-down navigation minimap onto an existing perspective render."""

    target_path = Path(image_path).expanduser().resolve()
    image = Image.open(target_path).convert("RGBA")
    width, height = image.size
    map_size = int(round(min(width, height) * minimap_size_ratio))
    map_size = max(260, min(map_size, int(min(width, height) * 0.45)))
    outer_pad = max(8, int(round(map_size * 0.018)))
    footer_height = max(32, int(round(map_size * 0.065)))
    panel_width = map_size + outer_pad * 2
    panel_height = map_size + footer_height + outer_pad * 2
    panel_x = 0
    panel_y = height - panel_height
    map_x = panel_x + outer_pad
    map_y = panel_y + outer_pad

    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    panel_rect = (panel_x, panel_y, panel_x + panel_width, panel_y + panel_height)
    draw.rounded_rectangle(
        panel_rect,
        radius=max(10, outer_pad // 2),
        fill=(255, 255, 255, 232),
        outline=(0, 0, 0, 230),
        width=max(3, map_size // 120),
    )

    minimap = Image.open(minimap_path).convert("RGBA").resize((map_size, map_size), Image.Resampling.LANCZOS)
    image.alpha_composite(overlay)
    image.alpha_composite(minimap, (map_x, map_y))

    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rectangle(
        (map_x, map_y, map_x + map_size, map_y + map_size),
        outline=(0, 0, 0, 255),
        width=max(3, map_size // 110),
    )

    for wall in wall_overlays or []:
        footprint = wall.get("footprint", [])
        if len(footprint) < 3:
            continue
        pixels = [
            (
                map_x
                + _world_to_minimap_pixel(
                    point[0],
                    point[1],
                    bounds=bounds,
                    width=map_size,
                    height=map_size,
                )[0],
                map_y
                + _world_to_minimap_pixel(
                    point[0],
                    point[1],
                    bounds=bounds,
                    width=map_size,
                    height=map_size,
                )[1],
            )
            for point in footprint
        ]
        color = wall.get("color", "#ff3333")
        outline = tuple(int(color.strip("#")[index : index + 2], 16) for index in (0, 2, 4)) + (255,)
        draw.line(pixels + [pixels[0]], fill=outline, width=max(3, map_size // 140))
        center = wall.get("center")
        if center:
            label_x, label_y = _world_to_minimap_pixel(
                center[0],
                center[1],
                bounds=bounds,
                width=map_size,
                height=map_size,
            )
            draw.text((map_x + label_x + 5, map_y + label_y + 5), wall.get("label", wall["id"]), fill=(0, 0, 0, 255))

    position_xy = room_view["position_xy"]
    heading_degrees = float(room_view["heading_degrees"])
    cam_px, cam_py = _world_to_minimap_pixel(
        position_xy[0],
        position_xy[1],
        bounds=bounds,
        width=map_size,
        height=map_size,
    )
    cam_x = map_x + cam_px
    cam_y = map_y + cam_py
    heading_rad = math.radians(heading_degrees)
    dir_x = math.cos(heading_rad)
    dir_y = math.sin(heading_rad)
    arrow_len = map_size * 0.22
    arrow_end = (cam_x + dir_x * arrow_len, cam_y - dir_y * arrow_len)

    cone_len = map_size * 0.32
    left_rad = heading_rad + math.radians(float(fov_degrees) / 2.0)
    right_rad = heading_rad - math.radians(float(fov_degrees) / 2.0)
    cone = [
        (cam_x, cam_y),
        (cam_x + math.cos(left_rad) * cone_len, cam_y - math.sin(left_rad) * cone_len),
        (cam_x + math.cos(right_rad) * cone_len, cam_y - math.sin(right_rad) * cone_len),
    ]
    draw.polygon(cone, fill=(255, 215, 0, 78), outline=(130, 90, 0, 210))
    line_width = max(6, map_size // 55)
    draw.line((cam_x, cam_y, arrow_end[0], arrow_end[1]), fill=(0, 0, 0, 255), width=line_width + 4)
    draw.line((cam_x, cam_y, arrow_end[0], arrow_end[1]), fill=(255, 45, 45, 255), width=line_width)
    arrow_head = max(16, map_size * 0.045)
    left_head = heading_rad + math.radians(150)
    right_head = heading_rad - math.radians(150)
    head = [
        arrow_end,
        (arrow_end[0] + math.cos(left_head) * arrow_head, arrow_end[1] - math.sin(left_head) * arrow_head),
        (arrow_end[0] + math.cos(right_head) * arrow_head, arrow_end[1] - math.sin(right_head) * arrow_head),
    ]
    draw.polygon(head, fill=(255, 45, 45, 255), outline=(0, 0, 0, 255))
    radius = max(10, map_size // 34)
    draw.ellipse((cam_x - radius, cam_y - radius, cam_x + radius, cam_y + radius), fill=(255, 45, 45, 255), outline=(0, 0, 0, 255), width=max(3, map_size // 140))

    small_font_size = max(15, int(round(map_size / 23)))
    try:
        small_font = ImageFont.truetype("DejaVuSans-Bold.ttf", small_font_size)
    except OSError:
        small_font = ImageFont.load_default()

    coords = f"x={position_xy[0]:.2f} y={position_xy[1]:.2f} heading={heading_degrees:.0f}deg"
    draw.text(
        (panel_x + outer_pad, map_y + map_size + max(8, outer_pad // 2)),
        coords,
        fill=(0, 0, 0, 255),
        font=small_font,
    )
    compass_pad = max(10, map_size // 35)
    compass_x = map_x + map_size - compass_pad - small_font_size * 2
    compass_y = map_y + compass_pad
    draw.text((compass_x, compass_y), "N", fill=(0, 0, 0, 255), font=small_font)
    draw.line(
        (
            compass_x + small_font_size * 0.45,
            compass_y + small_font_size * 2.1,
            compass_x + small_font_size * 0.45,
            compass_y + small_font_size * 0.95,
        ),
        fill=(0, 0, 0, 255),
        width=max(3, map_size // 150),
    )

    image.alpha_composite(overlay)
    image.convert("RGB").save(target_path)
    return {
        "enabled": True,
        "frame": {
            "x": int(panel_x),
            "y": int(panel_y),
            "width": int(panel_width),
            "height": int(panel_height),
        },
        "map_size": int(map_size),
        "camera_pixel": [int(round(cam_x)), int(round(cam_y))],
        "size_ratio": float(minimap_size_ratio),
        "grid": grid or {"enabled": False},
    }


def render_room_mesh_view(
    mesh_path: str | Path,
    output_path: str | Path,
    *,
    question: str,
    position: list[float],
    heading_degrees: float | None = None,
    look_at: list[float] | None = None,
    camera_height: float = DEFAULT_CAMERA_HEIGHT,
    pitch_degrees: float = DEFAULT_PITCH_DEGREES,
    fov_degrees: float = DEFAULT_FOV_DEGREES,
    image_size: tuple[int, int] = DEFAULT_RENDER_IMAGE_SIZE,
    remove_ceiling: bool = True,
    ceiling_z_quantile: float = 0.97,
    min_ceiling_xy_coverage: float = 0.2,
    include_minimap: bool = True,
    minimap_size_ratio: float = DEFAULT_MINIMAP_SIZE_RATIO,
    wall_overlays: list[dict[str, Any]] | None = None,
    point_splat_radius: float | None = None,
) -> dict[str, Any]:
    """Render a perspective room view from an agent-friendly camera pose."""

    camera = _build_room_camera(
        mesh_path,
        position=position,
        heading_degrees=heading_degrees,
        look_at=look_at,
        camera_height=camera_height,
        pitch_degrees=pitch_degrees,
    )
    validated_wall_overlays = validate_wall_overlays(wall_overlays)
    result = render_mesh_view(
        mesh_path,
        output_path,
        camera_position=camera["position"],
        camera_target=camera["target"],
        camera_up=camera["up"],
        image_size=image_size,
        parallel_projection=False,
        view_angle_degrees=fov_degrees,
        wall_overlays=validated_wall_overlays,
        remove_ceiling=remove_ceiling,
        ceiling_z_quantile=ceiling_z_quantile,
        min_ceiling_xy_coverage=min_ceiling_xy_coverage,
        point_splat_radius=point_splat_radius,
    )
    result["room_view"] = {
        "question": question,
        "position_xy": [float(position[0]), float(position[1])],
        "heading_degrees": camera["heading_degrees"],
        "look_at_xy": [float(value) for value in look_at] if look_at is not None else None,
        "camera_height": camera["camera_height"],
        "floor_z": camera["floor_z"],
        "pitch_degrees": camera["pitch_degrees"],
        "fov_degrees": float(fov_degrees),
    }
    if include_minimap:
        output = Path(output_path).expanduser().resolve()
        with tempfile.TemporaryDirectory() as temp_dir:
            minimap_path = Path(temp_dir) / "minimap_topdown.png"
            minimap_result = render_topdown_mesh_view(
                mesh_path,
                minimap_path,
                image_size=(768, 768),
                remove_ceiling=remove_ceiling,
                ceiling_z_quantile=ceiling_z_quantile,
                min_ceiling_xy_coverage=min_ceiling_xy_coverage,
                wall_overlays=validated_wall_overlays,
                point_splat_radius=point_splat_radius,
            )
            bounds = minimap_result["mesh"]["bounds"]
            center = bounds["center"]
            frame_extent = minimap_result["camera"]["parallel_scale"] * 2.0
            minimap_grid = draw_coordinate_grid(
                minimap_path,
                x_min=center[0] - frame_extent / 2.0,
                x_max=center[0] + frame_extent / 2.0,
                y_min=center[1] - frame_extent / 2.0,
                y_max=center[1] + frame_extent / 2.0,
                style="dark",
            )
            result["minimap"] = _draw_minimap_overlay(
                output,
                minimap_path=minimap_path,
                bounds=result["mesh"]["bounds"],
                room_view=result["room_view"],
                minimap_size_ratio=minimap_size_ratio,
                fov_degrees=fov_degrees,
                wall_overlays=result.get("wall_overlays", []),
                grid=minimap_grid,
            )
    else:
        result["minimap"] = {"enabled": False}
    return result


class RenderRoomViewInvocation(BaseToolInvocation[RenderRoomViewParams, dict[str, Any]]):
    """Invocation for rendering a perspective room view."""

    def get_description(self) -> str:
        output_path = self.params.output_path or _default_output_path(self.params.mesh_path)
        return f"Render room view of {self.params.mesh_path!r} to {output_path!r}"

    async def execute(self) -> ToolResult:
        try:
            output_path = self.params.output_path or _default_output_path(self.params.mesh_path)
            result = await asyncio.to_thread(
                render_room_mesh_view,
                self.params.mesh_path,
                output_path,
                question=self.params.question,
                position=self.params.position,
                heading_degrees=self.params.heading_degrees,
                look_at=self.params.look_at,
                camera_height=self.params.camera_height,
                pitch_degrees=self.params.pitch_degrees,
                fov_degrees=self.params.fov_degrees,
                image_size=(self.params.width, self.params.height),
                remove_ceiling=self.params.remove_ceiling,
                ceiling_z_quantile=self.params.ceiling_z_quantile,
                min_ceiling_xy_coverage=self.params.min_ceiling_xy_coverage,
                include_minimap=self.params.include_minimap,
                minimap_size_ratio=self.params.minimap_size_ratio,
                wall_overlays=self.params.wall_overlays,
            )
            return ToolResult(output=result)
        except (FileNotFoundError, ValueError) as exc:
            return ToolResult(error=str(exc))
        except Exception as exc:
            return ToolResult(error=f"Error rendering room view: {exc}")


class RenderRoomViewTool(BaseDeclarativeTool):
    """Declarative tool for perspective room rendering."""

    def __init__(self) -> None:
        schema = make_tool_schema(
            name="render_room_view",
            description=(
                "Render an aligned room mesh from a perspective camera inside the room. "
                "Use this to inspect walls and geometry by moving through the scene."
            ),
            parameters={
                "mesh_path": {
                    "type": "string",
                    "description": "Path to an aligned room scan mesh, usually a .ply file.",
                },
                "question": {
                    "type": "string",
                    "description": (
                        "Required. Ask a visually answerable question. Room-view renders have no coordinate "
                        "grid, so do not ask for exact endpoints, lengths, or numeric positions. When checking "
                        "a specific wall, pass it in wall_overlays and ask whether it is visible, structural, "
                        "aligned, too long/short, shifted, occluded, or needs another view. For a topology "
                        "region, pass all current/proposed connected segments together and ask which complete "
                        "boundary path is visible, how its endpoints connect, and which walls need trimming "
                        "or extension."
                    ),
                },
                "position": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Camera XY position in meters: [x, y].",
                },
                "heading_degrees": {
                    "type": "number",
                    "description": (
                        "Horizontal view direction in degrees. 0 looks along +X, 90 along +Y. "
                        "Provide either heading_degrees or look_at."
                    ),
                },
                "look_at": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": (
                        "Optional XY point to look at: [x, y]. Provide either look_at or "
                        "heading_degrees."
                    ),
                },
                "output_path": {
                    "type": "string",
                    "description": (
                        "Optional output image path. Defaults to '<mesh_stem>_room_view.png' "
                        "next to the input mesh."
                    ),
                },
                "camera_height": {
                    "type": "number",
                    "description": "Camera height above the mesh floor in meters. Defaults to 1.65.",
                },
                "pitch_degrees": {
                    "type": "number",
                    "description": "Vertical look pitch in degrees. Defaults to -15.",
                },
                "fov_degrees": {
                    "type": "number",
                    "description": "Perspective camera field of view in degrees. Defaults to 55.",
                },
                "width": {"type": "integer", "description": "Output image width. Defaults to 2048."},
                "height": {"type": "integer", "description": "Output image height. Defaults to 2028."},
                "remove_ceiling": {
                    "type": "boolean",
                    "description": "Remove detected ceiling before rendering. Defaults to true.",
                },
                "include_minimap": {
                    "type": "boolean",
                    "description": "Draw a top-down minimap with camera position and direction. Defaults to true.",
                },
                "minimap_size_ratio": {
                    "type": "number",
                    "description": "Minimap size as a fraction of image size. Defaults to 0.30.",
                },
                "wall_overlays": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": (
                        "Optional wall segment boxes to render as wireframe 3D overlays "
                        "with visible tube edges and labels. Also shown on the minimap."
                    ),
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
            required=["mesh_path", "question", "position"],
        )
        super().__init__("render_room_view", schema)

    async def build(self, params: dict[str, Any]) -> RenderRoomViewInvocation:
        validated = validate_tool_params(RenderRoomViewParams, params)
        return RenderRoomViewInvocation(validated)


async def _run_cli(args: argparse.Namespace) -> int:
    invocation = await RenderRoomViewTool().build(
        {
            "mesh_path": args.mesh_path,
            "question": args.question,
            "position": args.position,
            "heading_degrees": args.heading_degrees,
            "look_at": args.look_at,
            "output_path": args.output_path,
            "camera_height": args.camera_height,
            "pitch_degrees": args.pitch_degrees,
            "fov_degrees": args.fov_degrees,
            "width": args.width,
            "height": args.height,
            "remove_ceiling": not args.keep_ceiling,
            "include_minimap": not args.no_minimap,
            "minimap_size_ratio": args.minimap_size_ratio,
            "wall_overlays": json.loads(args.wall_overlays) if args.wall_overlays else None,
            "ceiling_z_quantile": args.ceiling_z_quantile,
            "min_ceiling_xy_coverage": args.min_ceiling_xy_coverage,
        }
    )
    result = await invocation.execute()
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    return 0 if result.is_success() else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Render a perspective room mesh view.")
    parser.add_argument("mesh_path", help="Path to a mesh file, e.g. .ply")
    parser.add_argument("--question", required=True, help="Question this render should answer")
    parser.add_argument("--position", type=float, nargs=2, required=True, metavar=("X", "Y"))
    parser.add_argument("--heading-degrees", type=float, default=None)
    parser.add_argument("--look-at", type=float, nargs=2, default=None, metavar=("X", "Y"))
    parser.add_argument("--output-path", help="Output image path")
    parser.add_argument("--camera-height", type=float, default=DEFAULT_CAMERA_HEIGHT)
    parser.add_argument("--pitch-degrees", type=float, default=DEFAULT_PITCH_DEGREES)
    parser.add_argument("--fov-degrees", type=float, default=DEFAULT_FOV_DEGREES)
    parser.add_argument("--width", type=int, default=DEFAULT_RENDER_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_RENDER_HEIGHT)
    parser.add_argument("--keep-ceiling", action="store_true")
    parser.add_argument("--no-minimap", action="store_true")
    parser.add_argument("--minimap-size-ratio", type=float, default=DEFAULT_MINIMAP_SIZE_RATIO)
    parser.add_argument("--wall-overlays", help="JSON array of wall overlay specs")
    parser.add_argument("--ceiling-z-quantile", type=float, default=0.97)
    parser.add_argument("--min-ceiling-xy-coverage", type=float, default=0.2)
    args = parser.parse_args()
    return asyncio.run(_run_cli(args))


if __name__ == "__main__":
    raise SystemExit(main())
