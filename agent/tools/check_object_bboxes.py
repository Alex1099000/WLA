"""Render robust panoptic object bounding boxes and return their XY coordinates."""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from tools.base import (
    BaseDeclarativeTool,
    BaseToolInvocation,
    ToolParamsModel,
    ToolResult,
    make_tool_schema,
    validate_tool_params,
)
from tools.image_grid import draw_coordinate_grid
from tools.panoptic_segmentation import (
    CLASS_COLORS,
    _font,
    draw_label,
    image_world_bounds,
    load_panoptic_scene,
    panoptic_object_instances,
    render_topdown_base,
    segment_intersects_bbox,
    world_to_pixel,
)
from tools.rendering import DEFAULT_RENDER_IMAGE_SIZE, DEFAULT_RENDER_PADDING_RATIO
from tools.wall_overlays import validate_wall_overlays

DEFAULT_RENDER_WIDTH, DEFAULT_RENDER_HEIGHT = DEFAULT_RENDER_IMAGE_SIZE


class CheckObjectBboxesParams(ToolParamsModel):
    mesh_path: str
    predictions_path: str
    output_path: str
    width: int = DEFAULT_RENDER_WIDTH
    height: int = DEFAULT_RENDER_HEIGHT
    padding_ratio: float = DEFAULT_RENDER_PADDING_RATIO
    remove_ceiling: bool = True
    ceiling_z_quantile: float = 0.97
    min_ceiling_xy_coverage: float = 0.2
    wall_overlays: list[dict[str, Any]] | None = None
    grid: bool = True
    lower_quantile: float = 0.05
    upper_quantile: float = 0.95
    min_instance_points: int = 50


def check_object_bboxes(
    *,
    mesh_path: str,
    predictions_path: str,
    output_path: str,
    width: int = DEFAULT_RENDER_WIDTH,
    height: int = DEFAULT_RENDER_HEIGHT,
    padding_ratio: float = DEFAULT_RENDER_PADDING_RATIO,
    remove_ceiling: bool = True,
    ceiling_z_quantile: float = 0.97,
    min_ceiling_xy_coverage: float = 0.2,
    wall_overlays: list[dict[str, Any]] | None = None,
    grid: bool = True,
    lower_quantile: float = 0.05,
    upper_quantile: float = 0.95,
    min_instance_points: int = 50,
) -> dict[str, Any]:
    """Draw per-instance robust XY boxes using lower/upper coordinate quantiles."""

    if not 0.0 <= lower_quantile < upper_quantile <= 1.0:
        raise ValueError("Require 0 <= lower_quantile < upper_quantile <= 1")
    if min_instance_points <= 0:
        raise ValueError("min_instance_points must be positive")

    _, _, scene = load_panoptic_scene(
        mesh_path=mesh_path,
        predictions_path=predictions_path,
    )
    overlays = validate_wall_overlays(wall_overlays)
    result = render_topdown_base(
        mesh_path=mesh_path,
        output_path=output_path,
        width=width,
        height=height,
        padding_ratio=padding_ratio,
        remove_ceiling=remove_ceiling,
        ceiling_z_quantile=ceiling_z_quantile,
        min_ceiling_xy_coverage=min_ceiling_xy_coverage,
        wall_overlays=overlays,
    )
    frame = image_world_bounds(result)
    image = Image.open(result["output_path"]).convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    label_font = _font(max(18, min(width, height) // 85))
    line_width = max(4, min(width, height) // 340)

    bboxes: list[dict[str, Any]] = []
    for instance in panoptic_object_instances(scene):
        if len(instance.point_indices) < min_instance_points:
            continue
        points_xy = scene.xyz[instance.point_indices, :2]
        lower = np.quantile(points_xy, lower_quantile, axis=0)
        upper = np.quantile(points_xy, upper_quantile, axis=0)
        x_min, y_min = (float(value) for value in lower)
        x_max, y_max = (float(value) for value in upper)
        corners = np.asarray([[x_min, y_max], [x_max, y_min]], dtype=float)
        pixels = world_to_pixel(corners, bounds=frame, width=width, height=height)
        left = int(min(pixels[0, 0], pixels[1, 0]))
        right = int(max(pixels[0, 0], pixels[1, 0]))
        top = int(min(pixels[0, 1], pixels[1, 1]))
        bottom = int(max(pixels[0, 1], pixels[1, 1]))
        color = tuple(int(value) for value in CLASS_COLORS[instance.class_id])
        draw.rectangle(
            (left, top, right, bottom),
            fill=(*color, 85),
            outline=(*color, 255),
            width=line_width,
        )
        draw_label(
            draw,
            pixel=(left, top),
            text=instance.label,
            color=color,
            font=label_font,
            image_size=image.size,
        )
        intersecting_wall_ids = [
            wall.id
            for wall in overlays
            if segment_intersects_bbox(
                wall,
                x_min=x_min,
                x_max=x_max,
                y_min=y_min,
                y_max=y_max,
            )
        ]
        bboxes.append(
            {
                "label": instance.label,
                "instance_id": instance.instance_id,
                "class_id": instance.class_id,
                "class_name": instance.class_name,
                "point_count": int(len(instance.point_indices)),
                "bbox_xy": {
                    "x_min": x_min,
                    "x_max": x_max,
                    "y_min": y_min,
                    "y_max": y_max,
                },
                "center_xy": [
                    float((x_min + x_max) / 2.0),
                    float((y_min + y_max) / 2.0),
                ],
                "intersecting_wall_ids": intersecting_wall_ids,
            }
        )

    image.alpha_composite(layer)
    image.convert("RGB").save(result["output_path"])

    if grid:
        result["grid"] = draw_coordinate_grid(
            result["output_path"],
            x_min=frame["x_min"],
            x_max=frame["x_max"],
            y_min=frame["y_min"],
            y_max=frame["y_max"],
            style="dark",
        )
    else:
        result["grid"] = {"enabled": False}
    result["object_bboxes"] = {
        "scene_id": scene.scene_id,
        "coordinate_alignment": scene.alignment,
        "lower_quantile": float(lower_quantile),
        "upper_quantile": float(upper_quantile),
        "instance_count": len(bboxes),
        "bboxes": bboxes,
        "interpretation": (
            "A wall/bbox intersection is a review hint, not an automatic error: furniture may "
            "touch or occlude a real wall, and segmentation bboxes can be wrong."
        ),
    }
    return result


class CheckObjectBboxesInvocation(
    BaseToolInvocation[CheckObjectBboxesParams, dict[str, Any]]
):
    def get_description(self) -> str:
        return "Render and return robust panoptic object bounding boxes"

    async def execute(self) -> ToolResult:
        try:
            result = await asyncio.to_thread(check_object_bboxes, **self.params.model_dump())
            return ToolResult(output=result)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            return ToolResult(error=str(exc))
        except Exception as exc:
            return ToolResult(error=f"Error checking object bounding boxes: {exc}")


class CheckObjectBboxesTool(BaseDeclarativeTool):
    def __init__(self) -> None:
        schema = make_tool_schema(
            name="check_object_bboxes",
            description=(
                "Compute robust XY bounding boxes for every predicted panoptic object instance "
                "using the 5th and 95th coordinate quantiles, render labeled boxes over the "
                "standard top-down mesh view, and return box coordinates as JSON. Pass proposed "
                "wall_overlays to identify wall segments that intersect object boxes. Treat an "
                "intersection as a reason to inspect or adjust the wall, not as automatic rejection."
            ),
            parameters={
                "mesh_path": {"type": "string"},
                "predictions_path": {"type": "string"},
                "output_path": {"type": "string"},
                "grid": {
                    "type": "boolean",
                    "description": "Overlay a coordinate grid. Defaults to true.",
                },
                "wall_overlays": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": (
                        "Optional proposed walls. The result reports which wall IDs intersect "
                        "each robust object bbox."
                    ),
                },
                "remove_ceiling": {"type": "boolean"},
                "lower_quantile": {
                    "type": "number",
                    "description": "Lower robust bbox quantile. Defaults to 0.05.",
                },
                "upper_quantile": {
                    "type": "number",
                    "description": "Upper robust bbox quantile. Defaults to 0.95.",
                },
                "min_instance_points": {
                    "type": "integer",
                    "description": "Minimum final panoptic instance size. Defaults to 50 points.",
                },
                "width": {"type": "integer"},
                "height": {"type": "integer"},
                "padding_ratio": {"type": "number"},
                "ceiling_z_quantile": {"type": "number"},
                "min_ceiling_xy_coverage": {"type": "number"},
            },
            required=["mesh_path", "predictions_path", "output_path"],
        )
        super().__init__("check_object_bboxes", schema)

    async def build(self, params: dict[str, Any]) -> CheckObjectBboxesInvocation:
        return CheckObjectBboxesInvocation(
            validate_tool_params(CheckObjectBboxesParams, params)
        )
