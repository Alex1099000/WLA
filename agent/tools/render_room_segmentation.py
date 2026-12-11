"""Render panoptic wall/object projections over the standard top-down mesh view."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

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
    OBJECT_CLASS_IDS,
    WALL_COLOR_HEX,
    WALL_COLOR_NAME,
    _font,
    draw_label,
    image_world_bounds,
    load_panoptic_scene,
    panoptic_object_instances,
    render_topdown_base,
    sample_indices,
    world_to_pixel,
)
from tools.rendering import DEFAULT_RENDER_IMAGE_SIZE, DEFAULT_RENDER_PADDING_RATIO
from tools.wall_overlays import validate_wall_overlays

DEFAULT_RENDER_WIDTH, DEFAULT_RENDER_HEIGHT = DEFAULT_RENDER_IMAGE_SIZE
WALL_COMPONENT_BIN_SIZE = 0.08
WALL_COMPONENT_TOP_K = 10


class RenderRoomSegmentationParams(ToolParamsModel):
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
    wall_point_size: int = 7
    object_point_size: int = 10
    max_projection_points: int = 150_000
    min_label_points: int = 200


def _axis_wall_components(points_xyz: np.ndarray) -> list[dict[str, Any]]:
    """Return compact machine-readable line hints from semantic wall points."""

    if len(points_xyz) == 0:
        return []
    z = points_xyz[:, 2]
    z_lo, z_hi = np.quantile(z, [0.15, 0.95])
    points = points_xyz[(z >= z_lo) & (z <= z_hi), :2]
    components: list[dict[str, Any]] = []
    for axis, cross_index, along_index in (("x", 0, 1), ("y", 1, 0)):
        cross = points[:, cross_index]
        minimum = float(np.min(cross))
        bins = np.floor((cross - minimum) / WALL_COMPONENT_BIN_SIZE).astype(int)
        counts = np.bincount(bins)
        selected: list[int] = []
        for index in np.argsort(counts)[::-1]:
            index = int(index)
            if counts[index] <= 0 or any(abs(index - previous) <= 1 for previous in selected):
                continue
            selected.append(index)
            mask = bins == index
            along = points[mask, along_index]
            if len(along) < 20:
                continue
            lo, hi = np.quantile(along, [0.03, 0.97])
            coordinate = minimum + (index + 0.5) * WALL_COMPONENT_BIN_SIZE
            components.append(
                {
                    "axis": axis,
                    "coordinate": float(coordinate),
                    "support_interval": [float(lo), float(hi)],
                    "point_count": int(counts[index]),
                    "bin_size": WALL_COMPONENT_BIN_SIZE,
                }
            )
            if len(selected) >= WALL_COMPONENT_TOP_K:
                break
    return components


def render_room_segmentation(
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
    wall_point_size: int = 7,
    object_point_size: int = 10,
    max_projection_points: int = 150_000,
    min_label_points: int = 200,
) -> dict[str, Any]:
    """Render unfiltered panoptic wall/object XY projections over an RGB top-down."""

    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if wall_point_size <= 0 or object_point_size <= 0:
        raise ValueError("point sizes must be positive")
    if max_projection_points <= 0:
        raise ValueError("max_projection_points must be positive")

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

    image = Image.open(result["output_path"]).convert("RGBA")
    object_projection_layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    wall_projection_layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    frame = image_world_bounds(result)

    def draw_projected_points(
        layer: Image.Image,
        pixels: np.ndarray,
        *,
        color: tuple[int, int, int],
        alpha: int,
        size: int,
    ) -> None:
        if len(pixels) == 0:
            return
        valid = (
            (pixels[:, 0] >= 0)
            & (pixels[:, 0] < width)
            & (pixels[:, 1] >= 0)
            & (pixels[:, 1] < height)
        )
        pixels = pixels[valid]
        mask_values = np.zeros((height, width), dtype=np.uint8)
        mask_values[pixels[:, 1], pixels[:, 0]] = 255
        filter_size = max(1, int(size))
        if filter_size % 2 == 0:
            filter_size += 1
        mask = Image.fromarray(mask_values, mode="L")
        if filter_size > 1:
            mask = mask.filter(ImageFilter.MaxFilter(filter_size))
        layer.paste((*color, alpha), (0, 0, width, height), mask)

    all_wall_indices = np.flatnonzero(scene.semantic == 0)
    wall_components = _axis_wall_components(scene.xyz[all_wall_indices])
    wall_indices = all_wall_indices
    object_indices = np.flatnonzero(np.isin(scene.semantic, OBJECT_CLASS_IDS))
    wall_limit = max(1, int(max_projection_points * 0.45))
    object_limit = max(1, max_projection_points - wall_limit)
    wall_indices = sample_indices(wall_indices, wall_limit)
    object_indices = sample_indices(object_indices, object_limit)

    wall_pixels = world_to_pixel(
        scene.xyz[wall_indices, :2],
        bounds=frame,
        width=width,
        height=height,
    )
    draw_projected_points(
        wall_projection_layer,
        wall_pixels,
        color=tuple(int(value) for value in CLASS_COLORS[0]),
        alpha=255,
        size=wall_point_size,
    )
    for class_id in OBJECT_CLASS_IDS:
        class_indices = object_indices[scene.semantic[object_indices] == class_id]
        if len(class_indices) == 0:
            continue
        pixels = world_to_pixel(
            scene.xyz[class_indices, :2],
            bounds=frame,
            width=width,
            height=height,
        )
        draw_projected_points(
            object_projection_layer,
            pixels,
            color=tuple(int(value) for value in CLASS_COLORS[class_id]),
            alpha=235,
            size=object_point_size,
        )
    image.alpha_composite(object_projection_layer)

    annotation_layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    annotation_draw = ImageDraw.Draw(annotation_layer)
    label_font = _font(max(18, min(width, height) // 85))
    object_summaries: list[dict[str, Any]] = []
    for instance in panoptic_object_instances(scene):
        points = scene.xyz[instance.point_indices]
        center_xy = np.median(points[:, :2], axis=0)
        pixel = world_to_pixel(
            center_xy.reshape(1, 2),
            bounds=frame,
            width=width,
            height=height,
        )[0]
        shown = len(instance.point_indices) >= min_label_points
        if shown:
            draw_label(
                annotation_draw,
                pixel=(int(pixel[0]), int(pixel[1])),
                text=instance.label,
                color=tuple(int(value) for value in CLASS_COLORS[instance.class_id]),
                font=label_font,
                image_size=image.size,
            )
        object_summaries.append(
            {
                "label": instance.label,
                "instance_id": instance.instance_id,
                "class_id": instance.class_id,
                "point_count": int(len(instance.point_indices)),
                "center_xy": [float(center_xy[0]), float(center_xy[1])],
                "label_shown": shown,
            }
        )

    image.alpha_composite(annotation_layer)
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
    # Semantic wall points are the primary signal in this render. Composite
    # them last so objects, labels, overlays, and grid lines cannot obscure them.
    final_image = Image.open(result["output_path"]).convert("RGBA")
    final_image.alpha_composite(wall_projection_layer)
    final_image.convert("RGB").save(result["output_path"])
    result["segmentation"] = {
        "scene_id": scene.scene_id,
        "coordinate_alignment": scene.alignment,
        "source": "pred_pts_seg panoptic outputs",
        "floor_rendered": False,
        "wall_filtering": "none",
        "wall_color": {"name": WALL_COLOR_NAME, "hex": WALL_COLOR_HEX, "class_id": 0},
        "wall_point_count": int(np.count_nonzero(scene.semantic == 0)),
        "projected_wall_point_count": int(len(wall_indices)),
        "projected_object_point_count": int(len(object_indices)),
        "wall_axis_components": wall_components,
        "objects": object_summaries,
    }
    return result


class RenderRoomSegmentationInvocation(
    BaseToolInvocation[RenderRoomSegmentationParams, dict[str, Any]]
):
    def get_description(self) -> str:
        return "Render top-down panoptic wall and object projections"

    async def execute(self) -> ToolResult:
        try:
            result = await asyncio.to_thread(
                render_room_segmentation,
                **self.params.model_dump(),
            )
            return ToolResult(output=result)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            return ToolResult(error=str(exc))
        except Exception as exc:
            return ToolResult(error=f"Error rendering room segmentation: {exc}")


class RenderRoomSegmentationTool(BaseDeclarativeTool):
    def __init__(self) -> None:
        schema = make_tool_schema(
            name="render_room_segmentation",
            description=(
                "Render the standard top-down RGB mesh view with unfiltered panoptic XY "
                "projections for predicted walls and object instances. Floor points are hidden; "
                f"predicted wall points are {WALL_COLOR_NAME} ({WALL_COLOR_HEX}). "
                "Use this as a semantic prior for room footprint, clutter, doors/windows, and "
                "possible missing or false mesh wall evidence. It is not structural proof."
            ),
            parameters={
                "mesh_path": {"type": "string"},
                "predictions_path": {"type": "string"},
                "output_path": {"type": "string"},
                "grid": {
                    "type": "boolean",
                    "description": "Overlay the standard top-down coordinate grid. Defaults to true.",
                },
                "wall_overlays": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Optional proposed walls to compare with segmentation.",
                },
                "remove_ceiling": {
                    "type": "boolean",
                    "description": "Remove a detected ceiling from the underlying mesh render.",
                },
                "width": {"type": "integer"},
                "height": {"type": "integer"},
                "padding_ratio": {"type": "number"},
                "ceiling_z_quantile": {"type": "number"},
                "min_ceiling_xy_coverage": {"type": "number"},
                "wall_point_size": {"type": "integer"},
                "object_point_size": {"type": "integer"},
                "max_projection_points": {"type": "integer"},
                "min_label_points": {"type": "integer"},
            },
            required=["mesh_path", "predictions_path", "output_path"],
        )
        super().__init__("render_room_segmentation", schema)

    async def build(self, params: dict[str, Any]) -> RenderRoomSegmentationInvocation:
        return RenderRoomSegmentationInvocation(
            validate_tool_params(RenderRoomSegmentationParams, params)
        )
