"""3D wall overlay helpers for room layout render tools."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyvista as pv
from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_WALL_THICKNESS = 0.12
DEFAULT_WALL_FACE_OPACITY = 0.0
DEFAULT_WALL_TOP_FACE_OPACITY = 0.0
DEFAULT_WALL_EDGE_RADIUS = 0.016
DEFAULT_WALL_HEIGHT = 2.4
DEFAULT_WALL_COLORS = (
    "#ff3333",
    "#3366ff",
    "#22aa55",
    "#ff9900",
    "#aa33ff",
    "#00aabb",
)


class WallOverlaySpec(BaseModel):
    """Wall segment rendered as a wireframe 3D box."""

    model_config = ConfigDict(extra="forbid")

    id: str
    left: tuple[float, float]
    right: tuple[float, float]
    z_min: float
    z_max: float
    thickness: float = DEFAULT_WALL_THICKNESS
    color: str | None = None
    label: str | None = None
    face_opacity: float = DEFAULT_WALL_FACE_OPACITY
    top_face_opacity: float = DEFAULT_WALL_TOP_FACE_OPACITY
    edge_radius: float = DEFAULT_WALL_EDGE_RADIUS
    proposal_id: str | None = None
    segment_id: str | None = None

    @model_validator(mode="after")
    def validate_wall(self) -> "WallOverlaySpec":
        if not self.id:
            raise ValueError("wall id must be non-empty")
        if self.thickness <= 0:
            raise ValueError("wall thickness must be positive")
        if not 0.0 <= self.face_opacity <= 1.0:
            raise ValueError("wall face_opacity must be in the [0, 1] range")
        if not 0.0 <= self.top_face_opacity <= 1.0:
            raise ValueError("wall top_face_opacity must be in the [0, 1] range")
        if self.edge_radius <= 0:
            raise ValueError("wall edge_radius must be positive")
        if self.left == self.right:
            raise ValueError("wall left and right points must be different")
        if self.z_min >= self.z_max:
            raise ValueError("wall z_min must be smaller than z_max")
        return self


class WallOverlayParams(BaseModel):
    """Reusable validated wall overlay list."""

    model_config = ConfigDict(extra="forbid")

    walls: list[WallOverlaySpec] = Field(default_factory=list)


def validate_wall_overlays(raw_walls: list[dict[str, Any]] | None) -> list[WallOverlaySpec]:
    """Validate raw tool-call wall specs."""

    if raw_walls is None:
        return []
    return WallOverlayParams(walls=raw_walls).walls


def _hex_to_rgb01(color: str) -> tuple[float, float, float]:
    value = color.strip()
    if value.startswith("#"):
        value = value[1:]
    if len(value) != 6:
        raise ValueError(f"wall color must be a #RRGGBB hex string: {color!r}")
    return tuple(int(value[index : index + 2], 16) / 255.0 for index in (0, 2, 4))


def _color_for_wall(wall: WallOverlaySpec, index: int) -> str:
    return wall.color or DEFAULT_WALL_COLORS[index % len(DEFAULT_WALL_COLORS)]


def resolve_wall_box(
    wall: WallOverlaySpec,
    bounds: dict[str, list[float]],
    *,
    color: str,
) -> dict[str, Any]:
    """Resolve a wall segment to explicit prism vertices and metadata."""

    wall_z_min = float(wall.z_min)
    wall_z_max = float(wall.z_max)
    left = np.array(wall.left, dtype=float)
    right = np.array(wall.right, dtype=float)
    direction = right - left
    length = float(np.linalg.norm(direction))
    if length <= 1e-9:
        raise ValueError(f"wall {wall.id!r} has zero length")
    unit = direction / length
    normal = np.array([-unit[1], unit[0]], dtype=float)
    half = float(wall.thickness) / 2.0
    p0 = left + normal * half
    p1 = right + normal * half
    p2 = right - normal * half
    p3 = left - normal * half
    footprint = [p0.tolist(), p1.tolist(), p2.tolist(), p3.tolist()]
    vertices = np.array(
        [
            [p0[0], p0[1], wall_z_min],
            [p1[0], p1[1], wall_z_min],
            [p2[0], p2[1], wall_z_min],
            [p3[0], p3[1], wall_z_min],
            [p0[0], p0[1], wall_z_max],
            [p1[0], p1[1], wall_z_max],
            [p2[0], p2[1], wall_z_max],
            [p3[0], p3[1], wall_z_max],
        ],
        dtype=float,
    )
    center_xy = (left + right) / 2.0
    center = (float(center_xy[0]), float(center_xy[1]), (wall_z_min + wall_z_max) / 2.0)

    return {
        "id": wall.id,
        "label": wall.label or wall.id,
        "left": [float(value) for value in left],
        "right": [float(value) for value in right],
        "z_min": wall_z_min,
        "z_max": wall_z_max,
        "length": length,
        "vertices": vertices.tolist(),
        "center": [float(value) for value in center],
        "footprint": footprint,
        "color": color,
        "face_opacity": 0.0,
        "top_face_opacity": 0.0,
        "edge_radius": float(wall.edge_radius),
        "proposal_id": wall.proposal_id,
        "segment_id": wall.segment_id,
    }


def _box_mesh(vertices: np.ndarray) -> pv.PolyData:
    faces = np.array(
        [
            4,
            0,
            1,
            2,
            3,
            4,
            4,
            5,
            6,
            7,
            4,
            0,
            1,
            5,
            4,
            4,
            1,
            2,
            6,
            5,
            4,
            2,
            3,
            7,
            6,
            4,
            3,
            0,
            4,
            7,
        ],
        dtype=np.int64,
    )
    return pv.PolyData(vertices, faces=faces)


def _box_edge_polydata(vertices: np.ndarray) -> pv.PolyData:
    edges = (
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    )
    lines: list[int] = []
    for start, end in edges:
        lines.extend([2, start, end])
    return pv.PolyData(vertices, lines=np.array(lines, dtype=np.int64))


def _box_top_face(vertices: np.ndarray) -> pv.PolyData:
    points = vertices[[4, 5, 6, 7]]
    faces = np.array([4, 0, 1, 2, 3], dtype=np.int64)
    return pv.PolyData(points, faces=faces)


def add_wall_overlays_to_plotter(
    plotter: pv.Plotter,
    wall_overlays: list[WallOverlaySpec],
    bounds: dict[str, list[float]],
) -> list[dict[str, Any]]:
    """Add wireframe wall boxes and labels to a PyVista plotter."""

    metadata: list[dict[str, Any]] = []
    for index, wall in enumerate(wall_overlays):
        color = _color_for_wall(wall, index)
        resolved = resolve_wall_box(wall, bounds, color=color)
        vertices = np.array(resolved["vertices"], dtype=float)
        rgb = _hex_to_rgb01(color)
        edge_mesh = _box_edge_polydata(vertices).tube(radius=float(wall.edge_radius), n_sides=12)
        plotter.add_mesh(edge_mesh, color=rgb, opacity=1.0, lighting=False)
        plotter.add_point_labels(
            np.array([resolved["center"]]),
            [resolved["label"]],
            font_size=42,
            text_color=color,
            point_color="white",
            point_size=12,
            shape="rounded_rect",
            fill_shape=True,
            shape_color="white",
            always_visible=True,
        )
        metadata.append(resolved)
    return metadata
