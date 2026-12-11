"""Shared OneFormer3D panoptic loading and top-down overlay helpers."""

from __future__ import annotations

import pickle
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw, ImageFont

from tools.rendering import _mesh_bounds, _read_mesh, render_topdown_mesh_view
from tools.scene_ids import SCANNET_SCENE_ID_PATTERN, extract_scene_id
from tools.wall_overlays import WallOverlaySpec

SCENE_ID_PATTERN = SCANNET_SCENE_ID_PATTERN
CLASS_NAMES = (
    "wall",
    "floor",
    "cabinet",
    "bed",
    "chair",
    "sofa",
    "table",
    "door",
    "window",
    "bookshelf",
    "picture",
    "counter",
    "desk",
    "curtain",
    "refrigerator",
    "showercurtain",
    "toilet",
    "sink",
    "bathtub",
    "otherfurniture",
    "unlabeled",
    "beam",
    "column",
    "board",
    "clutter",
)
CLASS_COLORS = np.asarray(
    [
        (230, 25, 75),
        (170, 170, 170),
        (60, 180, 75),
        (0, 130, 200),
        (245, 130, 48),
        (145, 30, 180),
        (70, 240, 240),
        (240, 50, 230),
        (210, 245, 60),
        (250, 190, 190),
        (0, 128, 128),
        (230, 190, 255),
        (170, 110, 40),
        (255, 250, 200),
        (128, 0, 0),
        (170, 255, 195),
        (128, 128, 0),
        (255, 215, 180),
        (0, 0, 128),
        (128, 128, 128),
        (40, 40, 40),
        (160, 82, 45),
        (90, 60, 30),
        (0, 180, 160),
        (110, 110, 110),
    ],
    dtype=np.uint8,
)
STRUCTURAL_CLASS_IDS = frozenset({0, 1, 20})
OBJECT_CLASS_IDS = tuple(
    class_id for class_id in range(len(CLASS_NAMES)) if class_id not in STRUCTURAL_CLASS_IDS
)
WALL_COLOR_HEX = "#e6194b"
WALL_COLOR_NAME = "red"


@dataclass(frozen=True)
class PanopticScene:
    scene_id: str
    xyz: np.ndarray
    semantic: np.ndarray
    instance: np.ndarray
    alignment: dict[str, Any]
    points_path: Path


@dataclass(frozen=True)
class PanopticInstance:
    instance_id: int
    class_id: int
    class_name: str
    label: str
    point_indices: np.ndarray


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


PREDICTION_FORMAT_VERSION = 1


def resolve_scene_prediction_path(predictions_path: str | Path, scene_id: str) -> Path:
    """Resolve the per-scene prediction pickle for ``scene_id``.

    ``predictions_path`` is normally the ``scene_predictions/`` directory holding
    one small pickle per scene. A direct path to a single ``<scene_id>.pkl`` is
    also accepted so a caller can pin one scene explicitly.
    """

    path = Path(predictions_path).expanduser().resolve()
    if path.is_dir():
        candidate = path / f"{scene_id}.pkl"
        if not candidate.exists():
            raise KeyError(
                f"No predictions for {scene_id}: expected {candidate}. "
                "Generate per-scene pickles in scene_predictions/ first."
            )
        return candidate
    if path.is_file():
        if path.suffix == ".pkl" and path.stem != scene_id:
            raise KeyError(
                f"{path} holds predictions for {path.stem}, not {scene_id}. "
                "Point predictions_path at the scene_predictions/ directory instead."
            )
        return path
    raise FileNotFoundError(
        f"Predictions path does not exist: {path}. "
        "Generate per-scene pickles in scene_predictions/ first."
    )


@lru_cache(maxsize=8)
def _load_scene_record(record_path: str) -> dict[str, Any]:
    path = Path(record_path)
    with path.open("rb") as stream:
        record = pickle.load(stream)
    if not isinstance(record, dict):
        raise ValueError(f"{path} must contain a dict, got {type(record).__name__}")
    version = record.get("format_version")
    if version != PREDICTION_FORMAT_VERSION:
        raise ValueError(
            f"{path} has format_version {version!r}, expected {PREDICTION_FORMAT_VERSION}"
        )
    for key in ("pts_semantic_mask", "pts_instance_mask"):
        if key not in record:
            raise ValueError(f"{path} is missing {key}")
    return record


def load_panoptic_scene(
    *,
    mesh_path: str | Path,
    predictions_path: str | Path,
) -> tuple[Path, pv.DataSet, PanopticScene]:
    """Load a mesh together with its per-point panoptic masks.

    Point coordinates come from the aligned mesh vertices: the masks are
    per-vertex and in mesh vertex order, so the mesh *is* the point cloud
    and no axis-alignment step is needed.
    """

    source_path, mesh = _read_mesh(mesh_path)
    scene_id = extract_scene_id(source_path)
    record_path = resolve_scene_prediction_path(predictions_path, scene_id)
    record = _load_scene_record(str(record_path))

    xyz = np.asarray(mesh.points, dtype=np.float32)
    semantic = _to_numpy(record["pts_semantic_mask"]).astype(np.int16, copy=False)
    instance = _to_numpy(record["pts_instance_mask"]).astype(np.int64, copy=False)
    if semantic.shape != instance.shape or semantic.ndim != 1:
        raise ValueError(
            "Malformed panoptic masks: "
            f"semantic={semantic.shape}, instance={instance.shape}"
        )
    if len(xyz) != len(semantic):
        raise ValueError(
            "Mesh/panoptic length mismatch for "
            f"{scene_id}: mesh_vertices={len(xyz)}, mask_points={len(semantic)}. "
            f"The masks in {record_path.name} were extracted for a different mesh."
        )

    alignment = {
        "selected_frame": "mesh-vertices",
        "source": "aligned mesh vertices (masks are per-vertex, in mesh order)",
        "num_points": int(len(xyz)),
        "predictions_file": str(record_path),
    }
    return source_path, mesh, PanopticScene(
        scene_id=scene_id,
        xyz=xyz,
        semantic=semantic,
        instance=instance,
        alignment=alignment,
        points_path=source_path,
    )


def panoptic_object_instances(scene: PanopticScene) -> list[PanopticInstance]:
    counters: defaultdict[str, int] = defaultdict(int)
    instances: list[PanopticInstance] = []
    for instance_id in np.unique(scene.instance):
        if int(instance_id) < 0:
            continue
        instance_mask = scene.instance == instance_id
        class_values = scene.semantic[instance_mask]
        if class_values.size == 0:
            continue
        valid_values = class_values[(class_values >= 0) & (class_values < len(CLASS_NAMES))]
        if valid_values.size == 0:
            continue
        class_id = int(np.bincount(valid_values).argmax())
        if class_id in STRUCTURAL_CLASS_IDS:
            continue
        class_name = CLASS_NAMES[class_id]
        class_index = counters[class_name]
        counters[class_name] += 1
        indices = np.flatnonzero(instance_mask & (scene.semantic == class_id))
        if len(indices) == 0:
            continue
        instances.append(
            PanopticInstance(
                instance_id=int(instance_id),
                class_id=class_id,
                class_name=class_name,
                label=f"{class_name}_{class_index}",
                point_indices=indices,
            )
        )
    return instances


def render_topdown_base(
    *,
    mesh_path: str | Path,
    output_path: str | Path,
    width: int,
    height: int,
    padding_ratio: float,
    remove_ceiling: bool,
    ceiling_z_quantile: float,
    min_ceiling_xy_coverage: float,
    wall_overlays: list[WallOverlaySpec],
) -> dict[str, Any]:
    return render_topdown_mesh_view(
        mesh_path,
        output_path,
        image_size=(width, height),
        padding_ratio=padding_ratio,
        wall_overlays=wall_overlays,
        remove_ceiling=remove_ceiling,
        ceiling_z_quantile=ceiling_z_quantile,
        min_ceiling_xy_coverage=min_ceiling_xy_coverage,
    )


def image_world_bounds(render_result: dict[str, Any]) -> dict[str, float]:
    width, height = (int(value) for value in render_result["image_size"])
    center = render_result["mesh"]["bounds"]["center"]
    y_half = float(render_result["camera"]["parallel_scale"])
    x_half = y_half * width / height
    return {
        "x_min": float(center[0] - x_half),
        "x_max": float(center[0] + x_half),
        "y_min": float(center[1] - y_half),
        "y_max": float(center[1] + y_half),
    }


def world_to_pixel(
    xy: np.ndarray,
    *,
    bounds: dict[str, float],
    width: int,
    height: int,
) -> np.ndarray:
    result = np.empty((len(xy), 2), dtype=np.int32)
    result[:, 0] = np.rint(
        (xy[:, 0] - bounds["x_min"]) / (bounds["x_max"] - bounds["x_min"]) * (width - 1)
    ).astype(np.int32)
    result[:, 1] = np.rint(
        (bounds["y_max"] - xy[:, 1]) / (bounds["y_max"] - bounds["y_min"]) * (height - 1)
    ).astype(np.int32)
    return result


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def draw_label(
    draw: ImageDraw.ImageDraw,
    *,
    pixel: tuple[int, int],
    text: str,
    color: tuple[int, int, int],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    image_size: tuple[int, int],
) -> None:
    box = draw.textbbox((0, 0), text, font=font)
    text_width = box[2] - box[0]
    text_height = box[3] - box[1]
    pad = max(3, text_height // 5)
    x = min(max(pixel[0] + 5, 0), max(0, image_size[0] - text_width - 2 * pad))
    y = min(max(pixel[1] - text_height - 2 * pad, 0), max(0, image_size[1] - text_height - 2 * pad))
    draw.rounded_rectangle(
        (x, y, x + text_width + 2 * pad, y + text_height + 2 * pad),
        radius=pad,
        fill=(255, 255, 255, 235),
        outline=(*color, 255),
        width=max(1, pad // 2),
    )
    draw.text((x + pad, y + pad), text, fill=(*color, 255), font=font)


def sample_indices(indices: np.ndarray, limit: int) -> np.ndarray:
    if len(indices) <= limit:
        return indices
    positions = np.linspace(0, len(indices) - 1, limit, dtype=np.int64)
    return indices[positions]


def segment_intersects_bbox(
    wall: WallOverlaySpec,
    *,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> bool:
    """Return whether a 2D wall segment intersects an axis-aligned box."""

    x0, y0 = (float(value) for value in wall.left)
    x1, y1 = (float(value) for value in wall.right)
    dx = x1 - x0
    dy = y1 - y0
    t_min = 0.0
    t_max = 1.0
    for origin, delta, lower, upper in (
        (x0, dx, x_min, x_max),
        (y0, dy, y_min, y_max),
    ):
        if abs(delta) <= 1e-12:
            if origin < lower or origin > upper:
                return False
            continue
        t0 = (lower - origin) / delta
        t1 = (upper - origin) / delta
        if t0 > t1:
            t0, t1 = t1, t0
        t_min = max(t_min, t0)
        t_max = min(t_max, t1)
        if t_min > t_max:
            return False
    return True
