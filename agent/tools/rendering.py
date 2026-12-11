"""Rendering helpers for mesh-based layout tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyvista as pv

from tools.wall_overlays import WallOverlaySpec, add_wall_overlays_to_plotter

DEFAULT_RENDER_IMAGE_SIZE = (2048, 2048)
DEFAULT_RENDER_PADDING_RATIO = 0.06
CEILING_REMOVAL_MARGIN_M = 0.20
POINT_CLOUD_SPLAT_RADIUS_M = 0.02


def _resolve_file_path(path: str | Path, *, label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    if not resolved.is_file():
        raise ValueError(f"{label} is not a file: {resolved}")
    return resolved


def _as_rgb(color: list[float] | tuple[float, float, float]) -> tuple[float, float, float]:
    if len(color) != 3:
        raise ValueError("color must contain exactly three RGB values")
    rgb = tuple(float(channel) for channel in color)
    if any(channel < 0.0 or channel > 1.0 for channel in rgb):
        raise ValueError("color channels must be in the [0, 1] range")
    return rgb


def _mesh_bounds(mesh: pv.DataSet) -> dict[str, list[float]]:
    xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds
    return {
        "min": [float(xmin), float(ymin), float(zmin)],
        "max": [float(xmax), float(ymax), float(zmax)],
        "extent": [float(xmax - xmin), float(ymax - ymin), float(zmax - zmin)],
        "center": [
            float((xmin + xmax) / 2.0),
            float((ymin + ymax) / 2.0),
            float((zmin + zmax) / 2.0),
        ],
    }


def _read_mesh(path: str | Path) -> tuple[Path, pv.DataSet]:
    source_path = _resolve_file_path(path, label="Mesh file")
    mesh = pv.read(source_path)
    if mesh.n_points <= 0:
        raise ValueError(f"No points found in mesh: {source_path}")
    return source_path, mesh


def _looks_like_point_cloud(mesh: pv.DataSet) -> bool:
    """True when the dataset has vertices but no polygonal faces.

    After ceiling removal ``extract_points`` returns UnstructuredGrid, which has
    no ``n_faces``. Mesh triangles stay as VTK_TRIANGLE (5); vertex-only clouds
    stay as VTK_VERTEX (1).
    """

    if mesh.n_points <= 0:
        return False
    n_faces = getattr(mesh, "n_faces", None)
    if n_faces is not None and int(n_faces) > 0:
        return False
    celltypes = getattr(mesh, "celltypes", None)
    if celltypes is not None and len(celltypes) > 0:
        return int(np.max(np.asarray(celltypes))) < 5
    return True


def _point_cloud_polydata(mesh: pv.DataSet) -> pv.PolyData:
    """Ceiling filters return UnstructuredGrid; Gaussian/sphere mappers want PolyData."""

    if isinstance(mesh, pv.PolyData) and _looks_like_point_cloud(mesh):
        return mesh
    poly = pv.PolyData(np.ascontiguousarray(mesh.points, dtype=np.float32))
    skip = {"vtkOriginalPointIds", "vtkOriginalCellIds", "vtkGhostType"}
    for name in mesh.point_data.keys():
        if name in skip:
            continue
        poly.point_data[name] = np.asarray(mesh.point_data[name])
    return poly


def _add_metric_point_surfels(
    plotter: pv.Plotter,
    mesh: pv.DataSet,
    *,
    radius: float,
    rgb_name: str | None,
    mesh_color: tuple[float, float, float] | None,
) -> Any:
    """Draw each point as a world-space sphere. vtkPointGaussianMapper is blank offscreen here."""

    poly = _point_cloud_polydata(mesh)
    color_kwargs: dict[str, Any] = {"lighting": False, "show_edges": False}
    if mesh_color is None and rgb_name is not None:
        color_kwargs.update({"scalars": rgb_name, "rgb": True})
    else:
        color_kwargs["color"] = _as_rgb(mesh_color or (0.78, 0.78, 0.78))

    try:
        from vtkmodules.vtkRenderingOpenGL2 import vtkOpenGLSphereMapper

        actor = plotter.add_mesh(poly, style="points", **color_kwargs)
        mapper = vtkOpenGLSphereMapper()
        mapper.SetInputData(poly)
        if not hasattr(mapper, "SetRadius"):
            raise AttributeError("vtkOpenGLSphereMapper has no SetRadius")
        mapper.SetRadius(float(radius))
        if rgb_name is not None and mesh_color is None:
            mapper.SetScalarVisibility(True)
            mapper.SetColorModeToDirectScalars()
            mapper.SetScalarModeToUsePointFieldData()
            mapper.SelectColorArray(rgb_name)
        actor.SetMapper(mapper)
        return actor
    except Exception:
        geom = pv.Sphere(radius=float(radius), theta_resolution=6, phi_resolution=6)
        glyphs = poly.glyph(geom=geom, scale=False, orient=False)
        return plotter.add_mesh(glyphs, **color_kwargs)


def _find_rgb_array(mesh: pv.DataSet) -> str | None:
    preferred_names = ("RGB", "RGBA", "rgb", "rgba", "colors", "Colors")
    for name in preferred_names:
        if name in mesh.point_data:
            values = np.asarray(mesh.point_data[name])
            if values.ndim == 2 and values.shape[1] in (3, 4):
                return name

    for name in mesh.point_data.keys():
        values = np.asarray(mesh.point_data[name])
        if values.ndim == 2 and values.shape[1] in (3, 4) and values.dtype == np.uint8:
            return name

    return None


def detect_ceiling(
    mesh: pv.DataSet,
    *,
    z_quantile: float = 0.97,
    min_xy_coverage: float = 0.2,
) -> dict[str, Any]:
    """Detect whether the upper z band likely contains a top-down occluding ceiling."""

    if not 0.0 < z_quantile < 1.0:
        raise ValueError("z_quantile must be in the (0, 1) range")
    if not 0.0 <= min_xy_coverage <= 1.0:
        raise ValueError("min_xy_coverage must be in the [0, 1] range")
    if mesh.n_points <= 0:
        raise ValueError("mesh must contain at least one point")

    points = np.asarray(mesh.points)
    z_quantile_value = float(np.quantile(points[:, 2], z_quantile))
    z_threshold = z_quantile_value - CEILING_REMOVAL_MARGIN_M
    upper_points = points[points[:, 2] >= z_quantile_value]
    bounds = _mesh_bounds(mesh)
    footprint_area = max(bounds["extent"][0] * bounds["extent"][1], 1e-9)

    upper_xy_coverage = 0.0
    if len(upper_points) > 0:
        upper_extent_x = float(upper_points[:, 0].max() - upper_points[:, 0].min())
        upper_extent_y = float(upper_points[:, 1].max() - upper_points[:, 1].min())
        upper_xy_coverage = float((upper_extent_x * upper_extent_y) / footprint_area)

    has_ceiling = upper_xy_coverage >= min_xy_coverage
    return {
        "has_ceiling": bool(has_ceiling),
        "z_quantile": float(z_quantile),
        "z_quantile_value": z_quantile_value,
        "removal_margin_m": CEILING_REMOVAL_MARGIN_M,
        "z_threshold": z_threshold,
        "min_xy_coverage": float(min_xy_coverage),
        "upper_point_count": int(len(upper_points)),
        "upper_point_fraction": float(len(upper_points) / mesh.n_points),
        "upper_xy_bbox_coverage": upper_xy_coverage,
    }


def remove_ceiling_if_present(
    mesh: pv.DataSet,
    *,
    z_quantile: float = 0.97,
    min_xy_coverage: float = 0.2,
) -> tuple[pv.DataSet, dict[str, Any]]:
    """Remove top-band points/cells when ceiling detection fires."""

    ceiling = detect_ceiling(
        mesh,
        z_quantile=z_quantile,
        min_xy_coverage=min_xy_coverage,
    )
    ceiling["removed"] = False
    ceiling["original_point_count"] = int(mesh.n_points)
    ceiling["original_cell_count"] = int(mesh.n_cells)

    if not ceiling["has_ceiling"]:
        ceiling["remaining_point_count"] = int(mesh.n_points)
        ceiling["remaining_cell_count"] = int(mesh.n_cells)
        return mesh, ceiling

    points = np.asarray(mesh.points)
    keep_points = points[:, 2] <= ceiling["z_threshold"]
    filtered = mesh.extract_points(keep_points, adjacent_cells=False, include_cells=True)
    if filtered.n_points <= 0:
        raise ValueError("ceiling removal removed all mesh points")

    ceiling["removed"] = True
    ceiling["remaining_point_count"] = int(filtered.n_points)
    ceiling["remaining_cell_count"] = int(filtered.n_cells)
    return filtered, ceiling


def _render_mesh_dataset_view(
    mesh: pv.DataSet,
    source_path: Path,
    output_path: str | Path,
    *,
    camera_position: tuple[float, float, float],
    camera_target: tuple[float, float, float],
    camera_up: tuple[float, float, float],
    image_size: tuple[int, int] = DEFAULT_RENDER_IMAGE_SIZE,
    parallel_projection: bool = True,
    parallel_scale: float | None = None,
    view_angle_degrees: float | None = None,
    background: tuple[float, float, float] = (1.0, 1.0, 1.0),
    mesh_color: tuple[float, float, float] | None = None,
    show_edges: bool = False,
    wall_overlays: list[WallOverlaySpec] | None = None,
    ceiling_filter: dict[str, Any] | None = None,
    point_splat_radius: float | None = None,
) -> dict[str, Any]:
    target_path = Path(output_path).expanduser().resolve()
    target_path.parent.mkdir(parents=True, exist_ok=True)

    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("image_size values must be positive")
    if parallel_scale is not None and parallel_scale <= 0:
        raise ValueError("parallel_scale must be positive")

    plotter = pv.Plotter(off_screen=True, window_size=(int(width), int(height)))
    plotter.set_background(_as_rgb(background))
    rgb_array = _find_rgb_array(mesh)
    mesh_kwargs: dict[str, Any] = {
        "show_edges": show_edges,
        "edge_color": "black",
        "lighting": False,
    }
    if mesh_color is None and rgb_array is not None:
        mesh_kwargs.update({"scalars": rgb_array, "rgb": True})
    else:
        mesh_kwargs["color"] = _as_rgb(mesh_color or (0.78, 0.78, 0.78))
    is_point_cloud = _looks_like_point_cloud(mesh)
    splat_radius = (
        float(point_splat_radius)
        if point_splat_radius is not None
        else POINT_CLOUD_SPLAT_RADIUS_M
    )
    use_metric_splats = is_point_cloud and splat_radius > 0
    if use_metric_splats:
        _add_metric_point_surfels(
            plotter,
            mesh,
            radius=splat_radius,
            rgb_name=rgb_array,
            mesh_color=mesh_color,
        )
    else:
        plotter.add_mesh(mesh, **mesh_kwargs)
    bounds = _mesh_bounds(mesh)
    wall_overlay_metadata = add_wall_overlays_to_plotter(
        plotter,
        wall_overlays or [],
        bounds,
    )
    camera_position_tuple = tuple(float(value) for value in camera_position)
    camera_target_tuple = tuple(float(value) for value in camera_target)
    camera_up_tuple = tuple(float(value) for value in camera_up)
    if parallel_projection:
        plotter.enable_parallel_projection()
        if parallel_scale is not None:
            plotter.camera.parallel_scale = float(parallel_scale)
    else:
        plotter.disable_parallel_projection()
        if view_angle_degrees is not None:
            plotter.camera.view_angle = float(view_angle_degrees)
    # Projection mode changes can move the VTK camera; set the requested pose last.
    plotter.camera_position = (
        camera_position_tuple,
        camera_target_tuple,
        camera_up_tuple,
    )
    plotter.screenshot(str(target_path))
    plotter.close()

    return {
        "mesh_path": str(source_path),
        "output_path": str(target_path),
        "image_size": [int(width), int(height)],
        "camera": {
            "position": [float(value) for value in camera_position],
            "target": [float(value) for value in camera_target],
            "up": [float(value) for value in camera_up],
            "parallel_projection": bool(parallel_projection),
            "parallel_scale": float(parallel_scale) if parallel_scale is not None else None,
            "view_angle_degrees": float(view_angle_degrees)
            if view_angle_degrees is not None
            else None,
        },
        "mesh": {
            "point_count": int(mesh.n_points),
            "cell_count": int(mesh.n_cells),
            "color_array": rgb_array,
            "used_vertex_colors": bool(mesh_color is None and rgb_array is not None),
            "bounds": bounds,
            "is_point_cloud": bool(is_point_cloud),
            "surfel_radius_m": splat_radius if use_metric_splats else None,
        },
        "wall_overlays": wall_overlay_metadata,
        "ceiling_filter": ceiling_filter,
    }


def render_mesh_view(
    mesh_path: str | Path,
    output_path: str | Path,
    *,
    camera_position: tuple[float, float, float],
    camera_target: tuple[float, float, float],
    camera_up: tuple[float, float, float],
    image_size: tuple[int, int] = DEFAULT_RENDER_IMAGE_SIZE,
    parallel_projection: bool = True,
    parallel_scale: float | None = None,
    view_angle_degrees: float | None = None,
    background: tuple[float, float, float] = (1.0, 1.0, 1.0),
    mesh_color: tuple[float, float, float] | None = None,
    show_edges: bool = False,
    wall_overlays: list[WallOverlaySpec] | None = None,
    remove_ceiling: bool = False,
    ceiling_z_quantile: float = 0.97,
    min_ceiling_xy_coverage: float = 0.2,
    point_splat_radius: float | None = None,
) -> dict[str, Any]:
    """Render a mesh from an arbitrary camera and save a screenshot.

    Camera tuples follow PyVista's convention:
    `(position, focal_point, view_up)`.
    """

    source_path, mesh = _read_mesh(mesh_path)
    ceiling_filter = None
    if remove_ceiling:
        mesh, ceiling_filter = remove_ceiling_if_present(
            mesh,
            z_quantile=ceiling_z_quantile,
            min_xy_coverage=min_ceiling_xy_coverage,
        )

    return _render_mesh_dataset_view(
        mesh,
        source_path,
        output_path,
        camera_position=camera_position,
        camera_target=camera_target,
        camera_up=camera_up,
        image_size=image_size,
        parallel_projection=parallel_projection,
        parallel_scale=parallel_scale,
        view_angle_degrees=view_angle_degrees,
        background=background,
        mesh_color=mesh_color,
        show_edges=show_edges,
        wall_overlays=wall_overlays,
        ceiling_filter=ceiling_filter,
        point_splat_radius=point_splat_radius,
    )


def build_topdown_camera_for_region(
    mesh: pv.DataSet,
    bbox_xy: tuple[float, float, float, float],
    *,
    padding_ratio: float = 0.15,
    min_extent: float = 1.0,
    camera_height_multiplier: float = 2.0,
) -> dict[str, Any]:
    """Build a top-down camera framed to an XY crop."""

    if padding_ratio < 0:
        raise ValueError("padding_ratio must be non-negative")
    if min_extent <= 0:
        raise ValueError("min_extent must be positive")
    if camera_height_multiplier <= 0:
        raise ValueError("camera_height_multiplier must be positive")
    if mesh.n_points <= 0:
        raise ValueError("mesh must contain at least one point")

    x_min, y_min, x_max, y_max = bbox_xy
    if x_max <= x_min or y_max <= y_min:
        raise ValueError("bbox_xy must have x_max > x_min and y_max > y_min")

    bounds = _mesh_bounds(mesh)
    center_x = (x_min + x_max) / 2.0
    center_y = (y_min + y_max) / 2.0
    xy_extent = max(x_max - x_min, y_max - y_min, min_extent)
    parallel_scale = max(xy_extent * (1.0 + padding_ratio) / 2.0, 1e-6)
    camera_height = max(bounds["extent"][2], xy_extent) * camera_height_multiplier
    camera_position = (center_x, center_y, bounds["max"][2] + camera_height)
    camera_target = (center_x, center_y, bounds["center"][2])
    return {
        "position": camera_position,
        "target": camera_target,
        "up": (0.0, 1.0, 0.0),
        "parallel_scale": parallel_scale,
        "bounds": bounds,
        "region_bbox_xy": {
            "x_min": float(x_min),
            "y_min": float(y_min),
            "x_max": float(x_max),
            "y_max": float(y_max),
        },
    }


def build_topdown_camera_for_mesh(
    mesh: pv.DataSet,
    *,
    padding_ratio: float = DEFAULT_RENDER_PADDING_RATIO,
    camera_height_multiplier: float = 2.0,
) -> dict[str, Any]:
    """Build a top-down camera looking along negative Z."""

    if padding_ratio < 0:
        raise ValueError("padding_ratio must be non-negative")
    if camera_height_multiplier <= 0:
        raise ValueError("camera_height_multiplier must be positive")

    if mesh.n_points <= 0:
        raise ValueError("mesh must contain at least one point")

    bounds = _mesh_bounds(mesh)
    center = bounds["center"]
    extent = bounds["extent"]
    xy_extent = max(extent[0], extent[1])
    parallel_scale = max(xy_extent * (1.0 + padding_ratio) / 2.0, 1e-6)
    camera_height = max(extent[2], xy_extent) * camera_height_multiplier
    camera_position = (center[0], center[1], bounds["max"][2] + camera_height)
    camera_target = (center[0], center[1], center[2])

    return {
        "position": camera_position,
        "target": camera_target,
        "up": (0.0, 1.0, 0.0),
        "parallel_scale": parallel_scale,
        "bounds": bounds,
    }


def build_topdown_camera(
    mesh_path: str | Path,
    *,
    padding_ratio: float = DEFAULT_RENDER_PADDING_RATIO,
    camera_height_multiplier: float = 2.0,
) -> dict[str, Any]:
    """Build a top-down camera looking along negative Z."""

    _, mesh = _read_mesh(mesh_path)
    return build_topdown_camera_for_mesh(
        mesh,
        padding_ratio=padding_ratio,
        camera_height_multiplier=camera_height_multiplier,
    )


def render_topdown_mesh_view(
    mesh_path: str | Path,
    output_path: str | Path,
    *,
    image_size: tuple[int, int] = DEFAULT_RENDER_IMAGE_SIZE,
    padding_ratio: float = DEFAULT_RENDER_PADDING_RATIO,
    background: tuple[float, float, float] = (1.0, 1.0, 1.0),
    mesh_color: tuple[float, float, float] | None = None,
    show_edges: bool = False,
    wall_overlays: list[WallOverlaySpec] | None = None,
    remove_ceiling: bool = True,
    ceiling_z_quantile: float = 0.97,
    min_ceiling_xy_coverage: float = 0.2,
    point_splat_radius: float | None = None,
) -> dict[str, Any]:
    """Render a top-down orthographic view of an aligned room mesh."""

    source_path, mesh = _read_mesh(mesh_path)
    ceiling_filter = None
    if remove_ceiling:
        mesh, ceiling_filter = remove_ceiling_if_present(
            mesh,
            z_quantile=ceiling_z_quantile,
            min_xy_coverage=min_ceiling_xy_coverage,
        )
    camera = build_topdown_camera_for_mesh(mesh, padding_ratio=padding_ratio)
    return _render_mesh_dataset_view(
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
        point_splat_radius=point_splat_radius,
    )
