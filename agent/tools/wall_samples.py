"""Collect vertical wall-like samples from a triangle mesh or a point cloud."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pyvista as pv

from tools.rendering import POINT_CLOUD_SPLAT_RADIUS_M, _looks_like_point_cloud
from tools.wall_geometry import cell_faces, polygon_area, polygon_normal

POINT_CLOUD_SAMPLE_AREA_M2 = float(np.pi * POINT_CLOUD_SPLAT_RADIUS_M**2)
POINT_NORMAL_RADIUS_M = 0.08
POINT_NORMAL_MAX_NN = 30


@dataclass(frozen=True)
class WallLikeSamples:
    xyz: np.ndarray
    normals: np.ndarray
    weights: np.ndarray
    geometry_kind: str

    @property
    def n_samples(self) -> int:
        return int(len(self.xyz))


def collect_wall_like_samples(
    mesh: pv.DataSet,
    *,
    normal_z_max_abs: float,
    z_min: float | None = None,
    z_max: float | None = None,
) -> WallLikeSamples:
    """Return vertical samples: mesh face centroids or wall-like points.

    Mesh weights are triangle areas. Point-cloud weights are one 2 cm surfel
    area per point, so later histograms and support scores stay in m^2.
    """

    if _looks_like_point_cloud(mesh):
        return _point_cloud_wall_like_samples(
            mesh,
            normal_z_max_abs=normal_z_max_abs,
            z_min=z_min,
            z_max=z_max,
        )
    return _mesh_face_wall_like_samples(
        mesh,
        normal_z_max_abs=normal_z_max_abs,
        z_min=z_min,
        z_max=z_max,
    )


def _in_z_range(z_values: np.ndarray, z_min: float | None, z_max: float | None) -> np.ndarray:
    keep = np.ones(len(z_values), dtype=bool)
    if z_min is not None:
        keep &= z_values > float(z_min)
    if z_max is not None:
        keep &= z_values < float(z_max)
    return keep


def _mesh_face_wall_like_samples(
    mesh: pv.DataSet,
    *,
    normal_z_max_abs: float,
    z_min: float | None,
    z_max: float | None,
) -> WallLikeSamples:
    poly = mesh.extract_surface(algorithm="dataset_surface").triangulate()
    points = np.asarray(poly.points)
    xyz: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    weights: list[float] = []
    for face in cell_faces(poly):
        face_points = points[face]
        if len(face_points) < 3:
            continue
        normal = polygon_normal(face_points)
        if abs(float(normal[2])) >= normal_z_max_abs:
            continue
        centroid = face_points.mean(axis=0)
        if z_min is not None and float(centroid[2]) <= float(z_min):
            continue
        if z_max is not None and float(centroid[2]) >= float(z_max):
            continue
        area = polygon_area(face_points)
        if area <= 0.0:
            continue
        xyz.append(np.asarray(centroid, dtype=float))
        normals.append(np.asarray(normal, dtype=float))
        weights.append(float(area))
    return WallLikeSamples(
        xyz=_stack_or_empty(xyz),
        normals=_stack_or_empty(normals),
        weights=np.asarray(weights, dtype=float),
        geometry_kind="mesh_faces",
    )


def _point_cloud_wall_like_samples(
    mesh: pv.DataSet,
    *,
    normal_z_max_abs: float,
    z_min: float | None,
    z_max: float | None,
) -> WallLikeSamples:
    points = np.asarray(mesh.points, dtype=float)
    if points.size == 0:
        return WallLikeSamples(
            xyz=np.zeros((0, 3), dtype=float),
            normals=np.zeros((0, 3), dtype=float),
            weights=np.zeros(0, dtype=float),
            geometry_kind="point_cloud",
        )
    keep = _in_z_range(points[:, 2], z_min, z_max)
    subset = points[keep]
    if len(subset) == 0:
        return WallLikeSamples(
            xyz=np.zeros((0, 3), dtype=float),
            normals=np.zeros((0, 3), dtype=float),
            weights=np.zeros(0, dtype=float),
            geometry_kind="point_cloud",
        )
    normals = _estimate_point_normals(subset)
    vertical = np.abs(normals[:, 2]) < float(normal_z_max_abs)
    xyz = subset[vertical]
    chosen = normals[vertical]
    return WallLikeSamples(
        xyz=np.ascontiguousarray(xyz, dtype=float),
        normals=np.ascontiguousarray(chosen, dtype=float),
        weights=np.full(len(xyz), POINT_CLOUD_SAMPLE_AREA_M2, dtype=float),
        geometry_kind="point_cloud",
    )


def _estimate_point_normals(points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return np.zeros((0, 3), dtype=float)
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError(
            "open3d is required to estimate normals on point-cloud scenes"
        ) from exc

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.ascontiguousarray(points, dtype=np.float64))
    cloud.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=POINT_NORMAL_RADIUS_M,
            max_nn=POINT_NORMAL_MAX_NN,
        )
    )
    normals = np.asarray(cloud.normals, dtype=float)
    if normals.shape != points.shape:
        raise RuntimeError("open3d returned a normal array that does not match the point cloud")
    missing = np.linalg.norm(normals, axis=1) <= 1e-12
    if np.any(missing):
        normals = normals.copy()
        normals[missing] = np.array([0.0, 0.0, 1.0])
    return normals


def _stack_or_empty(rows: list[np.ndarray]) -> np.ndarray:
    if not rows:
        return np.zeros((0, 3), dtype=float)
    return np.ascontiguousarray(np.stack(rows, axis=0), dtype=float)


def sample_summary(samples: WallLikeSamples) -> dict[str, Any]:
    return {
        "geometry_kind": samples.geometry_kind,
        "n_wall_like_samples": samples.n_samples,
        "sample_weight": "triangle_area" if samples.geometry_kind == "mesh_faces" else "point_surfel_area",
    }
