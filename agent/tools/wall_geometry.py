"""Shared mesh-face helpers for wall candidate and support tools."""

from __future__ import annotations

import numpy as np
import pyvista as pv


def cell_faces(poly: pv.PolyData) -> list[np.ndarray]:
    faces = np.asarray(poly.faces)
    result: list[np.ndarray] = []
    cursor = 0
    while cursor < len(faces):
        count = int(faces[cursor])
        cursor += 1
        result.append(faces[cursor : cursor + count])
        cursor += count
    return result


def polygon_area(points: np.ndarray) -> float:
    if len(points) < 3:
        return 0.0
    origin = points[0]
    area = 0.0
    for idx in range(1, len(points) - 1):
        area += float(np.linalg.norm(np.cross(points[idx] - origin, points[idx + 1] - origin)) / 2.0)
    return area


def polygon_normal(points: np.ndarray) -> np.ndarray:
    if len(points) < 3:
        return np.array([0.0, 0.0, 0.0])
    normal = np.zeros(3, dtype=float)
    for idx, point in enumerate(points):
        next_point = points[(idx + 1) % len(points)]
        normal[0] += (point[1] - next_point[1]) * (point[2] + next_point[2])
        normal[1] += (point[2] - next_point[2]) * (point[0] + next_point[0])
        normal[2] += (point[0] - next_point[0]) * (point[1] + next_point[1])
    norm = np.linalg.norm(normal)
    if norm <= 1e-12:
        return normal
    return normal / norm
