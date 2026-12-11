"""Vertical mesh area near a wall segment: a vectorised, cached score_wall_support.

``SceneSupport(mesh_path).ratio(a, b)`` is supporting area / (length * band height), where
supporting area is the area of near-vertical triangles (|n_z| < 0.28, weighted by the XY
strength of the normal, as in tools/wall_scoring.py) whose centroid is inside the z band,
within ``half_width`` of the segment and projects inside it. The ceiling is not removed:
the default band stops well below it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "refine_agent" / "artifacts" / "cache" / "wall_samples"
NORMAL_Z_MAX_ABS = 0.28


def _load_samples(mesh_path: str) -> dict[str, np.ndarray]:
    CACHE.mkdir(parents=True, exist_ok=True)
    cached = CACHE / f"{Path(mesh_path).stem}.npz"
    if cached.is_file():
        return dict(np.load(cached))
    import pyvista as pv

    poly = pv.read(mesh_path).extract_surface().triangulate()
    points = np.asarray(poly.points, dtype=float)
    faces = np.asarray(poly.faces).reshape(-1, 4)[:, 1:]
    tri = points[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    keep = norm > 0
    normal = cross[keep] / norm[keep, None]
    area = 0.5 * norm[keep]
    centroid = tri[keep].mean(axis=1)
    vertical = np.abs(normal[:, 2]) < NORMAL_Z_MAX_ABS
    samples = {
        "xyz": centroid[vertical].astype(np.float32),
        "w": (area[vertical] * np.linalg.norm(normal[vertical, :2], axis=1)).astype(np.float32),
    }
    np.savez(cached, **samples)
    return samples


class SceneSupport:
    def __init__(self, mesh_path: str, z_band: tuple[float, float] = (0.3, 1.8), half_width: float = 0.08):
        samples = _load_samples(mesh_path)
        z = samples["xyz"][:, 2]
        band = (z > z_band[0]) & (z < z_band[1])
        self.xy = samples["xyz"][band, :2].astype(float)
        self.w = samples["w"][band].astype(float)
        self.height = z_band[1] - z_band[0]
        self.half_width = half_width

    def ratio(self, a: list[float], b: list[float], half_width: float | None = None) -> float:
        a_, b_ = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        d = b_ - a_
        length = float(np.linalg.norm(d))
        if length < 1e-6:
            return 0.0
        u = d / length
        rel = self.xy - a_
        along = rel @ u
        perp = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
        hw = self.half_width if half_width is None else half_width
        mask = (along >= 0) & (along <= length) & (perp <= hw)
        return float(self.w[mask].sum() / (length * self.height))
