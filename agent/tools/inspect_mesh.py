"""Inspect basic geometry statistics for a room mesh or point cloud."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d

from tools.base import (
    BaseDeclarativeTool,
    BaseToolInvocation,
    ToolParamsModel,
    ToolResult,
    make_tool_schema,
    validate_tool_params,
)


class InspectMeshParams(ToolParamsModel):
    """Parameters for inspect_mesh."""

    path: str


def _as_float_list(values: np.ndarray) -> list[float]:
    return [float(value) for value in values.tolist()]


def _load_geometry(path: Path) -> tuple[np.ndarray, int, str]:
    mesh = o3d.io.read_triangle_mesh(str(path), enable_post_processing=False)
    vertices = np.asarray(mesh.vertices)
    triangle_count = len(mesh.triangles)

    if vertices.size > 0 and triangle_count > 0:
        return vertices, triangle_count, "triangle_mesh"

    point_cloud = o3d.io.read_point_cloud(str(path))
    points = np.asarray(point_cloud.points)
    if points.size > 0:
        return points, 0, "point_cloud"

    raise ValueError(f"No vertices or points found in {path}")


def inspect_mesh_file(path: str | Path) -> dict[str, Any]:
    """Return JSON-serializable geometry statistics for a mesh file."""

    mesh_path = Path(path).expanduser().resolve()
    if not mesh_path.exists():
        raise FileNotFoundError(f"Mesh file not found: {mesh_path}")
    if not mesh_path.is_file():
        raise ValueError(f"Mesh path is not a file: {mesh_path}")

    points, triangle_count, geometry_type = _load_geometry(mesh_path)
    bounds_min = points.min(axis=0)
    bounds_max = points.max(axis=0)
    extents = bounds_max - bounds_min
    centroid = points.mean(axis=0)

    z_values = points[:, 2]
    floor_z = float(np.percentile(z_values, 1))
    ceiling_z = float(np.percentile(z_values, 99))

    return {
        "path": str(mesh_path),
        "geometry_type": geometry_type,
        "vertex_count": int(points.shape[0]),
        "triangle_count": int(triangle_count),
        "bounds": {
            "min": _as_float_list(bounds_min),
            "max": _as_float_list(bounds_max),
            "extent": _as_float_list(extents),
            "centroid": _as_float_list(centroid),
        },
        "height_estimate": {
            "floor_z_p01": floor_z,
            "ceiling_z_p99": ceiling_z,
            "height_p01_p99": ceiling_z - floor_z,
        },
        "coordinate_frame_note": (
            "Statistics assume the mesh is already aligned and Z is the vertical axis."
        ),
    }


class InspectMeshInvocation(BaseToolInvocation[InspectMeshParams, dict[str, Any]]):
    """Invocation for inspecting a mesh file."""

    def get_description(self) -> str:
        return f"Inspect mesh geometry at {self.params.path!r}"

    async def execute(self) -> ToolResult:
        try:
            result = await asyncio.to_thread(inspect_mesh_file, self.params.path)
            return ToolResult(output=result)
        except (FileNotFoundError, ValueError) as exc:
            return ToolResult(error=str(exc))
        except Exception as exc:
            return ToolResult(error=f"Error inspecting mesh: {exc}")


class InspectMeshTool(BaseDeclarativeTool):
    """Declarative tool for mesh inspection."""

    def __init__(self) -> None:
        schema = make_tool_schema(
            name="inspect_mesh",
            description=(
                "Read a room mesh or point cloud file and return basic geometry statistics. "
                "Use this before layout extraction to understand scene bounds, scale, "
                "vertex/triangle counts, and approximate floor/ceiling Z values."
            ),
            parameters={
                "path": {
                    "type": "string",
                    "description": "Path to an aligned room scan mesh, usually a .ply file.",
                },
            },
            required=["path"],
        )
        super().__init__("inspect_mesh", schema)

    async def build(self, params: dict[str, Any]) -> InspectMeshInvocation:
        validated = validate_tool_params(InspectMeshParams, params)
        return InspectMeshInvocation(validated)


async def _run_cli(path: str) -> int:
    invocation = await InspectMeshTool().build({"path": path})
    result = await invocation.execute()
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    return 0 if result.is_success() else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect a room mesh file.")
    parser.add_argument("path", help="Path to a mesh or point cloud file, e.g. .ply")
    args = parser.parse_args()
    return asyncio.run(_run_cli(args.path))


if __name__ == "__main__":
    raise SystemExit(main())
