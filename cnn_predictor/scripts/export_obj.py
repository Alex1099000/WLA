"""Export point cloud + layout walls to .obj files."""
import os
import numpy as np

from scripts.evaluate import endpoints_match


WALL_HEIGHT = 3.0  # default wall height for visualization in meters


def write_point_cloud_obj(path, xyz, rgb=None, point_group_size=1024):
    """Write a point cloud OBJ with colors and explicit point primitives."""
    if point_group_size < 1:
        raise ValueError("point_group_size must be positive")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"# Point cloud: {len(xyz)} vertices\n")
        for i in range(len(xyz)):
            if rgb is not None:
                r, g, b = rgb[i]
                f.write(f"v {xyz[i,0]:.6f} {xyz[i,1]:.6f} {xyz[i,2]:.6f} {r:.4f} {g:.4f} {b:.4f}\n")
            else:
                f.write(f"v {xyz[i,0]:.6f} {xyz[i,1]:.6f} {xyz[i,2]:.6f}\n")
        for first in range(1, len(xyz) + 1, point_group_size):
            last = min(first + point_group_size, len(xyz) + 1)
            f.write("p " + " ".join(str(index) for index in range(first, last)) + "\n")


def walls_to_quads(walls_world, z_floor=0.0, wall_height=WALL_HEIGHT):
    """Convert 2D wall segments (N, 2, 2) in world coords to 3D quad vertices and faces.

    Each wall becomes a vertical quad with 4 vertices and 2 triangular faces.
    Returns vertices (M, 3) and faces (F, 3) as 0-indexed arrays.
    """
    verts = []
    faces = []
    for wall in walls_world:
        x1, y1 = wall[0]
        x2, y2 = wall[1]
        z_top = z_floor + wall_height

        base_idx = len(verts)
        verts.append([x1, y1, z_floor])
        verts.append([x2, y2, z_floor])
        verts.append([x2, y2, z_top])
        verts.append([x1, y1, z_top])

        faces.append([base_idx, base_idx + 1, base_idx + 2])
        faces.append([base_idx, base_idx + 2, base_idx + 3])

    return np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int64)


def match_predicted_flags(gt_walls, pred_walls, match_threshold):
    """Greedy one-to-one matching using the same endpoint-threshold rule as evaluation."""
    matched_flags = [False] * len(pred_walls)
    if len(gt_walls) == 0 or len(pred_walls) == 0:
        return matched_flags

    gt_matched = [False] * len(gt_walls)
    for i, pred in enumerate(pred_walls):
        for j, gt in enumerate(gt_walls):
            if gt_matched[j]:
                continue
            if endpoints_match(pred, gt, match_threshold):
                gt_matched[j] = True
                matched_flags[i] = True
                break
    return matched_flags


def write_scene_walls_obj(path, xyz, rgb, walls_world, wall_colors, z_floor=0.0, wall_height=WALL_HEIGHT):
    """Write a single OBJ with point cloud + colored wall quads.

    Args:
        path: output OBJ path
        xyz, rgb: point cloud
        walls_world: (N, 2, 2) wall endpoints in world coords
        wall_colors: list of RGB tuples, one per wall
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w") as f:
        f.write(f"# Point cloud: {len(xyz)} vertices\n")
        for i in range(len(xyz)):
            if rgb is not None and len(rgb) == len(xyz):
                r, g, b = rgb[i]
            else:
                r = g = b = 0.5
            f.write(f"v {xyz[i,0]:.6f} {xyz[i,1]:.6f} {xyz[i,2]:.6f} {r:.4f} {g:.4f} {b:.4f}\n")

        offset = len(xyz)
        for wall, color in zip(walls_world, wall_colors):
            wall_verts, wall_faces = walls_to_quads(np.asarray([wall]), z_floor, wall_height)
            for v in wall_verts:
                f.write(
                    f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} "
                    f"{color[0]:.4f} {color[1]:.4f} {color[2]:.4f}\n"
                )
            for face in wall_faces:
                f.write(f"f {face[0]+1+offset} {face[1]+1+offset} {face[2]+1+offset}\n")
            offset += len(wall_verts)


def write_colored_walls_obj(
    path,
    walls_world,
    wall_colors,
    z_floor=0.0,
    wall_height=WALL_HEIGHT,
):
    """Write only colored wall quads, without duplicating a point cloud."""
    if len(walls_world) != len(wall_colors):
        raise ValueError("wall_colors must contain one color per wall")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"# Walls: {len(walls_world)} quads\n")
        offset = 0
        for wall, color in zip(walls_world, wall_colors):
            wall_verts, wall_faces = walls_to_quads(
                np.asarray([wall]), z_floor, wall_height
            )
            for vertex in wall_verts:
                f.write(
                    f"v {vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f} "
                    f"{color[0]:.4f} {color[1]:.4f} {color[2]:.4f}\n"
                )
            for face in wall_faces:
                f.write(
                    f"f {face[0] + 1 + offset} {face[1] + 1 + offset} "
                    f"{face[2] + 1 + offset}\n"
                )
            offset += len(wall_verts)


def write_colored_quads_obj(path, quads, wall_colors):
    """Write actual 3D wall quads in TUN3D vertex order.

    Quad vertices are expected as ``a_floor, b_floor, a_ceil, b_ceil``.
    """
    quads = np.asarray(quads, dtype=np.float64).reshape(-1, 4, 3)
    if len(quads) != len(wall_colors):
        raise ValueError("wall_colors must contain one color per quad")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"# Walls: {len(quads)} quads\n")
        for quad_index, (quad, color) in enumerate(zip(quads, wall_colors)):
            for vertex in quad:
                f.write(
                    f"v {vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f} "
                    f"{color[0]:.4f} {color[1]:.4f} {color[2]:.4f}\n"
                )
            offset = 4 * quad_index
            f.write(f"f {offset + 1} {offset + 2} {offset + 4}\n")
            f.write(f"f {offset + 1} {offset + 4} {offset + 3}\n")


def write_gt_and_pred_objs(
    gt_path,
    pred_path,
    xyz,
    rgb,
    gt_walls,
    pred_walls,
    match_threshold,
    z_floor=0.0,
    wall_height=WALL_HEIGHT,
    points_path=None,
    gt_quads=None,
    pred_quads=None,
):
    """Write OBJ files for GT walls and predicted walls.

    - GT walls are green.
    - Predicted matched walls are blue.
    - Predicted unmatched walls are red.
    - When ``points_path`` is set, the point cloud and both wall sets are
      written to three independent OBJ files. If actual 3D quads are supplied,
      their Z coordinates are preserved. Otherwise 2D walls are extruded.
    - Without ``points_path``, the legacy combined point-cloud-plus-walls files
      are produced.
    """
    if (gt_quads is None) != (pred_quads is None):
        raise ValueError("gt_quads and pred_quads must be provided together")
    gt_colors = [(0.0, 0.8, 0.0)] * len(gt_walls)
    pred_flags = match_predicted_flags(gt_walls, pred_walls, match_threshold)
    pred_colors = [
        (0.0, 0.0, 0.8) if is_matched else (0.8, 0.0, 0.0)
        for is_matched in pred_flags
    ]
    if points_path is not None:
        write_point_cloud_obj(points_path, xyz, rgb)
        if gt_quads is not None:
            write_colored_quads_obj(gt_path, gt_quads, gt_colors)
            write_colored_quads_obj(pred_path, pred_quads, pred_colors)
            return
        write_colored_walls_obj(
            gt_path,
            gt_walls,
            gt_colors,
            z_floor=z_floor,
            wall_height=wall_height,
        )
        write_colored_walls_obj(
            pred_path,
            pred_walls,
            pred_colors,
            z_floor=z_floor,
            wall_height=wall_height,
        )
        return
    write_scene_walls_obj(gt_path, xyz, rgb, gt_walls, gt_colors, z_floor=z_floor, wall_height=wall_height)
    write_scene_walls_obj(pred_path, xyz, rgb, pred_walls, pred_colors, z_floor=z_floor, wall_height=wall_height)


def load_point_cloud(scene_name, points_dir, axis_align_matrix):
    """Load and axis-align a ScanNet point cloud from .bin file.

    Returns xyz (N, 3) and rgb (N, 3) normalized to [0, 1].
    """
    bin_path = os.path.join(points_dir, scene_name + ".bin")
    pts = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 6)
    xyz = pts[:, :3]
    rgb = pts[:, 3:6]

    if rgb.max() > 1.0:
        rgb = rgb / 255.0

    n = xyz.shape[0]
    pts_h = np.hstack([xyz, np.ones((n, 1), dtype=xyz.dtype)])
    aligned = pts_h @ axis_align_matrix.T
    xyz = aligned[:, :3]

    return xyz, rgb
