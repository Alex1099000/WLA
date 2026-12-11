"""ScanNet floorplan dataset with voxelization and F-Clip GT map generation."""
import os
import math
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset


def _normalize_voxel_height(voxel):
    """Normalize voxel Z-quantile channels to [0,1] using robust scene height range.

    Derives z_low (q0.5%) and z_high (q99.5%) from occupied cells only,
    then maps occupied values to [0,1]. Empty cells stay 0.

    Works with both numpy arrays and torch tensors (H, W, K).
    """
    is_torch = isinstance(voxel, torch.Tensor)
    arr = voxel.numpy() if is_torch else voxel

    occupied = np.abs(arr).sum(axis=-1) > 0  # (H, W)
    if not occupied.any():
        return voxel

    z_vals = arr[occupied].ravel()
    z_low = float(np.quantile(z_vals, 0.005))
    z_high = float(np.quantile(z_vals, 0.995))
    denom = max(z_high - z_low, 1e-6)

    result = arr.copy()
    result[occupied] = np.clip((result[occupied] - z_low) / denom, 0.0, 1.0)

    if is_torch:
        return torch.from_numpy(result).float()
    return result


def _build_gt_maps_from_walls(walls_pixel, H, W):
    """Build F-Clip GT maps from wall segments in pixel coords."""
    diag = math.sqrt(H * H + W * W)
    lcmap = np.zeros((H, W), dtype=np.float32)
    lcoff = np.zeros((2, H, W), dtype=np.float32)
    lleng = np.zeros((H, W), dtype=np.float32)
    angle_map = np.zeros((H, W), dtype=np.float32)

    for wall in walls_pixel:
        p1, p2 = wall[0], wall[1]
        cx = 0.5 * (p1[0] + p2[0])
        cy = 0.5 * (p1[1] + p2[1])

        ci = int(round(float(np.clip(cx, 0, H - 1))))
        cj = int(round(float(np.clip(cy, 0, W - 1))))

        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = math.sqrt(dx * dx + dy * dy)
        theta = math.atan2(dy, dx) % math.pi

        lcmap[ci, cj] = 1.0
        lcoff[0, ci, cj] = cx - ci
        lcoff[1, ci, cj] = cy - cj
        lleng[ci, cj] = min(length / diag, 1.0)
        angle_map[ci, cj] = theta / math.pi
    return lcmap, lcoff, lleng, angle_map



def _scene_name_from_item(item):
    return item["lidar_points"]["lidar_path"].split(".")[0]


def _wall_heights_from_quads(walls_3d):
    walls_3d = np.asarray(walls_3d, dtype=np.float64).reshape(-1, 4, 3)
    if walls_3d.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    floor_z = 0.5 * (walls_3d[:, 0, 2] + walls_3d[:, 1, 2])
    ceil_z = 0.5 * (walls_3d[:, 2, 2] + walls_3d[:, 3, 2])
    return np.maximum(ceil_z - floor_z, 0.0).astype(np.float32)


def _build_height_targets_from_walls(walls_pixel, heights, H, W):
    height_target = np.zeros((H, W), dtype=np.float32)
    height_mask = np.zeros((H, W), dtype=np.float32)
    if walls_pixel is None or len(walls_pixel) == 0:
        return height_target, height_mask
    heights = np.asarray(heights, dtype=np.float32).reshape(-1)
    n = min(len(walls_pixel), len(heights))
    for wall, h in zip(walls_pixel[:n], heights[:n]):
        p1, p2 = wall[0], wall[1]
        cx = 0.5 * (p1[0] + p2[0])
        cy = 0.5 * (p1[1] + p2[1])
        ci = int(round(float(np.clip(cx, 0, H - 1))))
        cj = int(round(float(np.clip(cy, 0, W - 1))))
        height_target[ci, cj] = float(h)
        height_mask[ci, cj] = 1.0
    return height_target, height_mask


def _sync_quads_xy_with_lines(walls_3d, walls_2d_world):
    walls_3d = np.asarray(walls_3d, dtype=np.float64).reshape(-1, 4, 3).copy()
    walls_2d_world = np.asarray(walls_2d_world, dtype=np.float64).reshape(-1, 2, 2)
    n = min(walls_3d.shape[0], walls_2d_world.shape[0])
    if n == 0:
        return walls_3d[:0]
    walls_3d = walls_3d[:n]
    walls_3d[:, 0, :2] = walls_2d_world[:n, 0]
    walls_3d[:, 1, :2] = walls_2d_world[:n, 1]
    walls_3d[:, 2, :2] = walls_2d_world[:n, 0]
    walls_3d[:, 3, :2] = walls_2d_world[:n, 1]
    return walls_3d


def _height_quantiles_from_xyz(xyz, n_q_feats):
    n_q_feats = int(n_q_feats)
    if xyz.shape[0] == 0:
        return np.zeros((n_q_feats,), dtype=np.float32)
    if n_q_feats == 1:
        q_values = np.array([0.995], dtype=np.float64)
    else:
        q_values = np.linspace(0.0, 1.0, n_q_feats, dtype=np.float64)
        q_values[0] = 0.005
        q_values[-1] = 0.995
    return np.quantile(xyz[:, 2], q_values).astype(np.float32)


def _apply_adaptive_rescale(xyz, walls, quads, max_room_scale, cfg):
    """Fit a scene into the BEV window using only its point-cloud XY bbox."""
    identity_center = np.zeros(2, dtype=np.float64)
    if cfg is None or not bool(cfg.get("enabled", False)):
        return xyz, walls, quads, 1.0, identity_center
    if xyz.size == 0:
        return xyz, walls, quads, 1.0, identity_center

    # This is intentionally cloud-only: layout must never influence the
    # inference transform.  Preserve scenes that already fit in the absolute
    # BEV window; otherwise recenter, and shrink only if their span is too big.
    xy = np.asarray(xyz[:, :2], dtype=np.float64)
    lower, upper = xy.min(axis=0), xy.max(axis=0)
    limit = float(max_room_scale)
    half = 0.5 * limit
    eps = 1e-6
    center_mode = str(cfg.get("center_mode", "out_of_bounds_bbox"))
    if center_mode == "point_mean_always":
        center = xy.mean(axis=0)
        max_abs = float(np.abs(xy - center).max())
        scale = 1.0
        if max_abs > half + eps:
            fill = min(max(float(cfg.get("target_fill", 0.75)), 0.05), 1.0)
            scale = min(1.0, half * fill / max_abs)
        xyz = np.asarray(xyz, dtype=np.float64).copy()
        xyz[:, :2] = (xyz[:, :2] - center) * scale
        walls = np.asarray(walls, dtype=np.float64).copy()
        walls[..., :2] = (walls[..., :2] - center) * scale
        if quads is not None:
            quads = np.asarray(quads, dtype=np.float64).copy()
            quads[..., :2] = (quads[..., :2] - center) * scale
        return xyz, walls, quads, scale, center
    if center_mode != "out_of_bounds_bbox":
        raise ValueError(
            "adaptive_rescale.center_mode must be "
            "'out_of_bounds_bbox' or 'point_mean_always', "
            f"got {center_mode!r}"
        )
    fits = bool(np.all(lower >= -half - eps) and np.all(upper <= half + eps))
    if fits:
        return xyz, walls, quads, 1.0, identity_center

    span = float((upper - lower).max())
    center = 0.5 * (lower + upper)
    scale = 1.0
    if span > limit + eps:
        fill = min(max(float(cfg.get("target_fill", 0.75)), 0.05), 1.0)
        scale = min(1.0, limit * fill / span)

    xyz = np.asarray(xyz, dtype=np.float64).copy()
    xyz[:, :2] = (xyz[:, :2] - center) * scale
    walls = np.asarray(walls, dtype=np.float64).copy()
    walls[..., :2] = (walls[..., :2] - center) * scale
    if quads is not None:
        quads = np.asarray(quads, dtype=np.float64).copy()
        quads[..., :2] = (quads[..., :2] - center) * scale
    return xyz, walls, quads, scale, center

class RepeatDataset(Dataset):
    """Repeat a dataset N times without duplicating data in memory."""

    def __init__(self, dataset, repeat):
        if repeat < 1:
            raise ValueError(f"repeat must be >= 1, got {repeat}")
        self.dataset = dataset
        self.repeat = int(repeat)

    def __len__(self):
        return len(self.dataset) * self.repeat

    def __getitem__(self, idx):
        base_len = len(self.dataset)
        if base_len == 0:
            raise IndexError("Cannot index into an empty dataset")
        return self.dataset[idx % base_len]


class ScanNetFloorplanDataset(Dataset):
    """On-the-fly dataset: reads .bin point clouds and voxelizes per sample."""

    def __init__(
        self,
        pkl_path,
        points_dir,
        H,
        W,
        K,
        max_room_scale,
        H_hires=512,
        W_hires=512,
        quantile_sample_size=100000,
        augmentation=None,
        adaptive_rescale=None,
        normalize_height=False,
        n_height_quantiles=30,
    ):
        with open(pkl_path, "rb") as f:
            info = pickle.load(f)
        self.data_list = info["data_list"]
        self.points_dir = points_dir
        self.H = H
        self.W = W
        self.K = K
        self.H_hires = int(H_hires)
        self.W_hires = int(W_hires)
        self.max_room_scale = max_room_scale
        self.resolution = max(H, W)
        self.quantile_sample_size = int(quantile_sample_size)
        self.augmentation = augmentation
        self.adaptive_rescale = adaptive_rescale
        self.normalize_height = bool(normalize_height)
        self.n_height_quantiles = int(n_height_quantiles)

        self.valid_indices = [
            i for i, item in enumerate(self.data_list)
            if len(item["layout_verts"]) > 0
        ]
        print(f"Dataset: {len(self.valid_indices)} scenes with walls "
              f"out of {len(self.data_list)} total")

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        item = self.data_list[self.valid_indices[idx]]
        scene_name = item["lidar_points"]["lidar_path"].split(".")[0]
        axis_mat = np.array(item["axis_align_matrix"]).reshape(4, 4)

        pts = np.fromfile(
            os.path.join(self.points_dir, scene_name + ".bin"),
            dtype=np.float32,
        ).reshape(-1, 6)
        xyz = self._axis_align(pts[:, :3], axis_mat)
        xyz = self._sample_xyz(xyz)

        walls_3d = np.array(item["layout_verts"], dtype=np.float64).reshape(-1, 4, 3)
        walls_2d_world = walls_3d[:, :2, :2].copy()
        xyz, walls_2d_world, walls_3d, adaptive_scale, adaptive_center = _apply_adaptive_rescale(
            xyz, walls_2d_world, walls_3d, self.max_room_scale, self.adaptive_rescale
        )
        height_quantiles = _height_quantiles_from_xyz(xyz, self.n_height_quantiles)

        voxel_tensor = self._voxelize(xyz)
        voxel_hires_tensor = self._voxelize_hires(xyz)
        if self.normalize_height:
            voxel_tensor = _normalize_voxel_height(voxel_tensor)
            voxel_hires_tensor = _normalize_voxel_height(voxel_hires_tensor)
        walls_pixel = self._world_to_pixel(walls_2d_world)

        lcmap, lcoff, lleng, angle = self._build_gt_maps(walls_pixel)
        height_target = None
        height_mask = None
        if walls_3d is not None:
            walls_3d = _sync_quads_xy_with_lines(walls_3d, walls_2d_world)
            heights = _wall_heights_from_quads(walls_3d)
            height_target, height_mask = _build_height_targets_from_walls(
                walls_pixel, heights, self.H, self.W
            )

        sample = {
            "voxel": torch.from_numpy(voxel_tensor).float(),
            "voxel_hires": torch.from_numpy(voxel_hires_tensor).float(),
            "lcmap": torch.from_numpy(lcmap).float(),
            "lcoff": torch.from_numpy(lcoff).float(),
            "lleng": torch.from_numpy(lleng).float(),
            "angle": torch.from_numpy(angle).float(),
            "walls_2d": torch.from_numpy(walls_pixel).float(),
            "walls_2d_world": torch.from_numpy(walls_2d_world).float(),
            "height_quantiles": torch.from_numpy(height_quantiles).float(),
            "scene_name": scene_name,
            "adaptive_scale": torch.tensor(adaptive_scale, dtype=torch.float32),
            "adaptive_center_xy": torch.from_numpy(adaptive_center.astype(np.float32)),
        }
        if walls_3d is not None:
            sample["walls_3d"] = torch.from_numpy(walls_3d).float()
            sample["height_target"] = torch.from_numpy(height_target).float()
            sample["height_mask"] = torch.from_numpy(height_mask).float()
        if self.augmentation is not None:
            sample = self.augmentation(sample)
        return sample

    def _axis_align(self, xyz, matrix):
        n = xyz.shape[0]
        pts_h = np.hstack([xyz, np.ones((n, 1), dtype=xyz.dtype)])
        aligned = pts_h @ matrix.T
        return aligned[:, :3].astype(np.float64)

    def _sample_xyz(self, xyz):
        """Return the single configured random point subset for this sample."""
        if self.quantile_sample_size > 0 and xyz.shape[0] > self.quantile_sample_size:
            point_indices = np.random.choice(
                xyz.shape[0], self.quantile_sample_size, replace=False
            )
            return xyz[point_indices]
        return xyz

    def _world_to_pixel_coords_for(self, x, y, H, W):
        """Fixed mapping: world coords -> pixel coords for arbitrary H/W."""
        scale = self.max_room_scale
        px = (x / scale + 0.5) * H
        py = (y / scale + 0.5) * W
        return px, py

    def _world_to_pixel_coords(self, x, y):
        """Fixed mapping: world coords -> pixel coords, shared by base voxel and walls."""
        return self._world_to_pixel_coords_for(x, y, self.H, self.W)

    def _voxelize_with_shape_fast(self, xyz, H, W, K):
        """Vectorized z-quantiles for runtime raw voxelization."""
        tensor = np.zeros((H, W, K), dtype=np.float32)
        if xyz.shape[0] == 0:
            return tensor

        px, py = self._world_to_pixel_coords_for(xyz[:, 0], xyz[:, 1], H, W)
        hi = np.clip(px.astype(np.int32), 0, H - 1)
        wi = np.clip(py.astype(np.int32), 0, W - 1)
        cell_idx = hi.astype(np.int64) * W + wi.astype(np.int64)

        order = np.lexsort((xyz[:, 2], cell_idx))
        sorted_cells = cell_idx[order]
        sorted_z = xyz[order, 2]
        cells, starts, counts = np.unique(
            sorted_cells, return_index=True, return_counts=True
        )

        quantile_fracs = np.linspace(0.0, 1.0, K, dtype=np.float64)
        positions = starts[:, None] + (counts[:, None] - 1) * quantile_fracs
        lower = np.floor(positions).astype(np.int64)
        upper = np.ceil(positions).astype(np.int64)
        weights = positions - lower
        values = sorted_z[lower] * (1.0 - weights) + sorted_z[upper] * weights

        groups_with_nan = np.add.reduceat(np.isnan(sorted_z), starts) > 0
        values[groups_with_nan] = np.nan
        tensor.reshape(-1, K)[cells] = values.astype(np.float32)
        return tensor

    def _voxelize(self, xyz):
        return self._voxelize_with_shape_fast(xyz, self.H, self.W, self.K)

    def _voxelize_hires(self, xyz):
        return self._voxelize_with_shape_fast(xyz, self.H_hires, self.W_hires, self.K)

    def _world_to_pixel(self, walls_2d):
        """Convert 2D world wall coords to pixel coords using the same fixed mapping."""
        pixel = walls_2d.copy()
        pixel[:, :, 0], pixel[:, :, 1] = self._world_to_pixel_coords(
            walls_2d[:, :, 0], walls_2d[:, :, 1]
        )
        return pixel

    def _build_gt_maps(self, walls_pixel):
        """Build F-Clip ground truth maps from wall segments in pixel coords."""
        return _build_gt_maps_from_walls(walls_pixel, self.H, self.W)

