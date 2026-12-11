"""BEV-level data augmentations for floorplan training.

All transforms operate on the voxel tensor (H, W, K) and
wall pixel coordinates (N, 2, 2), then rebuild GT maps.
"""
import math
import random

import numpy as np
import torch
import torch.nn.functional as F


def build_gt_maps(walls_pixel, H, W):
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

        # The detector predicts offsets in [-0.5, 0.5], as does the raw
        # dataset target builder. Use the nearest cell after augmentation.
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


def pixel_to_world(walls_pixel, H, W, max_room_scale):
    """Convert pixel coords back to world coords."""
    walls = walls_pixel.copy()
    walls[:, :, 0] = (walls_pixel[:, :, 0] / H - 0.5) * max_room_scale
    walls[:, :, 1] = (walls_pixel[:, :, 1] / W - 0.5) * max_room_scale
    return walls


def wall_heights_from_quads(walls_3d):
    walls_3d = np.asarray(walls_3d, dtype=np.float64).reshape(-1, 4, 3)
    if walls_3d.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    floor_z = 0.5 * (walls_3d[:, 0, 2] + walls_3d[:, 1, 2])
    ceil_z = 0.5 * (walls_3d[:, 2, 2] + walls_3d[:, 3, 2])
    return np.maximum(ceil_z - floor_z, 0.0).astype(np.float32)


def build_height_targets(walls_pixel, heights, H, W):
    height_target = np.zeros((H, W), dtype=np.float32)
    height_mask = np.zeros((H, W), dtype=np.float32)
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


def sync_quads_xy_with_lines(walls_3d, walls_2d_world):
    walls_3d = np.asarray(walls_3d, dtype=np.float64).reshape(-1, 4, 3).copy()
    walls_2d_world = np.asarray(walls_2d_world, dtype=np.float64).reshape(-1, 2, 2)
    n = min(walls_3d.shape[0], walls_2d_world.shape[0])
    walls_3d = walls_3d[:n]
    if n == 0:
        return walls_3d
    walls_3d[:, 0, :2] = walls_2d_world[:n, 0]
    walls_3d[:, 1, :2] = walls_2d_world[:n, 1]
    walls_3d[:, 2, :2] = walls_2d_world[:n, 0]
    walls_3d[:, 3, :2] = walls_2d_world[:n, 1]
    return walls_3d


def rotate_voxel(voxel, angle_rad):
    """Rotate H x W x K voxel tensor around center by angle_rad.

    Uses bilinear interpolation via grid_sample.
    """
    H, W, K = voxel.shape
    x = voxel.permute(2, 0, 1).unsqueeze(0).float()  # (1, K, H, W)

    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    theta = torch.tensor([
        [cos_a, -sin_a, 0],
        [sin_a,  cos_a, 0],
    ], dtype=torch.float32).unsqueeze(0)

    grid = F.affine_grid(theta, x.shape, align_corners=False)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return out.squeeze(0).permute(1, 2, 0)  # (H, W, K)


def rotate_walls(walls, angle_rad, H, W):
    """Rotate (N, 2, 2) pixel wall coords around image center."""
    cx, cy = H / 2.0, W / 2.0
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)

    walls = walls.copy()
    x = walls[:, :, 0] - cx
    y = walls[:, :, 1] - cy
    walls[:, :, 0] = x * cos_a - y * sin_a + cx
    walls[:, :, 1] = x * sin_a + y * cos_a + cy
    return walls


def scale_voxel(voxel, scale_factor):
    """Scale H x W x K voxel tensor around center."""
    H, W, K = voxel.shape
    x = voxel.permute(2, 0, 1).unsqueeze(0).float()

    theta = torch.tensor([
        [1.0 / scale_factor, 0, 0],
        [0, 1.0 / scale_factor, 0],
    ], dtype=torch.float32).unsqueeze(0)

    grid = F.affine_grid(theta, x.shape, align_corners=False)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return out.squeeze(0).permute(1, 2, 0)


def scale_walls(walls, scale_factor, H, W):
    """Scale (N, 2, 2) pixel wall coords around image center."""
    cx, cy = H / 2.0, W / 2.0
    walls = walls.copy()
    walls[:, :, 0] = (walls[:, :, 0] - cx) * scale_factor + cx
    walls[:, :, 1] = (walls[:, :, 1] - cy) * scale_factor + cy
    return walls


def shift_voxel(voxel, shift_h, shift_w):
    """Shift H x W x K voxel tensor by (shift_h, shift_w) pixels."""
    H, W, K = voxel.shape
    x = voxel.permute(2, 0, 1).unsqueeze(0).float()

    tx = -2.0 * shift_w / W
    ty = -2.0 * shift_h / H

    theta = torch.tensor([
        [1, 0, tx],
        [0, 1, ty],
    ], dtype=torch.float32).unsqueeze(0)

    grid = F.affine_grid(theta, x.shape, align_corners=False)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return out.squeeze(0).permute(1, 2, 0)


def shift_walls(walls, shift_h, shift_w):
    """Shift (N, 2, 2) pixel wall coords."""
    walls = walls.copy()
    walls[:, :, 0] += shift_h
    walls[:, :, 1] += shift_w
    return walls


class FloorplanAugmentation:
    """Compose BEV augmentations for training.

    Args:
        rotate_range: max rotation angle in degrees (uniform [-r, r])
        scale_range: (min_scale, max_scale) for uniform random scaling
        shift_range: max shift in fraction of image size
        flip_x_prob: probability of flipping along X (row) axis
        flip_y_prob: probability of flipping along Y (column) axis
        max_room_scale: world scale for pixel<->world conversion
    """

    def __init__(
        self,
        rotate_range=180.0,
        scale_range=(0.9, 1.1),
        shift_range=0.05,
        flip_x_prob=0.5,
        flip_y_prob=0.5,
        max_room_scale=18.5,
    ):
        self.rotate_range = rotate_range
        self.scale_range = scale_range
        self.shift_range = shift_range
        self.flip_x_prob = flip_x_prob
        self.flip_y_prob = flip_y_prob
        self.max_room_scale = max_room_scale

    def __call__(self, sample):
        voxel = sample["voxel"]  # (H, W, K) tensor
        voxel_hires = sample.get("voxel_hires")  # optional (Hh, Wh, K)
        walls_pixel = sample["walls_2d"].numpy()  # (N, 2, 2)
        H, W = voxel.shape[0], voxel.shape[1]

        # Random rotation
        if self.rotate_range > 0:
            angle_deg = random.uniform(-self.rotate_range, self.rotate_range)
            angle_rad = math.radians(angle_deg)
            voxel = rotate_voxel(voxel, angle_rad)
            if voxel_hires is not None:
                voxel_hires = rotate_voxel(voxel_hires, angle_rad)
            walls_pixel = rotate_walls(walls_pixel, angle_rad, H, W)

        # Random scale (clamped so walls stay within max_room_scale grid)
        if self.scale_range is not None:
            s = random.uniform(*self.scale_range)
            max_abs = max(
                abs(walls_pixel[:, :, 0] - H / 2.0).max(),
                abs(walls_pixel[:, :, 1] - W / 2.0).max(),
            )
            if max_abs > 0:
                s = min(s, (H / 2.0) / max_abs)
            voxel = scale_voxel(voxel, s)
            if voxel_hires is not None:
                voxel_hires = scale_voxel(voxel_hires, s)
            walls_pixel = scale_walls(walls_pixel, s, H, W)

        # Random shift
        if self.shift_range > 0:
            sh = random.uniform(-self.shift_range, self.shift_range) * H
            sw = random.uniform(-self.shift_range, self.shift_range) * W
            voxel = shift_voxel(voxel, sh, sw)
            if voxel_hires is not None:
                Hh, Wh = voxel_hires.shape[0], voxel_hires.shape[1]
                sh_h = sh * (float(Hh) / float(H))
                sw_h = sw * (float(Wh) / float(W))
                voxel_hires = shift_voxel(voxel_hires, sh_h, sw_h)
            walls_pixel = shift_walls(walls_pixel, sh, sw)

        # Random flip X
        if random.random() < self.flip_x_prob:
            voxel = voxel.flip(0)
            if voxel_hires is not None:
                voxel_hires = voxel_hires.flip(0)
            walls_pixel[:, :, 0] = H - 1 - walls_pixel[:, :, 0]

        # Random flip Y
        if random.random() < self.flip_y_prob:
            voxel = voxel.flip(1)
            if voxel_hires is not None:
                voxel_hires = voxel_hires.flip(1)
            walls_pixel[:, :, 1] = W - 1 - walls_pixel[:, :, 1]

        # Clip walls to valid range
        walls_pixel[:, :, 0] = np.clip(walls_pixel[:, :, 0], 0, H - 1)
        walls_pixel[:, :, 1] = np.clip(walls_pixel[:, :, 1], 0, W - 1)

        # Rebuild GT maps from augmented wall positions
        lcmap, lcoff, lleng, angle = build_gt_maps(walls_pixel, H, W)

        # Recompute world coords from augmented pixel coords
        walls_world = pixel_to_world(walls_pixel, H, W, self.max_room_scale)
        walls_3d = sample.get("walls_3d")
        height_target = sample.get("height_target")
        height_mask = sample.get("height_mask")
        if walls_3d is not None:
            walls_3d_np = walls_3d.numpy() if isinstance(walls_3d, torch.Tensor) else np.asarray(walls_3d)
            heights = wall_heights_from_quads(walls_3d_np)
            walls_3d_np = sync_quads_xy_with_lines(walls_3d_np, walls_world)
            height_target, height_mask = build_height_targets(walls_pixel, heights, H, W)

        sample = dict(sample)
        sample["voxel"] = voxel
        if voxel_hires is not None:
            sample["voxel_hires"] = voxel_hires
        sample["walls_2d"] = torch.from_numpy(walls_pixel).float()
        sample["walls_2d_world"] = torch.from_numpy(walls_world).float()
        sample["lcmap"] = torch.from_numpy(lcmap).float()
        sample["lcoff"] = torch.from_numpy(lcoff).float()
        sample["lleng"] = torch.from_numpy(lleng).float()
        sample["angle"] = torch.from_numpy(angle).float()
        if walls_3d is not None:
            sample["walls_3d"] = torch.from_numpy(walls_3d_np).float()
            sample["height_target"] = torch.from_numpy(height_target).float()
            sample["height_mask"] = torch.from_numpy(height_mask).float()

        return sample
