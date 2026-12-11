"""BEV visualization: render GT walls and color predictions by match status."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.evaluate import endpoints_match


def _normalize_scene_for_render(gt_walls, pred_walls, H, W, target_fill=0.8):
    """Canonicalize scene footprint for visualization only.

    Applies the same center-based isotropic scaling to GT and predictions,
    so rendered scenes are normalized in BEV regardless of source scale.
    Returns transformed (gt, pred, scale_factor).
    """
    if len(gt_walls) == 0:
        return gt_walls, pred_walls, 1.0

    cx, cy = H / 2.0, W / 2.0
    max_abs = max(
        float(np.abs(gt_walls[:, :, 0] - cx).max()),
        float(np.abs(gt_walls[:, :, 1] - cy).max()),
    )
    if max_abs <= 1e-6:
        return gt_walls, pred_walls, 1.0

    target_abs = max(min(float(target_fill), 1.0), 0.05) * (min(H, W) / 2.0)
    s = target_abs / max_abs

    def _scale(walls):
        if len(walls) == 0:
            return walls
        out = walls.copy()
        out[:, :, 0] = (out[:, :, 0] - cx) * s + cx
        out[:, :, 1] = (out[:, :, 1] - cy) * s + cy
        return out

    return _scale(gt_walls), _scale(pred_walls), float(s)


def _match_predicted_flags(gt_walls, pred_walls, match_threshold_px):
    """Greedy one-to-one matching using the evaluator endpoint threshold."""
    matched_flags = [False] * len(pred_walls)
    if len(gt_walls) == 0 or len(pred_walls) == 0:
        return matched_flags

    gt_matched = [False] * len(gt_walls)
    for i, pred in enumerate(pred_walls):
        for j, gt in enumerate(gt_walls):
            if gt_matched[j]:
                continue
            if endpoints_match(pred, gt, match_threshold_px):
                gt_matched[j] = True
                matched_flags[i] = True
                break
    return matched_flags


def render_bev(gt_walls, pred_walls, H, W, title="", save_path=None, match_threshold_px=3.0,
               normalize_scene=True, normalize_target_fill=0.8):
    """Render a BEV scene with GT and predicted walls.

    Args:
        gt_walls: (N, 2, 2) ground truth wall endpoints in pixel coords
        pred_walls: (M, 2, 2) predicted wall endpoints in pixel coords
        H, W: grid dimensions
        title: plot title
        save_path: path to save PNG (or None to show)
        match_threshold_px: endpoint match threshold in pixels
    """
    if normalize_scene:
        gt_walls, pred_walls, norm_s = _normalize_scene_for_render(
            gt_walls, pred_walls, H, W, target_fill=normalize_target_fill
        )
        match_threshold_px = match_threshold_px * norm_s

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.invert_yaxis()

    for wall in gt_walls:
        ax.plot(
            [wall[0, 1], wall[1, 1]],
            [wall[0, 0], wall[1, 0]],
            color="green", linewidth=2, label="GT",
        )

    matched_flags = _match_predicted_flags(gt_walls, pred_walls, match_threshold_px)
    for i, wall in enumerate(pred_walls):
        ax.plot(
            [wall[0, 1], wall[1, 1]],
            [wall[0, 0], wall[1, 0]],
            color="blue" if matched_flags[i] else "red",
            linewidth=1.5,
            alpha=0.8,
            label="Pred matched" if matched_flags[i] else "Pred unmatched",
        )

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc="upper right")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def render_epoch_scenes(model, dataset, epoch, output_dir, num_scenes=5, device="cuda",
                        match_threshold_px=3.0, normalize_target_fill=0.8,
                        dataset_name=None, eval_cfg=None):
    """Render BEV for random validation scenes after an epoch."""
    import random

    model.eval()
    indices = random.sample(range(len(dataset)), min(num_scenes, len(dataset)))

    for idx in indices:
        sample = dataset[idx]
        voxel = sample["voxel"].unsqueeze(0).to(device)
        voxel_hires = (
            sample["voxel_hires"].unsqueeze(0).to(device)
            if "voxel_hires" in sample
            else None
        )
        gt_walls = sample["walls_2d"].numpy()
        scene_name = sample["scene_name"]

        predict_kwargs = {}
        if eval_cfg is not None:
            predict_kwargs = {
                "score_thr": float(eval_cfg["score_threshold"]),
                "max_lines": int(eval_cfg["max_lines"]),
                "nms_thr": float(eval_cfg["nms_threshold"]),
            }
        results = model.predict_lines(
            voxel, voxel_hires=voxel_hires, **predict_kwargs
        )
        lines_world, lines_pixel, pred_scores = results[0]
        pred_lines = lines_pixel.cpu().numpy()

        save_parts = [output_dir, f"epoch_{epoch:03d}"]
        if dataset_name is not None:
            save_parts.append(dataset_name)
        save_path = os.path.join(*save_parts, f"{scene_name}.png")
        H = sample["voxel"].shape[0]
        W = sample["voxel"].shape[1]
        render_bev(
            gt_walls,
            pred_lines,
            H,
            W,
            title=f"{scene_name} (epoch {epoch})",
            save_path=save_path,
            match_threshold_px=match_threshold_px,
            normalize_scene=False,
            normalize_target_fill=normalize_target_fill,
        )
