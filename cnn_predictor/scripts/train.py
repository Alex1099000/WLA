"""Training script for floorplan line detection."""
import os
import sys
import time
import logging
import argparse
import random
from datetime import datetime

import numpy as np
import yaml
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from line_detector.model import FloorplanModel
from scripts.dataset import RepeatDataset
from scripts.augmentations import FloorplanAugmentation
from scripts.evaluate import IndoorLayoutEvaluator, SpatialLMEvaluator
from line_detector.checkpoint import load_object_state_dict
from scripts.visualize import render_epoch_scenes
from scripts.dataset_config import prediction_kwargs, resolve_dataset_specs
from scripts.training_data import build_role_dataset, sample_signature


def make_run_dir(base_output_dir, debug=False):
    """Create a timestamped run directory under base_output_dir."""
    # Include microseconds so parallel jobs do not collide within the same second.
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    tag = "debug" if debug else "train"
    run_dir = os.path.join(base_output_dir, f"{tag}_{ts}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def seed_everything(seed):
    """Seed all training RNGs for an opt-in reproducible run."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logging(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "train.log")

    logger = logging.getLogger("floorplan")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-5s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(log_path, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


def collate_fn(batch):
    result = {
        "voxel": torch.stack([s["voxel"] for s in batch]),
        "lcmap": torch.stack([s["lcmap"] for s in batch]),
        "lcoff": torch.stack([s["lcoff"] for s in batch]),
        "lleng": torch.stack([s["lleng"] for s in batch]),
        "angle": torch.stack([s["angle"] for s in batch]),
        "walls_2d": [s["walls_2d"] for s in batch],
        "scene_name": [s["scene_name"] for s in batch],
    }
    if "voxel_hires" in batch[0]:
        result["voxel_hires"] = torch.stack([s["voxel_hires"] for s in batch])
    if "walls_2d_world" in batch[0]:
        result["walls_2d_world"] = [s["walls_2d_world"] for s in batch]
    if "walls_3d" in batch[0]:
        result["walls_3d"] = [s["walls_3d"] for s in batch]
    if "height_quantiles" in batch[0]:
        result["height_quantiles"] = torch.stack([s["height_quantiles"] for s in batch])
    if "height_target" in batch[0]:
        result["height_target"] = torch.stack([s["height_target"] for s in batch])
    if "height_mask" in batch[0]:
        result["height_mask"] = torch.stack([s["height_mask"] for s in batch])
    if "zoom_scale" in batch[0]:
        result["zoom_scale"] = [s["zoom_scale"] for s in batch]
    if "zoom_shift_h" in batch[0]:
        result["zoom_shift_h"] = [s["zoom_shift_h"] for s in batch]
    if "zoom_shift_w" in batch[0]:
        result["zoom_shift_w"] = [s["zoom_shift_w"] for s in batch]
    # Samples without adaptive rescale fall back to the identity transform
    # so all scenes share one coordinate frame.
    result["adaptive_scale"] = [s.get("adaptive_scale", 1.0) for s in batch]
    result["adaptive_center_xy"] = [s.get("adaptive_center_xy", (0.0, 0.0)) for s in batch]
    return result


def _undo_adaptive_rescale_xy(values, batch, index):
    if "adaptive_scale" not in batch:
        return values
    scale = float(batch["adaptive_scale"][index])
    if scale <= 0:
        return values
    center = batch["adaptive_center_xy"][index]
    center_x = float(center[0])
    center_y = float(center[1])
    if abs(scale - 1.0) <= 1e-7 and abs(center_x) <= 1e-7 and abs(center_y) <= 1e-7:
        return values
    values = values.clone()
    values[..., :2] /= scale
    values[..., 0] += center_x
    values[..., 1] += center_y
    return values


def _format_eta(seconds):
    seconds = max(int(seconds), 0)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def _tensor_stats_1d(x):
    """Return summary stats for a 1D tensor on CPU."""
    if x.numel() == 0:
        return None
    x = x.float()
    return {
        "count": int(x.numel()),
        "mean": float(x.mean().item()),
        "p50": float(torch.quantile(x, 0.50).item()),
        "p90": float(torch.quantile(x, 0.90).item()),
        "p99": float(torch.quantile(x, 0.99).item()),
        "min": float(x.min().item()),
        "max": float(x.max().item()),
    }


class ModelEMA:
    """Exponential moving average of floating-point tensors in state_dict."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = float(decay)
        self.shadow = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }
        self._backup = None

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        d = self.decay
        for k, v in model.state_dict().items():
            if k not in self.shadow:
                continue
            self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)

    @torch.no_grad()
    def apply_to(self, model: torch.nn.Module):
        msd = model.state_dict()
        self._backup = {}
        for k, sh in self.shadow.items():
            if k in msd:
                self._backup[k] = msd[k].detach().clone()
                msd[k].copy_(sh)

    @torch.no_grad()
    def restore(self, model: torch.nn.Module):
        if not self._backup:
            return
        msd = model.state_dict()
        for k, v in self._backup.items():
            if k in msd:
                msd[k].copy_(v)
        self._backup = None


def train_one_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    device,
    logger,
    epoch,
    global_step,
    total_steps,
    train_time_state,
    log_freq=20,
    ema=None,
):
    model.train()
    loss_accum = {
        "total": 0,
        "lcmap": 0,
        "lcoff": 0,
        "lleng": 0,
        "angle": 0,
        "height": 0,
    }
    n_batches = 0
    pos_conf_chunks = []
    neg_conf_sum = 0.0
    neg_conf_count = 0
    map_conf_max = 0.0

    for step, batch in enumerate(loader):
        step_t0 = time.time()
        voxel = batch["voxel"].to(device)
        voxel_hires = batch["voxel_hires"].to(device) if "voxel_hires" in batch else None
        height_quantiles = batch["height_quantiles"].to(device) if "height_quantiles" in batch else None
        targets = {
            "lcmap": batch["lcmap"].to(device),
            "lcoff": batch["lcoff"].to(device),
            "lleng": batch["lleng"].to(device),
            "angle": batch["angle"].to(device),
            "walls_2d_world": [
                w.to(device) if isinstance(w, torch.Tensor) else torch.as_tensor(w, device=device)
                for w in batch["walls_2d_world"]
            ],
        }
        if "height_target" in batch:
            targets["height_target"] = batch["height_target"].to(device)
            targets["height_mask"] = batch["height_mask"].to(device)

        preds = model(voxel, voxel_hires=voxel_hires, height_quantiles=height_quantiles)
        losses = model.compute_loss(preds, targets)

        # Confidence stats from lcmap positive class probability.
        with torch.no_grad():
            conf = preds["lcmap_prob"].detach()
            pos_mask = targets["lcmap"] > 0.5
            if pos_mask.any():
                pos_conf_chunks.append(conf[pos_mask].cpu())
            neg_mask = ~pos_mask
            if neg_mask.any():
                neg_vals = conf[neg_mask]
                neg_conf_sum += float(neg_vals.sum().item())
                neg_conf_count += int(neg_vals.numel())
            map_conf_max = max(map_conf_max, float(conf.max().item()))

        optimizer.zero_grad(set_to_none=True)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        scheduler.step()
        if ema is not None:
            ema.update(model)

        for k, value in losses.items():
            loss_accum[k] = loss_accum.get(k, 0.) + value.item()
        n_batches += 1

        global_step += 1
        train_time_state["seconds"] += time.time() - step_t0
        train_time_state["steps"] += 1

        if log_freq > 0 and (step + 1) % log_freq == 0:
            steps_done = max(train_time_state["steps"], 1)
            sec_per_step = train_time_state["seconds"] / steps_done
            remaining_steps = max(total_steps - global_step, 0)
            eta_sec = remaining_steps * sec_per_step
            lr = optimizer.param_groups[0]["lr"]
            logger.info(
                f"  iter {step+1:4d}/{len(loader)} | "
                f"batch_loss={losses['total'].item():.4f} "
                f"(lcmap={losses['lcmap'].item():.4f} "
                f"lcoff={losses['lcoff'].item():.4f} "
                f"lleng={losses['lleng'].item():.4f} "
                f"angle={losses['angle'].item():.4f} "
                f"height={losses.get('height', torch.tensor(0.0, device=device)).item():.4f}) | "
                f"lr={lr:.2e} | eta={_format_eta(eta_sec)}"
            )

    loss_out = {k: v / max(n_batches, 1) for k, v in loss_accum.items()}
    if len(pos_conf_chunks) > 0:
        pos_all = torch.cat(pos_conf_chunks, dim=0)
        pos_stats = _tensor_stats_1d(pos_all)
    else:
        pos_stats = None
    conf_stats = {
        "pos": pos_stats,
        "neg_mean": (neg_conf_sum / max(neg_conf_count, 1)),
        "map_max": map_conf_max,
    }
    return loss_out, global_step, conf_stats


@torch.no_grad()
def validate(model, dataset, evaluator, device, logger, batch_size=16, eval_cfg=None):
    model.eval()
    pred_kwargs = prediction_kwargs(eval_cfg or model.eval_cfg)
    all_pred = []
    all_scene_names = []
    all_scores = []

    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=4, collate_fn=collate_fn, pin_memory=True,
    )

    for batch in loader:
        voxel = batch["voxel"].to(device)
        voxel_hires = batch["voxel_hires"].to(device) if "voxel_hires" in batch else None
        height_quantiles = batch["height_quantiles"].to(device) if "height_quantiles" in batch else None

        results = model.predict_walls_3d(
            voxel, voxel_hires=voxel_hires, height_quantiles=height_quantiles,
            **pred_kwargs,
        )
        for i, (quads_3d, lines_world, scores) in enumerate(results):
            if "zoom_scale" in batch:
                z = float(batch["zoom_scale"][i])
                if z > 0:
                    quads_3d = quads_3d.clone()
                    quads_3d[:, :, :2] /= z
            if "zoom_shift_h" in batch and "zoom_shift_w" in batch:
                px_to_world = model.max_room_scale / float(model.resolution)
                sh = float(batch["zoom_shift_h"][i]) * px_to_world
                sw = float(batch["zoom_shift_w"][i]) * px_to_world
                quads_3d = quads_3d.clone()
                quads_3d[:, :, 0] -= sh
                quads_3d[:, :, 1] -= sw
            quads_3d = _undo_adaptive_rescale_xy(quads_3d, batch, i)
            all_pred.append(quads_3d.cpu().numpy())
            if scores.numel() > 0:
                all_scores.append(scores.detach().cpu())
            all_scene_names.append(batch["scene_name"][i])
    metrics = evaluator.evaluate_quads3d_dataset(
        all_pred,
        all_scene_names=all_scene_names,
    )
    if len(all_scores) > 0:
        score_stats = _tensor_stats_1d(torch.cat(all_scores, dim=0))
    else:
        score_stats = None
    return metrics, score_stats


def _dataset_best_metric(dataset_name, eval_cfg, val_results):
    """Return the configured selection threshold and F1 for one dataset."""
    if not val_results:
        raise ValueError(f"No validation metrics available for {dataset_name}")
    if "best_threshold" in eval_cfg:
        threshold = float(eval_cfg["best_threshold"])
    else:
        threshold = max(val_results)
    if threshold not in val_results:
        available = ", ".join(f"{value:.2f}" for value in sorted(val_results))
        raise KeyError(
            f"best_threshold={threshold} is unavailable for {dataset_name}; "
            f"available thresholds: {available}"
        )
    return threshold, float(val_results[threshold]["f1"])


def _save_best_dataset_checkpoints(
    model,
    run_dir,
    dataset_names,
    eval_cfgs,
    val_results_by_dataset,
    best_f1_by_dataset,
    logger,
):
    """Save ``best_<dataset>.pth`` for every dataset in multi-dataset mode."""
    if len(dataset_names) <= 1:
        return

    state_dict = None
    for dataset_name in dataset_names:
        threshold, current_f1 = _dataset_best_metric(
            dataset_name,
            eval_cfgs[dataset_name],
            val_results_by_dataset[dataset_name],
        )
        if current_f1 <= best_f1_by_dataset[dataset_name]:
            continue

        best_f1_by_dataset[dataset_name] = current_f1
        checkpoint_name = f"best_{dataset_name}.pth"
        if state_dict is None:
            state_dict = model.state_dict()
        torch.save(state_dict, os.path.join(run_dir, checkpoint_name))
        logger.info(
            "  ** New best %s F1=%.4f (thr=%.2f) — saved %s",
            dataset_name,
            current_f1,
            threshold,
            checkpoint_name,
        )


def build_scheduler(optimizer, train_cfg):
    """Build LR scheduler from config with backward-compatible defaults."""
    scheduler_type = train_cfg.get("scheduler", "multistep").lower()
    n_epochs = int(train_cfg.get("n_epochs", train_cfg.get("max_epochs", 140)))
    steps_per_epoch = int(train_cfg["steps_per_epoch"])
    total_steps = n_epochs * steps_per_epoch
    warmup_iters = int(train_cfg.get("warmup_iters", 0))

    if scheduler_type == "cosine":
        min_lr = float(train_cfg.get("min_lr", 1.0e-5))
        base_lr = float(train_cfg["lr"])
        eta_min = min(min_lr, base_lr)
        main_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(total_steps - warmup_iters, 1),
            eta_min=eta_min,
        )
    else:
        epoch_milestones = train_cfg["lr_decay_epochs"]
        iter_milestones = [int(m) * steps_per_epoch for m in epoch_milestones]
        main_sched = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=iter_milestones,
            gamma=train_cfg["lr_decay_factor"],
        )

    if warmup_iters > 0:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1e-3, end_factor=1.0, total_iters=warmup_iters,
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_sched, main_sched], milestones=[warmup_iters],
        )
    return main_sched


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument(
        "--debug", action="store_true", help="Debug mode: train+val on train set"
    )
    parser.add_argument(
        "--max-time",
        type=float,
        default=0,
        help="Max training time in minutes (0=unlimited)",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=0,
        help="Limit to N samples for train+val (0=all)",
    )
    parser.add_argument(
        "--val-every",
        type=int,
        default=1,
        help="Validate every N epochs",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint (.pth) to load weights from before training",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed; overrides train.seed in the config",
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=None,
        help="Optional EMA decay override; leaves the config unchanged when omitted",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=None,
        help="Optional inference score threshold override for controlled evaluation experiments",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    configured_seed = cfg.get("train", {}).get("seed")
    seed = args.seed if args.seed is not None else configured_seed
    if seed is not None:
        seed_everything(seed)
    if args.ema_decay is not None:
        if not 0.0 <= args.ema_decay < 1.0:
            raise ValueError("--ema-decay must be in [0, 1)")
        cfg["train"]["ema_decay"] = float(args.ema_decay)
    if args.score_threshold is not None:
        if not 0.0 <= args.score_threshold <= 1.0:
            raise ValueError("--score-threshold must be in [0, 1]")
        cfg["eval"]["score_threshold"] = float(args.score_threshold)

    base_output_dir = cfg["output_dir"]
    run_dir = make_run_dir(base_output_dir, debug=args.debug)
    log = setup_logging(run_dir)
    log.info(f"Run directory: {run_dir}")
    if seed is not None:
        log.info(f"RNG seed: {int(seed)}")
    if args.ema_decay is not None:
        log.info(f"EMA decay override: {float(args.ema_decay)}")
    if args.score_threshold is not None:
        log.info(f"Score threshold override: {float(args.score_threshold)}")

    import shutil
    shutil.copy2(args.config, os.path.join(run_dir, "config.yaml"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")
    log.info(f"Config: {args.config}  debug={args.debug}  max_time={args.max_time}min  num_samples={args.num_samples}")

    vcfg = cfg["voxel"]
    tcfg = cfg["train"]
    ecfg = cfg["eval"]

    train_specs = resolve_dataset_specs(cfg, split="train")
    val_specs = resolve_dataset_specs(cfg, split="val", debug=args.debug)
    dataset_names = [spec.name for spec in val_specs]
    if args.debug and ecfg.get("best_dataset", dataset_names[0]) not in dataset_names:
        log.warning("Debug validation uses training datasets; overriding eval.best_dataset")
        ecfg["best_dataset"] = dataset_names[0]
    if ecfg.get("best_dataset", dataset_names[0]) not in dataset_names:
        raise ValueError("eval.best_dataset must be selected in dataset.val")
    log.info("Train datasets: %s | validation datasets: %s",
             ", ".join(s.name for s in train_specs), ", ".join(dataset_names))
    log.info(
        f"Voxel: H={vcfg['H']} W={vcfg['W']} K={vcfg['K']} "
        f"scale={vcfg['max_room_scale']}"
    )
    log.info(
        f"Train: bs={tcfg['batch_size']} lr={tcfg['lr']} "
        f"n_epochs={tcfg.get('n_epochs', tcfg.get('max_epochs', 140))} "
        f"decay={tcfg['lr_decay_epochs']} "
        f"warmup_iters={int(tcfg.get('warmup_iters', 0))}"
    )
    log.info(f"Train logging: log_freq={int(tcfg.get('log_freq', 20))} iters")

    aug_cfg = cfg.get("augmentation", {})
    render_norm_fill = float(aug_cfg.get("adaptive_rescale", {}).get("target_fill", 0.8))
    train_aug = None
    if aug_cfg.get("enabled", True):
        train_aug = FloorplanAugmentation(
            rotate_range=aug_cfg.get("rotate_range", 180.0),
            scale_range=tuple(aug_cfg.get("scale_range", [0.9, 1.1])),
            shift_range=aug_cfg.get("shift_range", 0.05),
            flip_x_prob=aug_cfg.get("flip_x_prob", 0.5),
            flip_y_prob=aug_cfg.get("flip_y_prob", 0.5),
            max_room_scale=vcfg["max_room_scale"],
        )
        log.info("Augmentation: post-voxel (per dataset source)")
    else:
        log.info("Augmentation: disabled")

    train_parts, val_datasets, evaluators, eval_cfgs, probe_shapes = [], {}, {}, {}, {}
    for split, selected in (("train", train_specs), ("val", val_specs)):
        for spec in selected:
            dataset = build_role_dataset(cfg, spec, split, train_aug, debug=args.debug and split == "val")
            if args.num_samples > 0:
                dataset = Subset(dataset, list(range(min(args.num_samples, len(dataset)))))
            if not len(dataset):
                raise ValueError(f"[{spec.name}] {split} dataset is empty")
            probe_shapes[f"{split}/{spec.name}"] = sample_signature(dataset[0])
            if split == "train":
                part = RepeatDataset(dataset, spec.repeat) if spec.repeat > 1 else dataset
                train_parts.append(part)
                log.info("[%s] train=%d repeat=%d effective=%d",
                         spec.name, len(dataset), spec.repeat, len(part))
                continue
            val_datasets[spec.name] = dataset
            eval_cfgs[spec.name] = spec.eval
            if not spec.val_pkl:
                raise ValueError(f"[{spec.name}] val_pkl is required for evaluation")
            if spec.name == "structured3d":
                evaluators[spec.name] = SpatialLMEvaluator(gt_layout_pkl=spec.val_pkl)
            else:
                evaluators[spec.name] = IndoorLayoutEvaluator(
                    dist_thresholds=spec.eval["dist_thresholds"], gt_layout_pkl=spec.val_pkl)
            log.info("[%s] val=%d", spec.name, len(dataset))

    reference_name = next(iter(probe_shapes))
    reference_signature = probe_shapes[reference_name]
    for name, signature in probe_shapes.items():
        if signature != reference_signature:
            raise ValueError(
                f"Incompatible dataset sample shapes: "
                f"{reference_name}={reference_signature}, {name}={signature}"
            )
    actual_k = int(reference_signature["voxel"][-1])
    if actual_k != int(vcfg["K"]):
        log.warning(
            "voxel.K mismatch: config=%d actual=%d; overriding model input",
            int(vcfg["K"]), actual_k,
        )
        vcfg["K"] = actual_k

    train_dataset = (
        ConcatDataset(train_parts) if len(train_parts) > 1 else train_parts[0]
    )
    log.info(
        "Combined train scenes: %d | validation: %s",
        len(train_dataset),
        ", ".join(f"{name}={len(ds)}" for name, ds in val_datasets.items()),
    )

    bs = min(tcfg["batch_size"], len(train_dataset))
    train_loader = DataLoader(
        train_dataset,
        batch_size=bs,
        shuffle=True,
        num_workers=tcfg["num_workers"],
        collate_fn=collate_fn,
        drop_last=(len(train_dataset) > bs),
        pin_memory=True,
        generator=(torch.Generator().manual_seed(int(seed)) if seed is not None else None),
    )
    tcfg["steps_per_epoch"] = len(train_loader)

    model = FloorplanModel(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"Model params: {n_params:,}")
    log.info(f"Backbone: {getattr(model, 'backbone_type', 'unet')}")

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        missing, unexpected = load_object_state_dict(model, ckpt, legacy_strict=False)
        log.info(f"Resumed from {args.resume}")
        if missing:
            log.warning(f"  missing keys: {missing}")
        if unexpected:
            log.warning(f"  unexpected keys: {unexpected}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tcfg["lr"],
        weight_decay=tcfg["weight_decay"],
    )
    scheduler = build_scheduler(optimizer, tcfg)

    ema_decay = float(tcfg.get("ema_decay", 0.0))
    ema = ModelEMA(model, ema_decay) if ema_decay > 0 else None
    if ema is not None:
        log.info(f"EMA enabled decay={ema_decay}")

    start_time = time.time()
    best_f1 = -1.0
    best_f1_by_dataset = {
        dataset_name: -1.0 for dataset_name in dataset_names
    }
    n_epochs = int(tcfg.get("n_epochs", tcfg.get("max_epochs", 140)))
    total_steps = n_epochs * len(train_loader)
    global_step = 0
    train_time_state = {"seconds": 0.0, "steps": 0}

    log.info("=" * 60)
    log.info("Training started")
    log.info("=" * 60)

    for epoch in range(1, n_epochs + 1):
        if args.max_time > 0:
            elapsed = (time.time() - start_time) / 60.0
            if elapsed >= args.max_time:
                log.info(
                    f"Time limit ({args.max_time:.0f} min) reached at epoch {epoch-1}"
                )
                break

        epoch_start = time.time()
        train_losses, global_step, train_conf = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device,
            log,
            epoch,
            global_step=global_step,
            total_steps=total_steps,
            train_time_state=train_time_state,
            log_freq=int(tcfg.get("log_freq", 20)),
            ema=ema,
        )
        epoch_time = time.time() - epoch_start

        lr = optimizer.param_groups[0]["lr"]
        log.info(
            f"Epoch {epoch:3d} | "
            f"loss={train_losses['total']:.4f} "
            f"(lcmap={train_losses['lcmap']:.4f} lcoff={train_losses['lcoff']:.4f} "
            f"lleng={train_losses['lleng']:.4f} angle={train_losses['angle']:.4f} "
            f"height={train_losses.get('height', 0.0):.4f}) | "
            f"lr={lr:.2e} | {epoch_time:.1f}s"
        )
        if train_conf["pos"] is not None:
            p = train_conf["pos"]
            log.info(
                "  conf/train lcmap_pos: mean=%.4f p50=%.4f p90=%.4f p99=%.4f max=%.4f | "
                "lcmap_neg_mean=%.4f map_max=%.4f (n_pos=%d)",
                p["mean"], p["p50"], p["p90"], p["p99"], p["max"],
                train_conf["neg_mean"], train_conf["map_max"], p["count"],
            )
        else:
            log.info(
                "  conf/train lcmap_pos: n/a | lcmap_neg_mean=%.4f map_max=%.4f",
                train_conf["neg_mean"], train_conf["map_max"],
            )

        if epoch % args.val_every == 0 or epoch == n_epochs:
            if ema is not None:
                ema.apply_to(model)
            try:
                val_start = time.time()
                val_results_by_dataset = {}
                for dataset_name in dataset_names:
                    dataset_eval_cfg = eval_cfgs[dataset_name]
                    log.info("Validation dataset: %s", dataset_name)
                    val_results, val_score_stats = validate(
                        model, val_datasets[dataset_name], evaluators[dataset_name], device, log,
                        eval_cfg=dataset_eval_cfg,
                    )
                    val_results_by_dataset[dataset_name] = val_results
                    for thr in sorted(val_results):
                        m = val_results[thr]
                        log.info(
                            "[%s] thr=%.2f | P=%.4f R=%.4f F1=%.4f",
                            dataset_name, thr, m["precision"],
                            m["recall"], m["f1"],
                        )
                    if val_score_stats is not None:
                        log.info(
                            "[%s] line_score mean=%.4f p50=%.4f "
                            "p90=%.4f p99=%.4f max=%.4f (n=%d)",
                            dataset_name,
                            val_score_stats["mean"],
                            val_score_stats["p50"],
                            val_score_stats["p90"],
                            val_score_stats["p99"],
                            val_score_stats["max"],
                            val_score_stats["count"],
                        )
                    render_epoch_scenes(
                        model,
                        val_datasets[dataset_name],
                        epoch,
                        run_dir,
                        num_scenes=cfg["visualization"]["num_scenes"],
                        device=device,
                        normalize_target_fill=render_norm_fill,
                        dataset_name=dataset_name,
                        eval_cfg=dataset_eval_cfg,
                    )

                val_time = time.time() - val_start
                log.info("Validation took %.1fs", val_time)
                _save_best_dataset_checkpoints(
                    model,
                    run_dir,
                    dataset_names,
                    eval_cfgs,
                    val_results_by_dataset,
                    best_f1_by_dataset,
                    log,
                )
                best_dataset = ecfg.get("best_dataset", dataset_names[0])
                if best_dataset not in val_results_by_dataset:
                    raise KeyError(
                        f"eval.best_dataset={best_dataset} is not active"
                    )
                best_threshold, current_f1 = _dataset_best_metric(
                    best_dataset,
                    ecfg,
                    val_results_by_dataset[best_dataset],
                )
                if current_f1 > best_f1:
                    best_f1 = current_f1
                    torch.save(
                        model.state_dict(), os.path.join(run_dir, "best.pth")
                    )
                    log.info(
                        "  ** New best %s F1=%.4f (thr=%.2f) — saved best.pth",
                        best_dataset, best_f1, best_threshold,
                    )
            finally:
                if ema is not None:
                    ema.restore(model)

        torch.save(model.state_dict(), os.path.join(run_dir, "latest.pth"))

        total_elapsed = (time.time() - start_time) / 60.0
        log.info(f"  elapsed: {total_elapsed:.1f} min total")

    log.info("=" * 60)
    log.info(
        "Training finished. Best %s F1=%.4f",
        ecfg.get("best_dataset", dataset_names[0]),
        best_f1,
    )
    if len(dataset_names) > 1:
        log.info(
            "Best per dataset: %s",
            ", ".join(
                f"{name}={best_f1_by_dataset[name]:.4f}"
                for name in dataset_names
            ),
        )
    log.info(f"Total time: {(time.time() - start_time) / 60:.1f} min")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
