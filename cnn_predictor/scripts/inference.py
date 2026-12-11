"""Inference-only script: load a checkpoint, run on a dataset split, evaluate and visualize."""
import os
import sys
import random
import pickle
import json
import argparse
import logging
from dataclasses import replace
from datetime import datetime

import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from line_detector.model import FloorplanModel
from scripts.dataset import ScanNetFloorplanDataset
from scripts.evaluate import IndoorLayoutEvaluator, SpatialLMEvaluator, print_results
from scripts.visualize import render_bev
from scripts.export_obj import write_gt_and_pred_objs, load_point_cloud
from scripts.dataset_config import prediction_kwargs, resolve_dataset_specs


def collate_fn(batch):
    result = {
        "voxel": torch.stack([s["voxel"] for s in batch]),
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


def _undo_view_transform_xy(values, batch, index, max_room_scale, resolution):
    """Return coordinates from the model's BEV frame to the source frame."""
    values = values.clone()
    if "zoom_scale" in batch:
        zoom = float(batch["zoom_scale"][index])
        if zoom > 0:
            values[..., :2] /= zoom
    if "zoom_shift_h" in batch and "zoom_shift_w" in batch:
        px_to_world = max_room_scale / float(resolution)
        values[..., 0] -= float(batch["zoom_shift_h"][index]) * px_to_world
        values[..., 1] -= float(batch["zoom_shift_w"][index]) * px_to_world
    return _undo_adaptive_rescale_xy(values, batch, index)


def _build_dataset(cfg, spec, split, log):
    pkl_path = spec.train_pkl if split == "train" else spec.val_pkl
    quantile_sample_size = int(cfg["voxel"].get("quantile_sample_size", 100000))
    n_height_quantiles = cfg.get("model", {}).get(
        "height_pred", {}
    ).get("n_q_feats", 30)
    ar_cfg = cfg.get("augmentation", {}).get("adaptive_rescale", {})
    infer_ar_cfg = None
    if ar_cfg.get("enabled", False):
        if split == "train" or ar_cfg.get("apply_on_val", True):
            infer_ar_cfg = ar_cfg

    dataset = ScanNetFloorplanDataset(
        pkl_path=pkl_path,
        points_dir=spec.points_dir,
        H=cfg["voxel"]["H"],
        W=cfg["voxel"]["W"],
        K=cfg["voxel"]["K"],
        max_room_scale=cfg["voxel"]["max_room_scale"],
        H_hires=cfg["voxel"].get("H_hires", 512),
        W_hires=cfg["voxel"].get("W_hires", 512),
        quantile_sample_size=quantile_sample_size,
        adaptive_rescale=infer_ar_cfg,
        normalize_height=cfg["voxel"].get("normalize_height"),
        n_height_quantiles=n_height_quantiles,
    )
    return dataset, pkl_path


def _select_dataset(dataset, scene_list, num_samples, split):
    if scene_list is not None:
        with open(scene_list, encoding="utf-8") as handle:
            requested = [line.strip() for line in handle if line.strip()]
        if len(requested) != len(set(requested)):
            raise ValueError(f"Duplicate scene names in {scene_list}")
        scene_to_index = {
            dataset.data_list[data_idx]["lidar_points"][
                "lidar_path"
            ].split(".")[0]: i
            for i, data_idx in enumerate(dataset.valid_indices)
        }
        missing = [name for name in requested if name not in scene_to_index]
        if missing:
            raise KeyError(
                f"{len(missing)} requested scenes unavailable in split={split}: "
                + ", ".join(missing)
            )
        return Subset(dataset, [scene_to_index[name] for name in requested])
    if num_samples > 0:
        n = min(num_samples, len(dataset))
        return Subset(dataset, list(range(n)))
    return dataset


def _make_evaluator(spec, pkl_path):
    ecfg = spec.eval
    if not pkl_path:
        raise ValueError(
            f"[{spec.name}] 3D layout PKL is required for evaluation"
        )
    if spec.name == "structured3d":
        return SpatialLMEvaluator(gt_layout_pkl=pkl_path)
    return IndoorLayoutEvaluator(
        dist_thresholds=ecfg["dist_thresholds"],
        gt_layout_pkl=pkl_path,
    )


def _evaluate_one(
    model, dataset, spec, pkl_path, device, output_dir, args, log,
    skip_metrics=False,
):
    ecfg = spec.eval
    if not model._height_enabled:
        raise ValueError(
            "evaluation requires model.height_pred.enabled=true"
        )
    pred_kwargs = prediction_kwargs(ecfg)
    evaluator = None if skip_metrics else _make_evaluator(spec, pkl_path)
    pred_kwargs = prediction_kwargs(ecfg)
    loader = DataLoader(
        dataset, batch_size=16, shuffle=False, num_workers=4,
        collate_fn=collate_fn, pin_memory=True,
    )

    all_scenes = []
    all_pred_quads = []
    all_pred_scores = []
    all_gt_quads = []

    log.info(
        "[%s] inference on %d scenes; score_threshold=%.3f",
        spec.name, len(dataset), pred_kwargs["score_thr"],
    )
    with torch.no_grad():
        for batch in loader:
            voxel = batch["voxel"].to(device)
            voxel_hires = (
                batch["voxel_hires"].to(device)
                if "voxel_hires" in batch else None
            )
            height_quantiles = (
                batch["height_quantiles"].to(device)
                if "height_quantiles" in batch else None
            )
            results = model.predict_walls_3d(
                voxel,
                voxel_hires=voxel_hires,
                height_quantiles=height_quantiles,
                **pred_kwargs,
            )
            for i, (quads, _lines_world, _scores) in enumerate(results):
                quads = _undo_view_transform_xy(
                    quads, batch, i, model.max_room_scale, model.resolution
                )
                all_pred_scores.append(_scores.detach().cpu().numpy())
                all_pred_quads.append(quads.cpu().numpy())
                all_scenes.append(batch["scene_name"][i])

    metrics = None
    if not skip_metrics:
        metrics = evaluator.evaluate_quads3d_dataset(
            all_pred_quads, all_scene_names=all_scenes
        )
        for threshold in sorted(metrics):
            values = metrics[threshold]
            log.info(
                "[%s] thr=%.2fm | P=%.4f R=%.4f F1=%.4f",
                spec.name, threshold, values["precision"],
                values["recall"], values["f1"],
            )
        print(f"Dataset: {spec.name}")
        print_results(metrics)
    if getattr(args, "export_objects_json", False):
        payload = {}
        for i, name in enumerate(all_scenes):
            payload[name] = {"wall": {"quads_3d": all_pred_quads[i].tolist(), "scores": all_pred_scores[i].tolist()}}
        with open(os.path.join(output_dir, "objects.json"), "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    if args.export_request_json:
        request = {
            name: np.asarray(quads, dtype=np.float64).tolist()
            for name, quads in zip(all_scenes, all_pred_quads)
        }
        with open(
            os.path.join(output_dir, "request.json"), "w", encoding="utf-8"
        ) as handle:
            json.dump(request, handle, indent=2)

    if args.export_predictions_with_confidences_json or skip_metrics:
        if not (len(all_scenes) == len(all_pred_quads) == len(all_pred_scores)):
            raise RuntimeError("Prediction wall/confidence collection is misaligned")
        payload = {}
        for name, quads, scores in zip(
            all_scenes, all_pred_quads, all_pred_scores
        ):
            if len(quads) != len(scores):
                raise RuntimeError(
                    f"{name}: {len(quads)} walls but {len(scores)} confidences"
                )
            payload[name] = {
                "walls": np.asarray(quads, dtype=np.float64).tolist(),
                "confidences": np.asarray(scores, dtype=np.float64).tolist(),
            }
        path = os.path.join(output_dir, "predictions_with_confidences.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        log.info("Saved predictions with confidences: %s", path)

    if args.visualize and not skip_metrics:
        viz_dir = os.path.join(output_dir, "visualizations")
        for i, scene_name in enumerate(all_scenes):
            sample = dataset[i]
            render_bev(
                all_gt_quads[i][:, :2, :2],
                all_pred_quads[i][:, :2, :2],
                sample["voxel"].shape[0],
                sample["voxel"].shape[1],
                title=(
                    f"{scene_name} "
                    f"(pred={len(all_pred_quads[i])}, gt={len(all_gt_quads[i])})"
                ),
                save_path=os.path.join(viz_dir, f"{scene_name}.png"),
                match_threshold_px=(
                    ecfg["dist_thresholds"][-1]
                    * sample["voxel"].shape[0]
                    / model.max_room_scale
                ),
                normalize_scene=False,
            )

    if args.export_obj and not skip_metrics:
        obj_dir = os.path.join(output_dir, "obj")
        with open(pkl_path, "rb") as handle:
            pkl_info = pickle.load(handle)
        scene_to_info = {
            item["lidar_points"]["lidar_path"].split(".")[0]: item
            for item in pkl_info["data_list"]
        }
        for i, scene_name in enumerate(all_scenes):
            item = scene_to_info.get(scene_name)
            if item is None:
                log.warning("[%s] %s missing from PKL", spec.name, scene_name)
                continue
            axis_mat = np.array(item["axis_align_matrix"]).reshape(4, 4)
            xyz, rgb = load_point_cloud(
                scene_name, spec.points_dir, axis_mat
            )
            write_gt_and_pred_objs(
                os.path.join(obj_dir, f"{scene_name}_gt_walls.obj"),
                os.path.join(obj_dir, f"{scene_name}_pred_walls.obj"),
                xyz,
                rgb,
                all_gt_quads[i],
                all_pred_quads[i],
                match_threshold=ecfg["dist_thresholds"][-1],
                points_path=os.path.join(
                    obj_dir, f"{scene_name}_points.obj"
                ),
            )
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Floorplan inference & evaluation")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--checkpoint", required=True, help="Path to .pth weights")
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--num-samples", type=int, default=0)
    parser.add_argument("--scene-list", default=None)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--export-obj", action="store_true")
    parser.add_argument("--export-request-json", action="store_true")
    parser.add_argument("--export-objects-json", action="store_true")
    parser.add_argument(
        "--export-predictions-with-confidences-json",
        action="store_true",
        help="Write 3D predictions plus aligned confidences per scene.",
    )
    parser.add_argument(
        "--skip-metrics",
        action="store_true",
        help="Run inference only: skip GT loading and metric computation; "
        "predictions_with_confidences.json is always saved.",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--dataset",
        default=None,
        help="Evaluate only one configured dataset by name.",
    )
    parser.add_argument(
        "--points-dir",
        default=None,
        help="Override points_dir when evaluating exactly one dataset.",
    )
    parser.add_argument(
        "--center-scene-com",
        action="store_true",
        help=(
            "Translate every raw point cloud by its XY point-mean before "
            "voxelization and undo the transform on predictions."
        ),
    )
    args = parser.parse_args()

    with open(args.config) as handle:
        cfg = yaml.safe_load(handle)
    if args.center_scene_com:
        adaptive_cfg = cfg.setdefault("augmentation", {}).setdefault(
            "adaptive_rescale", {}
        )
        adaptive_cfg["enabled"] = True
        adaptive_cfg["apply_on_val"] = True
        adaptive_cfg["center_mode"] = "point_mean_always"
    specs = resolve_dataset_specs(cfg, split=args.split)
    if args.dataset is not None:
        matching = [spec for spec in specs if spec.name == args.dataset]
        if not matching:
            available = ", ".join(spec.name for spec in specs)
            raise ValueError(
                f"Unknown --dataset {args.dataset!r}; configured datasets: {available}"
            )
        specs = matching
    if args.points_dir is not None:
        if len(specs) != 1:
            raise ValueError("--points-dir requires exactly one active dataset")
        specs = [replace(specs[0], points_dir=args.points_dir)]
    if len(specs) > 1 and args.scene_list is not None:
        raise ValueError("--scene-list is supported only for one active dataset")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = (
        args.output_dir
        if args.output_dir is not None
        else os.path.join(cfg["output_dir"], f"infer_{timestamp}")
    )
    os.makedirs(out_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-5s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(os.path.join(out_dir, "inference.log")),
            logging.StreamHandler(),
        ],
    )
    log = logging.getLogger(__name__)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    datasets = {}
    metadata = {}
    signatures = {}
    for spec in specs:
        dataset, pkl_path = _build_dataset(
            cfg, spec, args.split, log
        )
        dataset = _select_dataset(
            dataset, args.scene_list, args.num_samples, args.split
        )
        datasets[spec.name] = dataset
        metadata[spec.name] = pkl_path
        sample = dataset[0]
        signatures[spec.name] = {
            "voxel": tuple(sample["voxel"].shape),
            "voxel_hires": (
                tuple(sample["voxel_hires"].shape)
                if "voxel_hires" in sample else None
            ),
            "height_quantiles": (
                tuple(sample["height_quantiles"].shape)
                if "height_quantiles" in sample else None
            ),
        }

    reference_name = specs[0].name
    reference = signatures[reference_name]
    for name, signature in signatures.items():
        if signature != reference:
            raise ValueError(
                f"Incompatible dataset sample shapes: "
                f"{reference_name}={reference}, {name}={signature}"
            )
    cfg["voxel"]["K"] = int(reference["voxel"][-1])

    model = FloorplanModel(cfg).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state)
    model.eval()
    log.info(
        "Loaded model once; datasets=%s; device=%s",
        ",".join(spec.name for spec in specs), device,
    )

    all_metrics = {}
    for spec in specs:
        dataset_out = (
            os.path.join(out_dir, spec.name) if len(specs) > 1 else out_dir
        )
        os.makedirs(dataset_out, exist_ok=True)
        pkl_path = metadata[spec.name]
        all_metrics[spec.name] = _evaluate_one(
            model,
            datasets[spec.name],
            spec,
            pkl_path,
            device,
            dataset_out,
            args,
            log,
            skip_metrics=args.skip_metrics,
        )

    if args.skip_metrics:
        log.info("skip-metrics: predictions written, metrics skipped")
        return
    if len(specs) == 1:
        payload = {
            str(threshold): values
            for threshold, values in all_metrics[specs[0].name].items()
        }
    else:
        payload = {
            name: {
                str(threshold): values
                for threshold, values in metrics.items()
            }
            for name, metrics in all_metrics.items()
        }
    if not args.skip_metrics:
        with open(
            os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8"
        ) as handle:
            json.dump(payload, handle, indent=2)


if __name__ == "__main__":
    main()
