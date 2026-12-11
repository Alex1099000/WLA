#!/usr/bin/env python3
"""Evaluate runner.py wall_candidates with the LayoutAgent layout F1 protocol.

This is intentionally self-contained: it does not import from LayoutAgent, but
it mirrors LayoutAgent/scripts/eval_layout_metrics.py and
layout_agent.eval.layout_f1 for metric computation.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import pickle
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from indoor_eval import compute_F1, get_tp_fp_single_scan
from tools.scene_ids import try_extract_scene_id


DEFAULT_DIST_THR = 0.4
GT_DEGENERATE_Z_PAD_M = 0.01  # 1 cm; used when GT wall z_min >= z_max
DEFAULT_GT_DIR = Path("scannet_json_v2")
DEFAULT_MESH_DIR = Path("test_aligned_scenes")
DEFAULT_S3DIS_MESH_DIR = Path("s3dis_aligned_scenes")
DEFAULT_S3DIS_GT_DIR = Path("s3dis_json_v2")
DEFAULT_LAYOUT_PKL = Path("data/scannet_infos_val_layout.pkl")
DEFAULT_S3DIS_LAYOUT_PKL = DEFAULT_S3DIS_GT_DIR / "s3dis_infos_layout.pkl"
# Copied into the repo from the path the sweeps used, so the tables stop depending on another
# user's home directory: .../koodiazhnyi/floorplan/output_height_pred_multi_raw/
# inference_best_s3dis_s3dis_json_confidences_20260908/predictions_with_confidences.json
DEFAULT_S3DIS_BASELINE_PREDS = Path("baselines/tun3d_s3dis_predictions_with_confidences.json")
DEFAULT_ARKIT_MESH_DIR = Path("arkit_aligned_scenes")
DEFAULT_ARKIT_GT_DIR = Path("arkit_json_v2")
DEFAULT_ARKIT_LAYOUT_PKL = DEFAULT_ARKIT_GT_DIR / "arkit_infos_layout.pkl"
# Same, from .../koodiazhnyi/TUN3D/recognition/work_dirs/tun3d_arkitscenes/
# inference_20260922_legacy_joint_q2_scores/predictions.json
DEFAULT_ARKIT_BASELINE_PREDS = Path("baselines/tun3d_arkit_predictions.json")
DEFAULT_Z_Q99_JSON = Path("data/z_q99.json")
SCENE_ID_RE = re.compile(r"(scene\d{4}_\d{2}|Area_[1-6]_[A-Za-z]+_\d+|scene_\d+)")
_LAYOUT_PKL_INDEX: dict[str, dict[str, dict[str, Any]]] = {}
_BASELINE_PREDS_INDEX: dict[str, dict[str, Any]] = {}
_Z_Q99_INDEX: dict[str, dict[str, float]] = {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Layout F1 vs GT for one runner.py run directory.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="runner.py run directory.",
    )
    parser.add_argument(
        "--scene-id",
        type=str,
        help="Override scene id. Defaults to trajectory.json mesh_path.",
    )
    parser.add_argument(
        "--gt-json",
        type=Path,
        default=DEFAULT_GT_DIR,
        help=(
            "GT *_layout.json file or directory "
            "(scannet_json_v2, s3dis_json_v2, or arkit_json_v2)."
        ),
    )
    parser.add_argument(
        "--compare-baseline",
        action="store_true",
        help="Also score model_baseline: S3DIS JSON preds, or pred_layout_verts in ScanNet GT.",
    )
    parser.add_argument(
        "--baseline-preds",
        type=Path,
        default=DEFAULT_S3DIS_BASELINE_PREDS,
        help=(
            "External model_baseline predictions: either {scene_id: {walls: [...]}} or a "
            "list of {scene_id, layout_verts} records. Used when the scene is present. "
            f"S3DIS default: {DEFAULT_S3DIS_BASELINE_PREDS}. "
            f"ARKit: {DEFAULT_ARKIT_BASELINE_PREDS}."
        ),
    )
    parser.add_argument("--dist-thr", type=float, default=DEFAULT_DIST_THR)
    parser.add_argument(
        "--count-floor-and-ceiling",
        "--floor-ceiling",
        dest="floor_ceiling",
        action="store_true",
        help=(
            "Use TUN3D indoor_layout_eval with floor/ceiling. "
            "GT comes from --layout-pkl, or from --gt-json if that pickle has no scene."
        ),
    )
    parser.add_argument(
        "--layout-pkl",
        type=Path,
        default=DEFAULT_LAYOUT_PKL,
        help=(
            "Layout pickle used when --count-floor-and-ceiling is set. "
            f"S3DIS: {DEFAULT_S3DIS_LAYOUT_PKL}. ARKit: {DEFAULT_ARKIT_LAYOUT_PKL}."
        ),
    )
    parser.add_argument(
        "--ignore-z",
        action="store_true",
        help="Match walls using only the two lower vertices in XY; this is not the original LayoutAgent 3D protocol.",
    )
    parser.add_argument(
        "--z_q99",
        "--z-q99",
        dest="z_q99",
        action="store_true",
        help=(
            "For metrics, replace the top two corners' z of every wall quad predicted by "
            "the run with the precomputed 99th percentile of the scene point cloud. GT and "
            "model_baseline are left as-is. Applies to the 3d and floor/ceiling protocols; "
            "a no-op with --ignore-z."
        ),
    )
    parser.add_argument(
        "--z-q99-json",
        type=Path,
        default=DEFAULT_Z_Q99_JSON,
        help=f"JSON with per-scene z_q99 values. Default: {DEFAULT_Z_Q99_JSON}.",
    )
    parser.add_argument(
        "--exclude-cardboard-partitions",
        action="store_true",
        help=(
            "Drop walls typed cardboard_partition from GT (a prediction on one becomes a "
            "false positive). Needs a GT file with wall_types, e.g. manual_layout_gt/*.json."
        ),
    )
    parser.add_argument("--out", type=Path, help="Write metrics JSON here")
    parser.add_argument("--csv", type=Path, help="Write flat metrics CSV here")
    parser.add_argument(
        "--viz-img",
        type=Path,
        help="Write one GT-vs-pred top-down PNG to this file.",
    )
    args = parser.parse_args(argv)
    if args.ignore_z and args.floor_ceiling:
        raise SystemExit("--ignore-z cannot be combined with --floor-ceiling")
    try:
        z_q99_table = load_z_q99_table(args.z_q99_json) if args.z_q99 else None
    except EvaluationSkip as exc:
        raise SystemExit(str(exc)) from exc

    try:
        results = eval_run_dir(
            args.run_dir,
            gt_json=args.gt_json,
            scene_id_override=args.scene_id,
            dist_thr=args.dist_thr,
            floor_ceiling=args.floor_ceiling,
            compare_baseline=args.compare_baseline,
            viz_img=args.viz_img,
            ignore_z=args.ignore_z,
            layout_pkl=args.layout_pkl,
            baseline_preds=args.baseline_preds,
            z_q99_table=z_q99_table,
            exclude_wall_types=(CARDBOARD_PARTITION,) if args.exclude_cardboard_partitions else (),
        )
    except EvaluationSkip as exc:
        raise SystemExit(str(exc)) from exc

    _print_results(results, dist_thr=args.dist_thr)
    if args.out:
        _write_json(
            args.out,
            {
                "scene_id": results[0]["scene_id"],
                "dist_thr": args.dist_thr,
                "metric_protocol": _metric_protocol(args.ignore_z, args.floor_ceiling),
                "z_q99": bool(z_q99_table) and not args.ignore_z,
                "z_q99_json": str(args.z_q99_json) if z_q99_table else None,
                "results": results,
            },
        )
    if args.csv:
        _write_csv(args.csv, results)

    return 0


def eval_run_dir(
    run_dir: Path,
    *,
    gt_json: Path,
    scene_id_override: str | None,
    dist_thr: float,
    floor_ceiling: bool,
    compare_baseline: bool,
    viz_img: Path | None,
    ignore_z: bool = False,
    layout_pkl: Path | None = None,
    baseline_preds: Path | None = None,
    z_q99_table: dict[str, float] | None = None,
    exclude_wall_types: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    if ignore_z and floor_ceiling:
        raise EvaluationSkip("ignore_z cannot be combined with floor_ceiling")
    run_dir = run_dir.resolve()
    trajectory_path = run_dir / "trajectory.json"
    trajectory = _read_json_object(trajectory_path)
    scene_id = scene_id_override or _scene_id_from_trajectory(trajectory)
    if scene_id is None:
        raise EvaluationSkip(f"could not infer scene id from {trajectory_path}")

    gt_path = _resolve_gt_path(gt_json, scene_id)
    if floor_ceiling:
        pkl_path = layout_pkl if layout_pkl is not None else DEFAULT_LAYOUT_PKL
        try:
            gt_scene_id, gt_annos = load_pkl_gt_annos(pkl_path, scene_id)
            gt_ref = str(pkl_path)
        except EvaluationSkip:
            if not gt_path.is_file():
                raise EvaluationSkip(
                    f"floor/ceiling GT missing for {scene_id}: tried {pkl_path} and {gt_path}"
                )
            gt_scene_id, gt_annos = load_gt_annos(
                gt_path, scene_id, exclude_wall_types=exclude_wall_types
            )
            if not gt_annos.get("horizontal_quads"):
                raise EvaluationSkip(
                    f"{gt_path} has no horizontal_quads; needed for --count-floor-and-ceiling"
                )
            gt_ref = str(gt_path)
    else:
        if not gt_path.is_file():
            raise EvaluationSkip(f"missing GT layout: {gt_path}")
        gt_scene_id, gt_annos = load_gt_annos(
            gt_path, scene_id, exclude_wall_types=exclude_wall_types
        )
        gt_ref = str(gt_path)

    candidates_path = _wall_candidates_path(run_dir, trajectory)
    pred_annos = annos_from_wall_candidates(candidates_path)
    if not pred_annos["layout_verts"]:
        raise EvaluationSkip(f"no accepted walls in {candidates_path}")

    # The run's own predictions only: GT walls, GT floor/ceiling quads and
    # model_baseline are never touched.
    # z_q99 only changes the top corners' z, so it is a no-op under ignore_z.
    z_used = _z_q99_value(z_q99_table, gt_scene_id, ignore_z=ignore_z)
    pred_eval = pred_annos if z_used is None else clamp_annos_z_max(pred_annos, z_used)

    metrics = run_layout_f1(
        gt_annos,
        pred_eval,
        dist_thr=dist_thr,
        floor_ceiling=floor_ceiling,
        ignore_z=ignore_z,
    )
    rows = [
        {
            "scene_id": gt_scene_id,
            "tag": run_dir.name,
            "pred_path": str(candidates_path),
            "gt_json": gt_ref,
            "metric_protocol": _metric_protocol(ignore_z, floor_ceiling=floor_ceiling),
            **metrics,
        }
    ]
    if z_used is not None:
        rows[0]["z_q99"] = z_used
    if exclude_wall_types:
        rows[0]["gt_excluded_wall_types"] = list(exclude_wall_types)
        rows[0]["n_gt_excluded"] = gt_annos.get("n_gt_excluded", 0)
    if viz_img is not None:
        try:
            viz_path = _write_topdown_comparison(
                viz_img,
                scene_id=gt_scene_id,
                tag=run_dir.name,
                mesh_path=_mesh_path_from_trajectory(trajectory, scene_id=gt_scene_id),
                gt_annos=gt_annos,
                pred_annos=pred_annos,
                dist_thr=dist_thr,
                metrics=metrics,
                ignore_z=ignore_z,
            )
            rows[0]["viz_path"] = str(viz_path)
        except EvaluationSkip as exc:
            rows[0]["viz_error"] = str(exc)

    if compare_baseline:
        baseline = _model_baseline_row(
            scene_id=scene_id,
            gt_scene_id=gt_scene_id,
            gt_annos=gt_annos,
            gt_path=gt_path,
            gt_ref=gt_ref,
            dist_thr=dist_thr,
            floor_ceiling=floor_ceiling,
            ignore_z=ignore_z,
            baseline_preds=baseline_preds,
        )
        if baseline is not None:
            if exclude_wall_types:
                baseline["gt_excluded_wall_types"] = list(exclude_wall_types)
                baseline["n_gt_excluded"] = gt_annos.get("n_gt_excluded", 0)
            rows.append(baseline)
    return rows


def _model_baseline_row(
    *,
    scene_id: str,
    gt_scene_id: str,
    gt_annos: dict[str, Any],
    gt_path: Path,
    gt_ref: str,
    dist_thr: float,
    floor_ceiling: bool,
    ignore_z: bool,
    baseline_preds: Path | None,
) -> dict[str, Any] | None:
    loaded = load_external_baseline_annos(
        baseline_preds if baseline_preds is not None else DEFAULT_S3DIS_BASELINE_PREDS,
        scene_id,
    )
    if loaded is None and gt_path.is_file() and "pred_layout_verts" in _read_json_object(gt_path):
        _, baseline_annos = load_scannet_annos(gt_path, "pred_layout_verts")
        pred_path = str(gt_path)
    elif loaded is not None:
        baseline_annos, pred_path = loaded
    else:
        return None
    # model_baseline is scored on its own quads: z_q99 applies to the run's
    # predictions only, so the reference number stays comparable across runs.
    baseline = run_layout_f1(
        gt_annos,
        baseline_annos,
        dist_thr=dist_thr,
        floor_ceiling=floor_ceiling,
        ignore_z=ignore_z,
    )
    return {
        "scene_id": gt_scene_id,
        "tag": "model_baseline",
        "pred_path": pred_path,
        "gt_json": gt_ref,
        "metric_protocol": _metric_protocol(ignore_z, floor_ceiling=floor_ceiling),
        **baseline,
    }


def _z_q99_value(
    table: dict[str, float] | None, scene_id: str, *, ignore_z: bool
) -> float | None:
    if table is None or ignore_z:
        return None
    return z_q99_for_scene(table, scene_id)


def load_external_baseline_annos(preds_path: Path, scene_id: str) -> tuple[dict[str, Any], str] | None:
    if not preds_path.is_file():
        return None
    payload = _baseline_preds_index(preds_path).get(scene_id)
    if payload is None:
        return None
    if isinstance(payload, dict):
        walls = payload.get("walls")
        if walls is None:
            walls = payload.get("layout_verts") or payload.get("pred_layout_verts") or []
    elif isinstance(payload, list):
        walls = payload
    else:
        return None
    quads = _layout_verts(walls, f"{preds_path}[{scene_id}]") if walls else []
    return (
        {"layout_verts": quads, "horizontal_quads": [], "overall_quads": len(quads)},
        str(preds_path),
    )


def _baseline_preds_index(preds_path: Path) -> dict[str, Any]:
    key = str(preds_path.resolve())
    cached = _BASELINE_PREDS_INDEX.get(key)
    if cached is not None:
        return cached
    data = _read_baseline_preds(preds_path)
    _BASELINE_PREDS_INDEX[key] = data
    return data


def _read_baseline_preds(preds_path: Path) -> dict[str, Any]:
    """Accept both the {scene_id: {...}} shape and TUN3D's list of per-scene records."""

    try:
        data = json.loads(preds_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise EvaluationSkip(f"missing file: {preds_path}") from exc
    except json.JSONDecodeError as exc:
        raise EvaluationSkip(f"{preds_path} is invalid JSON: {exc}") from exc
    if isinstance(data, dict):
        return data
    if isinstance(data, list):
        index: dict[str, Any] = {}
        for record in data:
            if not isinstance(record, dict):
                continue
            scene_id = record.get("scene_id")
            if isinstance(scene_id, str) and scene_id:
                index[scene_id] = record
        return index
    raise EvaluationSkip(f"{preds_path} must contain a JSON object or a list of records")


def load_z_q99_table(path: Path | None = None) -> dict[str, float]:
    """{scene_id: z} table of per-scene 99th percentile vertex Z."""

    json_path = Path(path) if path is not None else DEFAULT_Z_Q99_JSON
    key = str(json_path)
    cached = _Z_Q99_INDEX.get(key)
    if cached is not None:
        return cached
    data = _read_json_object(json_path)
    raw = data.get("values") if isinstance(data.get("values"), dict) else data
    table: dict[str, float] = {}
    for scene_id, value in raw.items():
        if scene_id in {"description", "quantile", "values"}:
            continue
        table[str(scene_id)] = _float_value(value, f"{json_path}[{scene_id}]")
    if not table:
        raise EvaluationSkip(f"z_q99 table is empty: {json_path}")
    _Z_Q99_INDEX[key] = table
    return table


def z_q99_for_scene(table: dict[str, float], scene_id: str) -> float:
    if scene_id not in table:
        raise EvaluationSkip(f"z_q99 is missing for scene {scene_id}")
    return table[scene_id]


def clamp_quads_z_max(quads: Any, z_max: float) -> list[list[list[float]]]:
    """Replace the top two corners' z with z_max. Bottom corners stay as-is."""

    clamped: list[list[list[float]]] = []
    for quad in _layout_verts(quads, "layout_verts"):
        item = [list(point) for point in quad]
        item[2][2] = float(z_max)
        item[3][2] = float(z_max)
        clamped.append(item)
    return clamped


def clamp_annos_z_max(annos: dict[str, Any], z_max: float) -> dict[str, Any]:
    return {**annos, "layout_verts": clamp_quads_z_max(annos.get("layout_verts") or [], z_max)}


def annos_from_wall_candidates(candidates_path: Path) -> dict[str, Any]:
    payload = _read_json_object(candidates_path)
    walls = payload.get("walls")
    if not isinstance(walls, list):
        raise EvaluationSkip(f"{candidates_path} field 'walls' must be a list")

    unresolved: list[str] = []
    invalid: list[str] = []
    quads: list[list[list[float]]] = []
    for index, item in enumerate(walls):
        if not isinstance(item, dict):
            invalid.append(f"wall at index {index} is not an object")
            continue

        wall_id = str(item.get("wall_id") or f"wall_{index}")
        status = item.get("status")
        if status in {"candidate", "need_check"}:
            unresolved.append(wall_id)
            continue
        if status == "rejected":
            continue
        if status != "accepted":
            invalid.append(f"{wall_id}: unknown status {status!r}")
            continue

        try:
            quads.append(_quad_from_accepted_candidate(item, index=index))
        except ValueError as exc:
            invalid.append(f"{wall_id}: {exc}")

    if unresolved:
        raise EvaluationSkip(
            "wall_candidates.json has unresolved walls; accept or reject every candidate before evaluation: "
            + ", ".join(unresolved)
        )
    if invalid:
        raise EvaluationSkip("wall_candidates.json has invalid accepted wall records: " + "; ".join(invalid))

    return {"layout_verts": quads, "horizontal_quads": [], "overall_quads": len(quads)}


_SPATIALLM_WALL_RE = re.compile(r"^\s*wall[^=\n]*=\s*Wall\(\s*([^)]+?)\s*\)\s*$", re.IGNORECASE | re.MULTILINE)
_SCENESCRIPT_NUMBER = r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
_SCENESCRIPT_FIELDS = ("a_x", "a_y", "a_z", "b_x", "b_y", "b_z", "height")


def annos_from_layout_txt(path: Path, *, drop_degenerate: bool) -> dict[str, Any]:
    """Read a SceneScript or a SpatialLM wall listing, whichever the file holds.

    Both write one wall per line as two endpoints plus a height:
    `make_wall, id=0, a_x=.., a_y=.., a_z=.., b_x=.., b_y=.., b_z=.., height=..` and
    `wall_0=Wall(ax, ay, az, bx, by, bz, height, thickness)`. Everything else in the file
    (doors, windows, boxes) is ignored.

    ``drop_degenerate`` skips walls whose two endpoints share an XY position. The two
    projects' own eval kits differ here — SpatialLM's drops them, SceneScript's keeps them —
    and matching each one is what reproduces the numbers in README section 5.
    """

    text = path.read_text(encoding="utf-8")
    rows: list[tuple[float, ...]] = []
    for line in text.splitlines():
        if line.lstrip().startswith("make_wall"):
            fields = dict(re.findall(r"(\w+)=(" + _SCENESCRIPT_NUMBER + ")", line))
            if all(key in fields for key in _SCENESCRIPT_FIELDS):
                rows.append(tuple(float(fields[key]) for key in _SCENESCRIPT_FIELDS))
    if not rows:
        for match in _SPATIALLM_WALL_RE.finditer(text):
            values = [float(part) for part in match.group(1).split(",") if part.strip()]
            if len(values) >= 7:
                rows.append(tuple(values[:7]))

    quads: list[list[list[float]]] = []
    for ax, ay, az, bx, by, bz, height in rows:
        if drop_degenerate and ax == bx and ay == by:
            continue
        quads.append([[ax, ay, az], [bx, by, bz], [ax, ay, az + height], [bx, by, bz + height]])
    return {"layout_verts": quads, "horizontal_quads": [], "overall_quads": len(quads)}


def _quad_from_accepted_candidate(candidate: dict[str, Any], *, index: int) -> list[list[float]]:
    wall_id = str(candidate.get("wall_id") or f"wall_{index}")
    estimate = candidate.get("best_estimate")
    if not isinstance(estimate, dict):
        raise ValueError("accepted wall must include best_estimate object")
    left, right = _best_estimate_endpoints(estimate)
    z_min = _required_float(estimate, "z_min")
    z_max = _required_float(estimate, "z_max")
    if z_min >= z_max:
        raise ValueError(f"{wall_id} z_min must be smaller than z_max")
    return [
        [left[0], left[1], z_min],
        [right[0], right[1], z_min],
        [left[0], left[1], z_max],
        [right[0], right[1], z_max],
    ]


def _best_estimate_endpoints(best_estimate: dict[str, Any]) -> tuple[list[float], list[float]]:
    if "endpoints" in best_estimate:
        endpoints = best_estimate["endpoints"]
        if not isinstance(endpoints, list) or len(endpoints) != 2:
            raise ValueError("best_estimate.endpoints must be a two-point list")
        return _xy_point(endpoints[0], "best_estimate.endpoints[0]"), _xy_point(
            endpoints[1],
            "best_estimate.endpoints[1]",
        )
    if "left" in best_estimate and "right" in best_estimate:
        return _xy_point(best_estimate["left"], "best_estimate.left"), _xy_point(
            best_estimate["right"],
            "best_estimate.right",
        )
    raise ValueError("accepted wall best_estimate must include endpoints or left/right")


CARDBOARD_PARTITION = "cardboard_partition"


def load_gt_annos(
    layout_json: Path,
    scene_id: str | None = None,
    *,
    exclude_wall_types: tuple[str, ...] = (),
) -> tuple[str, dict[str, Any]]:
    """Load GT walls from a per-scene ``*_layout.json`` or a multi-scene GT file.

    A multi-scene file (``{"metainfo": ..., "scenes": {scene_id: {...}}}``, written by
    scripts/export_manual_layout_gt.py) needs ``scene_id``. Walls whose ``wall_types``
    entry is in ``exclude_wall_types`` are dropped from GT; files without
    ``wall_types`` are returned unchanged.
    """
    data = _read_json_object(layout_json)
    scenes = data.get("scenes")
    if not isinstance(scenes, dict):
        gt_scene_id, annos = load_scannet_annos(layout_json, "gt_layout_verts")
        return gt_scene_id, _drop_gt_wall_types(annos, data, exclude_wall_types, layout_json)
    if scene_id is None:
        raise EvaluationSkip(f"{layout_json} holds several scenes; a scene id is required")
    entry = scenes.get(scene_id)
    if not isinstance(entry, dict):
        raise EvaluationSkip(f"scene {scene_id!r} is not in GT file {layout_json}")
    if "gt_layout_verts" not in entry:
        raise EvaluationSkip(f"'gt_layout_verts' not in {layout_json}[{scene_id}]")
    source = f"{layout_json}[{scene_id}]"
    quads = [
        _pad_degenerate_gt_wall_z(quad)
        for quad in _layout_verts(entry["gt_layout_verts"], f"{source}.gt_layout_verts")
    ]
    annos = {
        "layout_verts": quads,
        "horizontal_quads": _optional_layout_verts(
            entry.get("horizontal_quads") or [], f"{source}.horizontal_quads"
        ),
        "overall_quads": int(entry["n_quads_eval"]) if "n_quads_eval" in entry else len(quads),
    }
    return scene_id, _drop_gt_wall_types(annos, entry, exclude_wall_types, source)


def _drop_gt_wall_types(
    annos: dict[str, Any],
    record: dict[str, Any],
    exclude_wall_types: tuple[str, ...],
    source: Any,
) -> dict[str, Any]:
    wall_types = record.get("wall_types")
    if not exclude_wall_types or wall_types is None:
        return annos
    if not isinstance(wall_types, list) or len(wall_types) != len(annos["layout_verts"]):
        raise EvaluationSkip(f"{source}: wall_types must be a list parallel to gt_layout_verts")
    keep = [wall_type not in exclude_wall_types for wall_type in wall_types]
    dropped = keep.count(False)
    return {
        **annos,
        "layout_verts": [quad for quad, kept in zip(annos["layout_verts"], keep) if kept],
        "overall_quads": annos["overall_quads"] - dropped,
        "n_gt_excluded": dropped,
    }


def load_scannet_annos(layout_json: Path, verts_key: str) -> tuple[str, dict[str, Any]]:
    data = _read_json_object(layout_json)
    scene_id = data.get("scene_id", layout_json.stem.replace("_layout", ""))
    if not isinstance(scene_id, str):
        raise EvaluationSkip(f"{layout_json} scene_id must be a string")
    if verts_key not in data:
        raise EvaluationSkip(f"{verts_key!r} not in {layout_json}")
    quads = _layout_verts(data[verts_key], verts_key)
    if verts_key == "gt_layout_verts":
        quads = [_pad_degenerate_gt_wall_z(quad) for quad in quads]
    horizontal = _optional_layout_verts(
        data.get("horizontal_quads") or [],
        f"{layout_json}.horizontal_quads",
    )
    if "n_quads_eval" in data:
        overall_quads = int(data["n_quads_eval"])
    else:
        overall_quads = len(quads)
    return (
        scene_id,
        {
            "layout_verts": quads,
            "horizontal_quads": horizontal,
            "overall_quads": overall_quads,
        },
    )


def load_pkl_gt_annos(layout_pkl: Path, scene_id: str) -> tuple[str, dict[str, Any]]:
    item = _layout_pkl_item(layout_pkl, scene_id)
    walls = item.get("layout_verts") or []
    if not walls:
        raise EvaluationSkip(f"pkl GT has no layout_verts for {scene_id}: {layout_pkl}")
    if "n_quads_eval" not in item:
        raise EvaluationSkip(f"pkl GT is missing n_quads_eval for {scene_id}: {layout_pkl}")
    return (
        scene_id,
        {
            "layout_verts": [
                _pad_degenerate_gt_wall_z(quad)
                for quad in _layout_verts(walls, f"pkl[{scene_id}].layout_verts")
            ],
            "horizontal_quads": _optional_layout_verts(
                item.get("horizontal_quads") or [],
                f"pkl[{scene_id}].horizontal_quads",
            ),
            "overall_quads": int(item["n_quads_eval"]),
        },
    )


def run_layout_f1(
    gt_annos: dict[str, Any],
    pred_annos: dict[str, Any],
    *,
    dist_thr: float = DEFAULT_DIST_THR,
    floor_ceiling: bool = False,
    ignore_z: bool = False,
) -> dict[str, Any]:
    if ignore_z and floor_ceiling:
        raise EvaluationSkip("ignore_z cannot be combined with floor_ceiling")
    if floor_ceiling:
        counts = get_tp_fp_single_scan(
            {
                "layout_verts": _quads_to_numpy(gt_annos["layout_verts"]),
                "horizontal_quads": _quads_to_numpy(gt_annos.get("horizontal_quads") or []),
                "overall_quads": int(gt_annos["overall_quads"]),
            },
            {"layout_verts": _quads_to_numpy(pred_annos["layout_verts"])},
            dist_thr,
            count_floor_and_ceiling=True,
        )
        metrics = compute_F1(counts["tp"], counts["fp"], counts["npos"])
        return {
            "dist_thr": dist_thr,
            "precision": metrics["p"],
            "recall": metrics["r"],
            "f1": metrics["f1"],
            "tp": counts["tp"],
            "fp": counts["fp"],
            "npos": counts["npos"],
            "n_gt_walls": len(gt_annos["layout_verts"]),
            "n_pred_walls": len(pred_annos["layout_verts"]),
        }
    counts = _get_tp_fp_single_scan(
        gt_annos,
        pred_annos,
        dist_thr,
        count_floor_and_ceiling=False,
        ignore_z=ignore_z,
    )
    metrics = _compute_f1(counts["tp"], counts["fp"], counts["npos"])
    return {
        "dist_thr": dist_thr,
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "tp": counts["tp"],
        "fp": counts["fp"],
        "npos": counts["npos"],
        "n_gt_walls": len(gt_annos["layout_verts"]),
        "n_pred_walls": len(pred_annos["layout_verts"]),
    }


def _get_tp_fp_single_scan(
    scan_gt: dict[str, Any],
    scan_dt: dict[str, Any],
    thr: float,
    *,
    count_floor_and_ceiling: bool,
    ignore_z: bool,
) -> dict[str, int]:
    all_pred = scan_dt["layout_verts"]
    all_gt = list(scan_gt["layout_verts"])
    horizontal = scan_gt.get("horizontal_quads", [])
    tp = fp = 0
    # Walls-only 3d/ignore_z: npos is GT wall count. S3DIS n_quads_eval also
    # includes floor/ceiling and is used only by --count-floor-and-ceiling.
    npos = int(scan_gt["overall_quads"]) if count_floor_and_ceiling else len(all_gt)
    for pred in all_pred:
        ok, idx = _compute_correctness_xy(pred, all_gt, thr) if ignore_z else _compute_correctness(pred, all_gt, thr)
        if ok:
            tp += 1
            all_gt = [q for j, q in enumerate(all_gt) if j != idx]
        else:
            fp += 1
    if count_floor_and_ceiling and horizontal and not ignore_z:
        ceilings, floors = _get_ceiling_and_floor(all_pred, thr)
        if len(ceilings) == 4 and _compute_correctness(ceilings, horizontal, thr)[0]:
            tp += 1
        if len(floors) == 4 and _compute_correctness(floors, horizontal, thr)[0]:
            tp += 1
    return {"tp": tp, "fp": fp, "npos": npos}


def _compute_correctness(pred_corner: list[Any], all_gt: list[Any], thr: float) -> tuple[bool, int | None]:
    for k, gt in enumerate(all_gt):
        correctness = True
        gt_work = list(gt)
        for i in range(4):
            found, idx = _contain_point(gt_work, pred_corner[i], thr)
            if not found:
                correctness = False
                break
            gt_work = [p for j, p in enumerate(gt_work) if j != idx]
        if correctness:
            return True, k
    return False, None


def _compute_correctness_xy(pred_corner: list[Any], all_gt: list[Any], thr: float) -> tuple[bool, int | None]:
    for k, gt in enumerate(all_gt):
        gt_work = [gt[0], gt[1]]
        correctness = True
        for i in range(2):
            found, idx = _contain_point_xy(gt_work, pred_corner[i], thr)
            if not found:
                correctness = False
                break
            gt_work = [p for j, p in enumerate(gt_work) if j != idx]
        if correctness:
            return True, k
    return False, None


def _match_pred_quads(
    gt_annos: dict[str, Any],
    pred_annos: dict[str, Any],
    thr: float,
    *,
    ignore_z: bool = False,
) -> list[tuple[bool, int | None]]:
    """Return per-pred wall matches using the same greedy protocol as F1."""

    all_gt = list(enumerate(gt_annos["layout_verts"]))
    matches: list[tuple[bool, int | None]] = []
    for pred in pred_annos["layout_verts"]:
        gt_quads = [quad for _, quad in all_gt]
        ok, local_idx = (
            _compute_correctness_xy(pred, gt_quads, thr) if ignore_z else _compute_correctness(pred, gt_quads, thr)
        )
        if ok and local_idx is not None:
            gt_idx, _ = all_gt[local_idx]
            matches.append((True, gt_idx))
            all_gt = [pair for j, pair in enumerate(all_gt) if j != local_idx]
        else:
            matches.append((False, None))
    return matches


def _get_ceiling_and_floor(pred_corners: list[Any], thr: float) -> tuple[list[Any], list[Any]]:
    ceilings: list[Any] = []
    floors: list[Any] = []
    for quad in pred_corners:
        for i in range(2, 4):
            if not _contain_point(ceilings, quad[i], thr)[0]:
                ceilings.append(quad[i])
        for i in range(2):
            if not _contain_point(floors, quad[i], thr)[0]:
                floors.append(quad[i])
    return ceilings, floors


def _contain_point(pointlist: list[Any], point: Any, thr: float) -> tuple[bool, int | None]:
    for j, candidate in enumerate(pointlist):
        if _same_point(candidate, point, thr):
            return True, j
    return False, None


def _contain_point_xy(pointlist: list[Any], point: Any, thr: float) -> tuple[bool, int | None]:
    for j, candidate in enumerate(pointlist):
        if _same_point_xy(candidate, point, thr):
            return True, j
    return False, None


def _same_point(pred: Any, gt: Any, thr: float) -> bool:
    return math.dist(_point3(pred, "pred point"), _point3(gt, "gt point")) <= thr


def _same_point_xy(pred: Any, gt: Any, thr: float) -> bool:
    pred_pt = _point3(pred, "pred point")
    gt_pt = _point3(gt, "gt point")
    return math.dist(pred_pt[:2], gt_pt[:2]) <= thr


def _metric_protocol(ignore_z: bool, floor_ceiling: bool = False) -> str:
    if ignore_z:
        return "layout_f1_xy_ignore_z"
    if floor_ceiling:
        return "layout_f1_3d_floor_ceiling"
    return "layout_f1_3d"


def _optional_layout_verts(value: Any, field_name: str) -> list[list[list[float]]]:
    if not value:
        return []
    return _layout_verts(value, field_name)


def _quads_to_numpy(quads: Any) -> np.ndarray:
    if not quads:
        return np.zeros((0, 4, 3), dtype=float)
    array = np.asarray(quads, dtype=float)
    if array.ndim != 3 or array.shape[1:] != (4, 3):
        raise EvaluationSkip(f"expected (N, 4, 3) quads, got {array.shape}")
    return array


def _layout_pkl_item(layout_pkl: Path, scene_id: str) -> dict[str, Any]:
    index = _layout_pkl_index(layout_pkl)
    if scene_id not in index:
        raise EvaluationSkip(f"scene_id {scene_id!r} is not in layout pkl: {layout_pkl}")
    return index[scene_id]


def _layout_pkl_index(layout_pkl: Path) -> dict[str, dict[str, Any]]:
    key = str(layout_pkl.resolve())
    cached = _LAYOUT_PKL_INDEX.get(key)
    if cached is not None:
        return cached
    if not layout_pkl.is_file():
        raise EvaluationSkip(f"layout pkl is missing: {layout_pkl}")
    try:
        with layout_pkl.open("rb") as handle:
            payload = pickle.load(handle)
    except Exception as exc:
        raise EvaluationSkip(f"layout pkl could not be read: {layout_pkl}: {exc}") from exc
    items = payload.get("data_list") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        raise EvaluationSkip(f"layout pkl must contain data_list: {layout_pkl}")
    index: dict[str, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        scene_id = _scene_id_from_pkl_item(item)
        if scene_id is None:
            continue
        index[scene_id] = item
    _LAYOUT_PKL_INDEX[key] = index
    return index


def _scene_id_from_pkl_item(item: dict[str, Any]) -> str | None:
    for field in ("pts_semantic_mask_path", "pts_instance_mask_path", "super_pts_path"):
        scene_id = _scene_id_from_text(str(item.get(field) or ""))
        if scene_id is not None:
            return scene_id
    lidar = item.get("lidar_points")
    if isinstance(lidar, dict):
        return _scene_id_from_text(str(lidar.get("lidar_path") or ""))
    return None


def _compute_f1(tp: int, fp: int, npos: int) -> dict[str, float]:
    precision = tp / max(tp + fp, 1e-6)
    recall = tp / max(npos, 1e-6)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-6)
    return {"precision": precision, "recall": recall, "f1": f1}


def _pad_degenerate_gt_wall_z(quad: list[list[float]]) -> list[list[float]]:
    """Give a flat GT wall a 1 cm height. Every other quad is returned unchanged.

    Only quads whose bottom corners sit at or above their top corners are
    rewritten: squaring off the rest would move GT corners that are legitimately
    uneven in z, which shifts matches at the 0.4 m threshold.
    """

    z_min = min(quad[0][2], quad[1][2])
    z_max = max(quad[2][2], quad[3][2])
    if z_min < z_max:
        return [list(point) for point in quad]
    return [
        [quad[0][0], quad[0][1], z_min],
        [quad[1][0], quad[1][1], z_min],
        [quad[2][0], quad[2][1], z_min + GT_DEGENERATE_Z_PAD_M],
        [quad[3][0], quad[3][1], z_min + GT_DEGENERATE_Z_PAD_M],
    ]


def _layout_verts(value: Any, field_name: str) -> list[list[list[float]]]:
    if not isinstance(value, list):
        raise EvaluationSkip(f"{field_name} must be a list")
    return [_quad(quad, f"{field_name}[{index}]") for index, quad in enumerate(value)]


def _quad(value: Any, field_name: str) -> list[list[float]]:
    if not isinstance(value, list) or len(value) != 4:
        raise EvaluationSkip(f"{field_name} must be a four-corner wall quad")
    return [_point3(point, f"{field_name}[{index}]") for index, point in enumerate(value)]


def _point3(value: Any, field_name: str) -> list[float]:
    if not isinstance(value, list | tuple) or len(value) != 3:
        raise EvaluationSkip(f"{field_name} must be [x, y, z]")
    return [
        _float_value(value[0], f"{field_name}[0]"),
        _float_value(value[1], f"{field_name}[1]"),
        _float_value(value[2], f"{field_name}[2]"),
    ]


def _xy_point(value: Any, field_name: str) -> list[float]:
    if not isinstance(value, list | tuple) or len(value) != 2:
        raise ValueError(f"{field_name} must be [x, y]")
    return [_float_value(value[0], f"{field_name}[0]"), _float_value(value[1], f"{field_name}[1]")]


def _required_float(source: dict[str, Any], key: str) -> float:
    if key not in source:
        raise ValueError(f"best_estimate.{key} is required")
    return _float_value(source[key], f"best_estimate.{key}")


def _float_value(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a number")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, np.generic):
        return float(value.item())
    raise ValueError(f"{field_name} must be a number")


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise EvaluationSkip(f"missing file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise EvaluationSkip(f"{path} is invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise EvaluationSkip(f"{path} must contain a JSON object")
    return data


def _scene_id_from_trajectory(trajectory: dict[str, Any]) -> str | None:
    mesh_path = trajectory.get("mesh_path")
    if isinstance(mesh_path, str):
        scene_id = _scene_id_from_text(mesh_path)
        if scene_id is not None:
            return scene_id
    run_dir = trajectory.get("run_dir")
    if isinstance(run_dir, str):
        return _scene_id_from_text(run_dir)
    return None


def _scene_id_from_text(value: str) -> str | None:
    return try_extract_scene_id(value)


def _resolve_gt_path(gt_json: Path, scene_id: str) -> Path:
    return gt_json if gt_json.is_file() else gt_json / f"{scene_id}_layout.json"


def _wall_candidates_path(run_dir: Path, trajectory: dict[str, Any]) -> Path:
    local_path = run_dir / "workspace" / "wall_candidates.json"
    workspace_root = trajectory.get("workspace_root")
    if isinstance(workspace_root, str) and workspace_root:
        recorded_path = Path(workspace_root) / "wall_candidates.json"
        if recorded_path.is_file():
            return recorded_path
    return local_path


def _mesh_path_from_trajectory(trajectory: dict[str, Any], *, scene_id: str) -> Path:
    recorded = trajectory.get("mesh_path")
    recorded_path = Path(recorded) if isinstance(recorded, str) and recorded else None
    if recorded_path is not None and recorded_path.is_file():
        return recorded_path
    for mesh_dir in (DEFAULT_MESH_DIR, DEFAULT_S3DIS_MESH_DIR, DEFAULT_ARKIT_MESH_DIR):
        local_path = mesh_dir / f"{scene_id}_aligned.ply"
        if local_path.is_file():
            return local_path
    missing = recorded_path if recorded_path is not None else "trajectory.json is missing mesh_path"
    raise EvaluationSkip(f"mesh for --viz-img is missing: {missing}")


def _write_topdown_comparison(
    output_path: Path,
    *,
    scene_id: str,
    tag: str,
    mesh_path: Path,
    gt_annos: dict[str, Any],
    pred_annos: dict[str, Any],
    dist_thr: float,
    metrics: dict[str, Any],
    ignore_z: bool,
) -> Path:
    import matplotlib  # type: ignore[import-not-found]

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    matches = _match_pred_quads(gt_annos, pred_annos, dist_thr, ignore_z=ignore_z)
    gt_overlays = _wall_overlays_from_quads(
        gt_annos["layout_verts"],
        prefix="gt",
        colors=["#4c78a8"] * len(gt_annos["layout_verts"]),
    )
    pred_overlays = _wall_overlays_from_quads(
        pred_annos["layout_verts"],
        prefix="pred",
        colors=["#2ca02c" if matched else "#d62728" for matched, _ in matches],
    )

    with tempfile.TemporaryDirectory(prefix="layout_metric_viz_") as temp_dir:
        temp_root = Path(temp_dir)
        gt_img = temp_root / "gt_topdown.png"
        pred_img = temp_root / "pred_topdown.png"
        _render_topdown_view(mesh_path=mesh_path, output_path=gt_img, wall_overlays=gt_overlays)
        _render_topdown_view(mesh_path=mesh_path, output_path=pred_img, wall_overlays=pred_overlays)
        gt_pixels = plt.imread(gt_img)
        pred_pixels = plt.imread(pred_img)

    fig, axes = plt.subplots(1, 2, figsize=(14, 7), constrained_layout=True)
    fig.suptitle(
        f"{scene_id} / {tag}  F1={metrics['f1']:.4f}  "
        f"P={metrics['precision']:.4f}  R={metrics['recall']:.4f}",
        fontsize=12,
    )
    _show_rendered_topdown(axes[0], gt_pixels, f"GT layout ({len(gt_annos['layout_verts'])} walls)")
    _show_rendered_topdown(axes[1], pred_pixels, f"Pred layout  TP={metrics['tp']}  FP={metrics['fp']}")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def _show_rendered_topdown(ax: Any, pixels: Any, title: str) -> None:
    ax.imshow(pixels)
    ax.set_title(title)
    ax.axis("off")


def _render_topdown_view(
    *,
    mesh_path: Path,
    output_path: Path,
    wall_overlays: list[dict[str, Any]],
) -> None:
    async def _render() -> None:
        from tools.render_topdown_view import RenderTopdownViewTool

        invocation = await RenderTopdownViewTool().build(
            {
                "mesh_path": str(mesh_path),
                "output_path": str(output_path),
                "wall_overlays": wall_overlays,
                "grid": True,
            }
        )
        result = await invocation.execute()
        if not result.is_success():
            raise EvaluationSkip(result.error or "render_topdown_view failed")

    asyncio.run(_render())


def _wall_overlays_from_quads(
    quads: list[list[list[float]]],
    *,
    prefix: str,
    colors: list[str],
) -> list[dict[str, Any]]:
    overlays: list[dict[str, Any]] = []
    for index, quad in enumerate(quads):
        color = colors[index] if index < len(colors) else "#ff3333"
        zs = [float(point[2]) for point in quad]
        z_min = min(zs)
        z_max = max(zs)
        if z_max <= z_min:
            z_max = z_min + GT_DEGENERATE_Z_PAD_M
        overlays.append(
            {
                "id": f"{prefix}_{index}",
                "label": str(index),
                "left": [float(quad[0][0]), float(quad[0][1])],
                "right": [float(quad[1][0]), float(quad[1][1])],
                "z_min": z_min,
                "z_max": z_max,
                "color": color,
                "thickness": 0.1,
                "face_opacity": 0.0,
                "top_face_opacity": 0.0,
                "edge_radius": 0.018,
            }
        )
    return overlays


def _print_results(results: list[dict[str, Any]], *, dist_thr: float) -> None:
    if results:
        print(f"\nLayout F1 @ {dist_thr}m\n")
        for row in results:
            print(
                f"  [{row['scene_id']} / {row['tag']}]  "
                f"{row.get('metric_protocol', 'layout_f1_3d')}  "
                f"F1={row['f1']:.4f}  P={row['precision']:.4f}  R={row['recall']:.4f}  "
                f"tp/fp/npos={row['tp']}/{row['fp']}/{row['npos']}  "
                f"walls gt/pred={row['n_gt_walls']}/{row['n_pred_walls']}"
            )
            print(f"           pred: {row['pred_path']}")
            if row.get("viz_path"):
                print(f"           viz:  {row['viz_path']}")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {path}")


def _write_csv(path: Path, results: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "scene_id",
        "tag",
        "f1",
        "precision",
        "recall",
        "tp",
        "fp",
        "npos",
        "n_gt_walls",
        "n_pred_walls",
        "dist_thr",
        "metric_protocol",
        "z_q99",
        "pred_path",
        "gt_json",
        "viz_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow({key: row.get(key, "") for key in fields})
    print(f"Wrote {path}")


class EvaluationSkip(Exception):
    """Raised when a run cannot be evaluated."""


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
