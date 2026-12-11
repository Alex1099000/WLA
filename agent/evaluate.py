"""Evaluate the paper benchmark or new agent batches."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

from benchmark import RECIPES, benchmark_scenes, read_scenes
from eval_runner_layout_metrics import EvaluationSkip, annos_from_wall_candidates, load_gt_annos, run_layout_f1
from layout_postprocess import apply_to_wall_candidates

METHODS = ("infer", "refine")
PAPER_METHODS = ("wla", "wla_cnn", "tun3d", "agent_from_scratch", "scenescript", "spatiallm")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def score(predictions, ground_truths):
    counts = {"tp": 0, "fp": 0, "npos": 0}
    for scene, gt in ground_truths.items():
        result = run_layout_f1(gt, predictions[scene], dist_thr=0.4)
        for key in counts:
            counts[key] += int(result[key])
    tp, fp, npos = (counts[key] for key in ("tp", "fp", "npos"))
    return dict(**counts,
                f1=100 * 2 * tp / max(tp + fp + npos, 1),
                p=100 * tp / max(tp + fp, 1),
                r=100 * tp / max(npos, 1))


def batch_predictions(batches, dataset, method, scenes):
    selected = {}
    for batch in batches:
        state_path = batch.resolve() / "state.json"
        state = load_json(state_path)
        expected_mode = "infer" if method == "infer" else "refine_two_phase"
        if state["dataset"] != dataset or state["mode"] != expected_mode:
            raise ValueError(f"{state_path} is not a {dataset} {method} batch")
        for scene, record in state["scenes"].items():
            if scene in scenes:
                selected[scene] = record

    missing = [s for s in scenes if selected.get(s, {}).get("status") != "success"]
    if missing:
        raise ValueError(f"Missing successful runs for {len(missing)} scenes: {', '.join(missing[:8])}")

    predictions = {}
    with tempfile.TemporaryDirectory(prefix="wla-eval-") as temp:
        for scene in scenes:
            run = Path(selected[scene]["run_root"])
            candidates = run / "workspace" / "wall_candidates.json"
            if method == "refine":
                if load_json(run / "run_state.json")["phase"] != "done":
                    raise ValueError(f"Final phase is incomplete for {scene}")
                # Work on a copy. The saved Phase-1 and Phase-2 outputs stay intact.
                destination = Path(temp) / "wall_candidates.json"
                shutil.copyfile(candidates, destination)
                apply_to_wall_candidates(destination, tol_deg=7.0, radius=0.10, backup=False)
                candidates = destination
            predictions[scene] = annos_from_wall_candidates(candidates)
    return predictions


def release_predictions(data_root, dataset, method, scenes):
    path = data_root / "predictions" / method / f"{dataset}.json"
    saved = load_json(path)
    if set(saved) != set(scenes):
        raise ValueError(f"{path}: prediction and benchmark scene IDs differ")
    return {scene: {"layout_verts": saved[scene]["walls"]} for scene in scenes}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path, help="Paper benchmark dataset directory (3D walls only)")
    parser.add_argument("--dataset", choices=RECIPES, help="Default: all three datasets")
    parser.add_argument("--method", choices=(*METHODS, *PAPER_METHODS), help="Default: all published methods")
    parser.add_argument("--batch", action="append", type=Path,
                        help="Score new runner output; repeat to combine batches, later entries replace earlier ones")
    parser.add_argument("--scenes", type=Path, help="For new batches, score this explicit subset")
    parser.add_argument("--out", type=Path, help="Save exact scores and matching counts as JSON")
    args = parser.parse_args()
    if args.batch and (not args.dataset or not args.method):
        parser.error("--batch requires --dataset and --method")
    if args.scenes and not args.batch:
        parser.error("--scenes requires --batch")
    available = METHODS if args.batch else PAPER_METHODS
    if args.method and args.method not in available:
        parser.error(f"--method must be one of {', '.join(available)} for this evaluation")
    datasets = [args.dataset] if args.dataset else list(RECIPES)
    methods = [args.method] if args.method else available
    report = {}
    try:
        archive_scenes = set(read_scenes(args.data_root / "scenes.txt"))
        expected_scenes = {scene for dataset in RECIPES for scene in read_scenes(benchmark_scenes(dataset))}
        if archive_scenes != expected_scenes:
            raise ValueError("scenes.txt does not match the benchmark scene lists")
        for dataset in datasets:
            scenes = read_scenes(args.scenes or benchmark_scenes(dataset))
            gt_path = args.data_root / "manual_layout_gt" / f"{dataset}_manual_layout.json"
            gt = {scene: load_gt_annos(gt_path, scene)[1] for scene in scenes}
            report[dataset] = {}
            for method in methods:
                if args.batch:
                    pred = batch_predictions(args.batch, dataset, method, scenes)
                else:
                    pred = release_predictions(args.data_root, dataset, method, scenes)
                result = score(pred, gt)
                report[dataset][method] = dict(scenes=len(scenes), scores={"new3": result})
                print(f"{dataset:7} {method:18} n={len(scenes):3}  new3={result['f1']:.2f}%")
    except (EvaluationSkip, OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
