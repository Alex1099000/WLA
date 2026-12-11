"""Run a dashboard agent using aligned PLYs and, for refine, a Synth prior."""

import argparse
import os
from pathlib import Path
import sys

from benchmark import RECIPES, ROOT, benchmark_scenes, read_scenes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("infer", "refine"))
    parser.add_argument("dataset", choices=RECIPES)
    parser.add_argument("--ply-dir", type=Path, required=True)
    parser.add_argument("--prior", type=Path, help="Raw Synth wall/confidence JSON")
    parser.add_argument("--scenes", type=Path, help="Custom scene list (default: dashboard set)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--model", default="claude-opus-5")
    parser.add_argument("--effort", default="high")
    parser.add_argument("--claude-bin", type=Path)
    parser.add_argument("--batches-dir", type=Path)
    parser.add_argument("--prepare-prior-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.method == "refine" and (args.prior is None or not args.prior.is_file()):
        parser.error("refine requires an existing --prior JSON")
    if args.method == "infer" and (args.prior is not None or args.prepare_prior_only):
        parser.error("infer does not use a prior")
    scenes = (args.scenes or benchmark_scenes(args.dataset)).resolve()
    try:
        missing = [s for s in read_scenes(scenes) if not (args.ply_dir / f"{s}_aligned.ply").is_file()]
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if missing:
        parser.error(f"Missing {len(missing)} aligned PLY files in {args.ply_dir}: {', '.join(missing[:5])}")

    infer = args.method == "infer"
    entrypoint = "claude_batch_runner.py" if infer else "refine_agent/claude_batch_runner.py"
    command = [sys.executable, str(ROOT / entrypoint), str(scenes),
               "--dataset", args.dataset, "--root-mesh-dir", str(args.ply_dir.resolve()),
               "--workers", str(args.workers), "--model", args.model, "--effort", args.effort]
    if args.claude_bin:
        command.extend(["--claude-bin", str(args.claude_bin.resolve())])
    if args.batches_dir:
        command.extend(["--batches-dir", str(args.batches_dir.resolve())])
    if infer:
        command.extend(["--mode", "infer"])
    else:
        _, confidence, flags = RECIPES[args.dataset]
        command.extend(["--prior-layout-path", str(args.prior.resolve()), "--conf-thr",
                        str(confidence), "--mcp-python", sys.executable, *flags])
        if args.prepare_prior_only:
            command.append("--prepare-prior-only")
    env = os.environ.copy()
    env["LAYOUT_AGENT_PYTHON"] = sys.executable
    # Replace the wrapper so the original runner owns Ctrl+C handling.
    os.chdir(ROOT)
    os.execve(sys.executable, command, env)


if __name__ == "__main__":
    raise SystemExit(main())
