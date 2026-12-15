"""Run a dashboard agent using aligned PLYs and, for refine, a Synth prior."""

import argparse
import os
from pathlib import Path
import sys

from benchmark import RECIPES, ROOT, benchmark_scenes, read_scenes
from claude_cli import load_dotenv


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("infer", "refine"))
    parser.add_argument("dataset", choices=RECIPES)
    parser.add_argument("--ply-dir", type=Path, required=True)
    parser.add_argument("--prior", type=Path, help="Raw Synth wall/confidence JSON")
    parser.add_argument("--scenes", type=Path, help="Custom scene list (default: dashboard set)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--backend", choices=("claude", "openai"), default="claude")
    parser.add_argument("--model", help="Defaults to claude-opus-5 or gpt-6.1-sol for the selected backend")
    parser.add_argument("--effort", default="high")
    parser.add_argument("--claude-bin", type=Path)
    parser.add_argument("--batches-dir", type=Path)
    parser.add_argument("--resume-failed", action="store_true")
    parser.add_argument("--prepare-prior-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.method == "refine" and (args.prior is None or not args.prior.is_file()):
        parser.error("refine requires an existing --prior JSON")
    if args.method == "infer" and (args.prior is not None or args.prepare_prior_only):
        parser.error("infer does not use a prior")
    if args.backend == "openai":
        if args.claude_bin:
            parser.error("--claude-bin is only used with --backend claude")
        load_dotenv()
        if not args.prepare_prior_only and not os.environ.get("OPENAI_API_KEY", "").strip():
            parser.error("Set OPENAI_API_KEY to run with --backend openai")
    scenes = (args.scenes or benchmark_scenes(args.dataset)).resolve()
    try:
        missing = [s for s in read_scenes(scenes) if not (args.ply_dir / f"{s}_aligned.ply").is_file()]
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if missing:
        parser.error(f"Missing {len(missing)} aligned PLY files in {args.ply_dir}: {', '.join(missing[:5])}")

    infer = args.method == "infer"
    model = args.model or ("gpt-6.1-sol" if args.backend == "openai" else "claude-opus-5")
    entrypoint = "claude_batch_runner.py" if infer else "refine_agent/claude_batch_runner.py"
    command = [sys.executable, str(ROOT / entrypoint), str(scenes),
               "--dataset", args.dataset, "--root-mesh-dir", str(args.ply_dir.resolve()),
               "--workers", str(args.workers), "--model", model, "--effort", args.effort]
    env = os.environ.copy()
    env["LAYOUT_AGENT_PYTHON"] = sys.executable
    batches_dir = args.batches_dir
    if args.backend == "openai":
        adapter = ROOT / "scripts/run_openai_agent.sh"
        command.extend(["--claude-bin", str(adapter)])
        env["CLAUDE_BIN"] = str(adapter)
        env["WLA_OPENAI_BACKEND"] = "1"
        env["LAYOUT_REVIEWER_MODEL"] = model
        batches_dir = batches_dir or ROOT / "runs_openai_batches" / args.method
    if args.claude_bin:
        command.extend(["--claude-bin", str(args.claude_bin.resolve())])
    if batches_dir:
        command.extend(["--batches-dir", str(batches_dir.resolve())])
    if args.resume_failed:
        command.append("--resume-failed")
    if infer:
        command.extend(["--mode", "infer"])
    else:
        _, confidence, flags = RECIPES[args.dataset]
        command.extend(["--prior-layout-path", str(args.prior.resolve()), "--conf-thr",
                        str(confidence), "--mcp-python", sys.executable, *flags])
        if args.prepare_prior_only:
            command.append("--prepare-prior-only")
    # Replace the wrapper so the original runner owns Ctrl+C handling.
    os.chdir(ROOT)
    os.execve(sys.executable, command, env)


if __name__ == "__main__":
    raise SystemExit(main())
