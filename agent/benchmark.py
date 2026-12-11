"""Shared scene lists and published two-phase refine recipes."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
RECIPES = {
    "scannet": ("all_gt_scenes.txt", 0.38, ("--geometry-first-refine",)),
    "s3dis": ("s3dis_area_5.txt", 0.42, ("--evidence-refine", "--phase2-height-refine")),
    "arkit": ("arkit_manual_50.txt", 0.43, ("--geometry-first-refine",)),
}


def benchmark_scenes(dataset: str) -> Path:
    return ROOT / "scene_txt_lists" / RECIPES[dataset][0]


def read_scenes(path: Path) -> list[str]:
    scenes = [
        line.split("#", 1)[0].strip()
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    scenes = [scene for scene in scenes if scene]
    if not scenes or len(scenes) != len(set(scenes)):
        raise ValueError(f"Empty or duplicated scene IDs in {path}")
    return scenes
