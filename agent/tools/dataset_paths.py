"""ScanNet / S3DIS / ARKitScenes data-path defaults for the batch runners."""

from __future__ import annotations

from pathlib import Path

from tools.scene_ids import try_dataset_for_scene_id

REPO_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATHS = {
    "scannet": {
        "mesh_dir": REPO_ROOT / "test_aligned_scenes",
        "predictions_path": REPO_ROOT / "scene_predictions",
        "prior_layout_path": REPO_ROOT / "pred_scannet_synth_model_with_confidences.json",
    },
    "s3dis": {
        "mesh_dir": REPO_ROOT / "s3dis_aligned_scenes",
        "predictions_path": REPO_ROOT / "scene_predictions",
        "prior_layout_path": REPO_ROOT / "pred_s3dis_synth_model_with_confidences.json",
    },
    "arkit": {
        "mesh_dir": REPO_ROOT / "arkit_aligned_scenes",
        "predictions_path": REPO_ROOT / "scene_predictions",
        "prior_layout_path": REPO_ROOT / "pred_arkit_synth_model.json",
    },
}
DATASETS = tuple(DATASET_PATHS)


def dataset_defaults(dataset: str) -> dict[str, Path]:
    key = dataset.strip().lower()
    if key not in DATASET_PATHS:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {', '.join(DATASETS)}")
    return dict(DATASET_PATHS[key])


def resolve_optional_path(value: str | Path | None, default: Path) -> Path:
    if value is None:
        return default.expanduser().resolve()
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def unexpected_scene_ids(scene_ids: list[str], dataset: str) -> list[str]:
    key = dataset.strip().lower()
    if key not in DATASET_PATHS:
        return list(scene_ids)
    return [
        scene_id for scene_id in scene_ids if try_dataset_for_scene_id(scene_id) != key
    ]
