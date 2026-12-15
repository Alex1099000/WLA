"""Resolve single- and multi-dataset runtime configuration."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def load_config(path):
    with open(path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if cfg.get("paths_relative_to_predictor"):
        root = Path(__file__).resolve().parents[1]
        cfg["output_dir"] = str(root / cfg["output_dir"])
        for dataset in cfg["dataset"].values():
            if isinstance(dataset, dict):
                for key in ("points_dir", "train_pkl", "val_pkl"):
                    if dataset.get(key):
                        dataset[key] = str(root / dataset[key])
    return cfg


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    points_dir: str
    train_pkl: str | None
    val_pkl: str | None
    repeat: int
    eval: dict[str, Any]


def parse_dataset_names(value: Any) -> list[str]:
    """Parse dataset.name while preserving configured order."""
    if not isinstance(value, str):
        raise TypeError("dataset.name must be a comma-separated string")
    names = [part.strip() for part in value.split(",")]
    if not names or any(not name for name in names):
        raise ValueError("dataset.name contains an empty dataset name")
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(
            "dataset.name contains duplicate names: " + ", ".join(duplicates)
        )
    return names


def selected_dataset_names(cfg: dict, split: str | None = None) -> list[str]:
    """Independent role selectors; absent selectors inherit legacy dataset.name."""
    if split not in (None, "train", "val"):
        raise ValueError(f"Unknown dataset split: {split}")
    datasets = cfg.get("dataset", {})

    def names(role):
        value = datasets.get(role, datasets.get("name", "scannet"))
        if isinstance(value, (list, tuple)):
            if not all(isinstance(n, str) for n in value):
                raise TypeError(f"dataset.{role} must contain dataset names")
            value = ",".join(value)
        return parse_dataset_names(value)

    if split:
        return names(split)
    return list(dict.fromkeys(names("train") + names("val")))


def resolve_dataset_specs(cfg: dict, debug: bool = False, split: str | None = None) -> list[DatasetSpec]:
    """Resolve active datasets with per-dataset overrides and legacy fallback."""
    dataset_cfg = cfg.get("dataset", {})
    names = selected_dataset_names(cfg, "train" if debug else split)
    train_names = selected_dataset_names(cfg, "train")
    val_names = train_names if debug else selected_dataset_names(cfg, "val")
    global_eval = {
        key: value
        for key, value in cfg.get("eval", {}).items()
        if key not in ("best_dataset", "best_threshold")
    }
    global_repeat = int(cfg.get("train", {}).get("repeat", 1))
    legacy = cfg.get("data", {})

    specs: list[DatasetSpec] = []
    for name in names:
        sub = dataset_cfg.get(name)
        if sub is None:
            if len(selected_dataset_names(cfg)) > 1:
                raise KeyError(
                    f"dataset.{name} is required when multiple datasets are selected"
                )
            if not legacy:
                raise KeyError(f"Unknown dataset '{name}': dataset.{name} is missing")
            sub = {
                "points_dir": legacy["points_dir"],
                "train_pkl": legacy.get("train_pkl"),
                "val_pkl": legacy.get("val_pkl"),
            }

        roles = ([split] if split and not debug else
                 [role for role, active in (("train", train_names), ("val", val_names)) if name in active])
        required = ["points_dir"] + list(dict.fromkeys(
            f"{'train' if debug else role}_pkl" for role in roles))
        missing = [key for key in required if not sub.get(key)]
        if missing:
            raise KeyError(f"dataset.{name} is missing keys: {', '.join(missing)}")

        eval_cfg = dict(global_eval)
        eval_cfg.update(sub.get("eval", {}))
        repeat = int(sub.get("repeat", global_repeat))
        if repeat < 1:
            raise ValueError(f"dataset.{name}.repeat must be >= 1, got {repeat}")

        train_pkl = sub.get("train_pkl")
        val_pkl = train_pkl if debug else sub.get("val_pkl")
        specs.append(
            DatasetSpec(
                name=name,
                points_dir=sub["points_dir"],
                train_pkl=train_pkl,
                val_pkl=val_pkl,
                repeat=repeat,
                eval=eval_cfg,
            )
        )
    return specs


def prediction_kwargs(eval_cfg: dict) -> dict[str, Any]:
    """Return explicit prediction thresholds for a dataset evaluation."""
    return {
        "score_thr": float(eval_cfg["score_threshold"]),
        "max_lines": int(eval_cfg["max_lines"]),
        "nms_thr": float(eval_cfg["nms_threshold"]),
    }
