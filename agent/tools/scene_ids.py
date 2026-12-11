"""Parse ScanNet, S3DIS, and ARKitScenes scene ids from paths, stems, and list files."""

from __future__ import annotations

import re
from pathlib import Path

SCANNET_SCENE_ID_PATTERN = re.compile(r"(scene\d{4}_\d{2})")
S3DIS_SCENE_ID_PATTERN = re.compile(r"(Area_[1-6]_[A-Za-z]+_\d+)")
# ARKit ids keep the underscore right after "scene", so they never collide with ScanNet.
ARKIT_SCENE_ID_PATTERN = re.compile(r"(scene_\d+)")
SCENE_ID_PATTERNS = (
    SCANNET_SCENE_ID_PATTERN,
    S3DIS_SCENE_ID_PATTERN,
    ARKIT_SCENE_ID_PATTERN,
)
ALIGNED_PLY_SUFFIX = "_aligned.ply"
DATASET_PATTERNS = (
    ("scannet", SCANNET_SCENE_ID_PATTERN),
    ("s3dis", S3DIS_SCENE_ID_PATTERN),
    ("arkit", ARKIT_SCENE_ID_PATTERN),
)


def strip_aligned_suffix(stem: str) -> str:
    if stem.endswith("_aligned"):
        return stem[: -len("_aligned")]
    return stem


def try_extract_scene_id(value: str | Path) -> str | None:
    """Return a ScanNet, S3DIS, or ARKit scene id, or None if no pattern matches."""

    text = str(value)
    stem = strip_aligned_suffix(Path(text).stem)
    for candidate in (stem, text):
        for pattern in SCENE_ID_PATTERNS:
            match = pattern.search(candidate)
            if match is not None:
                return match.group(1)
    return None


def extract_scene_id(value: str | Path) -> str:
    scene_id = try_extract_scene_id(value)
    if scene_id is None:
        raise ValueError(f"Could not extract ScanNet, S3DIS, or ARKit scene ID from {value!s}")
    return scene_id


def try_dataset_for_scene_id(scene_id: str) -> str | None:
    """Name the dataset a scene id belongs to, or None when it matches no pattern."""

    for dataset, pattern in DATASET_PATTERNS:
        match = pattern.fullmatch(scene_id)
        if match is not None:
            return dataset
    return None


def aligned_ply_name(scene_id: str) -> str:
    return f"{scene_id}_aligned.ply"
