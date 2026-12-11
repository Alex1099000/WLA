"""Prepare the same mesh-aware prior for every refine dataset, before confidence filtering."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

REPORT_NAME = "prior_postprocess_report.json"
_REPO_ROOT = Path(__file__).resolve().parents[1]
LEGACY_PREPARED_PATHS = tuple(
    _REPO_ROOT / "refine_agent" / "artifacts" / "prior_postprocess" / filename
    for filename in ("prior_2_1_3.json", "prior_s3dis_2_1_3.json")
)


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepared_prior_report(path: Path) -> dict[str, Any] | None:
    """Recognise our own saved outputs, including the subsequent confidence-filtered file."""
    report_path = path.parent / REPORT_NAME
    if not report_path.is_file():
        # These are the documented prepared priors used by historical runs.
        if path.resolve() in LEGACY_PREPARED_PATHS:
            return {"status": "legacy_preprocessed", "source_path": str(path.resolve()),
                    "stages": ["dedup", "align_weld", "merge"],
                    "outputs": {path.name: file_digest(path)}}
        return None
    report = json.loads(report_path.read_text())
    if report.get("outputs", {}).get(path.name) != file_digest(path):
        return None
    return report


def register_prior_output(report_path: Path, output_path: Path) -> None:
    report = json.loads(report_path.read_text())
    report.setdefault("outputs", {})[output_path.name] = file_digest(output_path)
    report_path.write_text(json.dumps(report, indent=2) + "\n")


def prepare_prior(
    source_path: Path,
    scene_ids: list[str],
    mesh_dir: Path,
    output_dir: Path,
) -> tuple[Path, dict[str, Any]]:
    from refine_agent import prior_postprocess as pp
    from refine_agent.mesh_support import SceneSupport

    payload = json.loads(source_path.read_text())
    snapshots: dict[str, dict] = {stage: {} for stage in pp.STAGES}
    report: dict[str, Any] = {
        "source_path": str(source_path.resolve()),
        "source_sha256": file_digest(source_path),
        "mesh_dir": str(mesh_dir.resolve()),
        "stages": list(pp.STAGES),
        "parameters": {"dedup": {"cover_tol": 0.2, "rule": "mesh"},
                       "align_weld": {"tol_deg": 10.0, "radius": 0.15},
                       "merge": {"parallel_deg": 1.0, "line_tol": 0.08, "max_gap": 1.0}},
        "scene_count": len(scene_ids),
        "walls_before": 0,
        "walls_after": 0,
        "per_scene": {},
        "outputs": {},
    }
    for index, scene_id in enumerate(scene_ids, 1):
        walls = pp.walls_from_prior(payload[scene_id])
        support = SceneSupport(str(mesh_dir / f"{scene_id}_aligned.ply"))
        scene_report: dict[str, Any] = {"walls_before": len(walls)}
        report["walls_before"] += len(walls)
        for stage in pp.STAGES:
            walls, details = pp.run_pipeline(walls, (stage,), support=support)
            entry = pp.walls_to_prior(walls)
            snapshots[stage][scene_id] = {"walls": entry["walls"], "confidences": entry["confidences"]}
            scene_report[stage] = details[stage]
            scene_report[f"walls_after_{stage}"] = len(walls)
        report["walls_after"] += len(walls)
        report["per_scene"][scene_id] = scene_report
        print(f"[prior preprocess] {index}/{len(scene_ids)} {scene_id}: "
              f"{scene_report['walls_before']} -> {len(walls)} walls", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "prior_postprocessed.json"
    for stage, filename in [("dedup", "prior_dedup.json"),
                            ("align_weld", "prior_aligned.json"),
                            ("merge", output_path.name)]:
        path = output_dir / filename
        path.write_text(json.dumps(snapshots[stage]) + "\n")
        # Only the final stage is a fully prepared input. Intermediate snapshots are for evaluation.
        if stage == "merge":
            report["outputs"][filename] = file_digest(path)
    (output_dir / REPORT_NAME).write_text(json.dumps(report, indent=2) + "\n")
    return output_path, report
