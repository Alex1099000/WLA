"""Compact agent-facing tool outputs to match the OpenRouter runner."""

from __future__ import annotations

from typing import Any


def compact_agent_result(tool_name: str, result: Any) -> Any:
    if not isinstance(result, dict):
        return result
    if tool_name == "inspect_mesh":
        return _pick(result, ["geometry_type", "vertex_count", "triangle_count", "bounds", "height_estimate", "coordinate_frame_note"])
    if tool_name == "render_topdown_view":
        return {
            "wall_overlays": _summarize_wall_overlays(result.get("wall_overlays")),
            "grid": result.get("grid"),
        }
    if tool_name == "render_region_topdown":
        return {
            "region": result.get("region"),
            "wall_overlays": _summarize_wall_overlays(result.get("wall_overlays")),
            "grid": result.get("grid"),
        }
    if tool_name == "render_room_segmentation":
        segmentation = result.get("segmentation")
        return {
            "segmentation": _remove_paths_and_heavy_fields(segmentation),
            "wall_overlays": _summarize_wall_overlays(result.get("wall_overlays")),
            "grid": result.get("grid"),
        }
    if tool_name == "check_object_bboxes":
        return {
            "object_bboxes": _remove_paths_and_heavy_fields(result.get("object_bboxes")),
            "wall_overlays": _summarize_wall_overlays(result.get("wall_overlays")),
            "grid": result.get("grid"),
        }
    if tool_name == "render_room_view":
        return {
            "room_view": result.get("room_view"),
            "minimap": _summarize_minimap(result.get("minimap")),
            "wall_overlays": _summarize_wall_overlays(result.get("wall_overlays")),
            "independent_review": _remove_paths_and_heavy_fields(
                result.get("independent_review")
            ),
        }
    if tool_name == "find_axis_aligned_wall_candidates":
        analysis = result.get("analysis") if isinstance(result.get("analysis"), dict) else result
        return {
            "vertical_faces": analysis.get("vertical_faces"),
            "parameters": _remove_paths_and_heavy_fields(analysis.get("parameters")),
            "xplanes_top": _remove_paths_and_heavy_fields(analysis.get("xplanes_top")),
            "yplanes_top": _remove_paths_and_heavy_fields(analysis.get("yplanes_top")),
            "image": _remove_paths_and_heavy_fields(result.get("image")),
        }
    if tool_name == "score_wall_support":
        return _pick(result, ["wall", "wall_length", "wall_height", "wall_area", "support_ratio", "note"])
    if tool_name == "find_potential_wall":
        return {
            "candidate_point": _remove_paths_and_heavy_fields(result.get("candidate_point")),
            "score": _nested_get(result, ["density_peak", "score"]),
            "dominant_normal_deg": result.get("dominant_normal_deg"),
            "normal_peak_strength": result.get("normal_peak_strength"),
            "wall_like_triangle_count": result.get("wall_like_triangle_count"),
            "approx_endpoints": result.get("approx_endpoints"),
            "approx_length": result.get("approx_length"),
            "endpoint_estimate_method": result.get("endpoint_estimate_method"),
            "ranked_candidates": _summarize_ranked_candidates(result.get("ranked_candidates")),
            "ignore_region_hint": _remove_paths_and_heavy_fields(result.get("ignore_region_hint")),
            "wall_coverage_distance": result.get("wall_coverage_distance"),
            "next_step": "Choose useful ranked candidates and record them with source find_potential_wall, including dominant_normal_deg when present; inspect plausible regions before rejection.",
        }
    return _remove_paths_and_heavy_fields(result)


def _pick(source: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    return {key: _remove_paths_and_heavy_fields(source[key]) for key in keys if key in source}


def _nested_get(source: dict[str, Any], keys: list[str]) -> Any:
    current: Any = source
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return _remove_paths_and_heavy_fields(current)


def _summarize_wall_overlays(value: Any) -> Any:
    if not isinstance(value, list):
        return value
    return [
        _pick(overlay, ["id", "label", "left", "right", "z_min", "z_max", "thickness"])
        if isinstance(overlay, dict)
        else overlay
        for overlay in value
    ]


def _summarize_minimap(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    return _pick(value, ["enabled", "camera_position_xy", "camera_heading_degrees", "view_cone_degrees"])


def _summarize_ranked_candidates(value: Any) -> Any:
    if not isinstance(value, list):
        return value
    return [_remove_paths_and_heavy_fields(item) for item in value[:5]]


def _remove_paths_and_heavy_fields(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _remove_paths_and_heavy_fields(inner)
            for key, inner in value.items()
            if key
            not in {
                "output_path",
                "image_path",
                "path",
                "mesh_path",
                "json_path",
                "base_image_path",
            }
        }
    if isinstance(value, list):
        return [_remove_paths_and_heavy_fields(item) for item in value]
    return value
