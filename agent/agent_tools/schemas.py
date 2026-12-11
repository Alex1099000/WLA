"""Agent-visible tool schemas shared by runners and local CLIs."""

from __future__ import annotations

import copy
from typing import Any

AGENT_VISIBLE_ARGS: dict[str, set[str]] = {
    "inspect_mesh": set(),
    "render_topdown_view": {"grid", "wall_overlays", "remove_ceiling"},
    "render_region_topdown": {
        "bbox_xy",
        "grid",
        "wall_overlays",
        "remove_ceiling",
        "padding_ratio",
        "min_extent",
    },
    "render_room_segmentation": {"grid", "wall_overlays", "remove_ceiling"},
    "render_room_view": {
        "question",
        "position",
        "heading_degrees",
        "look_at",
        "camera_height",
        "pitch_degrees",
        "include_minimap",
        "wall_overlays",
    },
    "find_axis_aligned_wall_candidates": {
        "bin_size",
        "top_k",
        "z_min",
        "z_max",
        "z_min_quantile",
        "z_max_quantile",
        "output_modality",
    },
    "find_diagonal_wall_candidates": {
        "top_k",
        "known_walls",
        "angle_bin_degrees",
        "projection_bin_size",
        "support_half_width",
        "min_score",
        "z_min",
        "z_max",
        "z_min_quantile",
        "z_max_quantile",
        "output_modality",
    },
    "render_wall_density_map": {
        "bin_size",
        "z_min",
        "z_max",
        "z_min_quantile",
        "z_max_quantile",
        "log_scale",
        "grid",
    },
    "score_wall_support": {
        "wall",
        "support_half_width",
        "segment_length",
        "min_segment_support_area",
        "z_min",
        "z_max",
    },
    "find_potential_wall": {
        "output_modality",
        "known_walls",
        "ignored_regions",
        "bin_size",
        "ignore_radius",
        "top_k",
        "grid",
        "z_min",
        "z_max",
        "z_min_quantile",
        "z_max_quantile",
        "normal_z_max_abs",
        "remove_ceiling",
        "ceiling_z_quantile",
        "min_ceiling_xy_coverage",
    },
    "record_wall_evidence": {
        "wall_id",
        "status",
        "confidence",
        "confidence_note",
        "best_estimate",
        "evidence",
        "evidence_entries",
    },
    "validate": {"auto_repair"},
    "read_file": {"path", "offset", "limit"},
}


def filter_tool_schemas_by_name(tools: list[dict[str, Any]], available_names: set[str]) -> list[dict[str, Any]]:
    """Keep only schemas for tools available to the agent."""

    filtered: list[dict[str, Any]] = []
    for tool in tools:
        function = tool.get("function") if isinstance(tool.get("function"), dict) else None
        name = function.get("name") if isinstance(function, dict) else None
        if isinstance(name, str) and name in available_names:
            filtered.append(tool)
    return filtered


def agent_visible_tool_schemas(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove hidden/internal arguments from declarative tool schemas."""

    visible: list[dict[str, Any]] = []
    for tool in tools:
        copied = copy.deepcopy(tool)
        function = copied.get("function") if isinstance(copied.get("function"), dict) else None
        if not function:
            visible.append(copied)
            continue
        name = str(function.get("name") or "")
        allowed = AGENT_VISIBLE_ARGS.get(name)
        parameters = function.get("parameters") if isinstance(function.get("parameters"), dict) else None
        if parameters and allowed is not None:
            properties = parameters.get("properties")
            if isinstance(properties, dict):
                for arg_name in list(properties):
                    if arg_name not in allowed:
                        properties.pop(arg_name, None)
            required = parameters.get("required")
            if isinstance(required, list):
                parameters["required"] = [arg_name for arg_name in required if arg_name in allowed]
        visible.append(copied)
    return visible
