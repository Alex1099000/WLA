"""MCP server for the two-phase refine agent (copy of the root mcp_layout_server.py).

Launched by refine_agent/run_mcp_server.sh from the MCP config refine_agent/claude_batch_runner.py
writes for each batch. It imports this directory's mcp_layout_runtime and the repo's tools.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# this directory first (its mcp_layout_runtime), then the repo root (runner, tools, agent_tools)
sys.path[1:1] = [str(Path(__file__).resolve().parents[1])]

from mcp.server.fastmcp import FastMCP

from mcp_layout_runtime import (
    LayoutMcpError,
    create_layout_run as create_run,
    ensure_repo_cwd,
    execute_layout_tool,
    finish_layout as finish_run,
    json_text,
    resume_layout_run as resume_run,
)

ensure_repo_cwd()
mcp = FastMCP("refine-layout-tools")


def _ok(payload: dict[str, Any]) -> str:
    return json_text(payload)


async def _call(fn, **kwargs: Any) -> str:
    try:
        return _ok(await fn(**kwargs))
    except LayoutMcpError as exc:
        return _ok(exc.payload)


async def _tool(name: str, args: dict[str, Any] | None = None) -> str:
    try:
        return _ok(await execute_layout_tool(name, args or {}))
    except LayoutMcpError as exc:
        return _ok(exc.payload)


@mcp.tool()
async def create_layout_run(
    mesh_path: str,
    timestamp: str | None = None,
    predictions_path: str | None = None,
    prior_layout_path: str | None = None,
) -> str:
    """Create a fresh runs_claude/<timestamp> workspace for one mesh scene.

    Pass prior_layout_path to seed wall_candidates.json from a batch layout JSON
    keyed by scene_id. Omit it to start from an empty wall memory.
    """

    return await _call(
        create_run,
        mesh_path=mesh_path,
        timestamp=timestamp,
        predictions_path=predictions_path,
        prior_layout_path=prior_layout_path,
    )


@mcp.tool()
async def resume_layout_run(run_root: str) -> str:
    """Resume an existing runs_claude/<id> workspace created by create_layout_run."""

    return await _call(resume_run, run_root=run_root)


@mcp.tool()
async def inspect_mesh() -> str:
    """Inspect the configured mesh bounds, counts, and coordinate frame."""

    return await _tool("inspect_mesh")


@mcp.tool()
async def render_topdown_view(
    grid: bool = False,
    wall_overlays: list[dict[str, Any]] | None = None,
    remove_ceiling: bool = True,
) -> str:
    """Render a top-down mesh view, optionally with wall overlays."""

    return await _tool(
        "render_topdown_view",
        {"grid": grid, "wall_overlays": wall_overlays or [], "remove_ceiling": remove_ceiling},
    )


@mcp.tool()
async def render_region_topdown(
    bbox_xy: dict[str, float] | list[float] | list[list[float]],
    grid: bool = True,
    wall_overlays: list[dict[str, Any]] | None = None,
    remove_ceiling: bool = True,
    padding_ratio: float = 0.15,
    min_extent: float = 1.0,
) -> str:
    """Render a high-resolution top-down crop of a local XY region."""

    return await _tool(
        "render_region_topdown",
        {
            "bbox_xy": bbox_xy,
            "grid": grid,
            "wall_overlays": wall_overlays or [],
            "remove_ceiling": remove_ceiling,
            "padding_ratio": padding_ratio,
            "min_extent": min_extent,
        },
    )


@mcp.tool()
async def render_room_view(
    question: str,
    position: list[float],
    heading_degrees: float | None = None,
    look_at: list[float] | None = None,
    camera_height: float = 1.65,
    pitch_degrees: float = -15.0,
    fov_degrees: float = 115.0,
    include_minimap: bool = True,
    wall_overlays: list[dict[str, Any]] | None = None,
) -> str:
    """Render an egocentric room view. Do not inspect the PNG; spawn room-view-reviewer."""

    args: dict[str, Any] = {
        "question": question,
        "position": position,
        "camera_height": camera_height,
        "pitch_degrees": pitch_degrees,
        "fov_degrees": fov_degrees,
        "include_minimap": include_minimap,
        "wall_overlays": wall_overlays or [],
    }
    if heading_degrees is not None:
        args["heading_degrees"] = heading_degrees
    if look_at is not None:
        args["look_at"] = look_at
    return await _tool("render_room_view", args)


@mcp.tool()
async def find_axis_aligned_wall_candidates(
    bin_size: float = 0.08,
    top_k: int = 10,
    z_min: float | None = None,
    z_max: float | None = None,
    z_min_quantile: float = 0.05,
    z_max_quantile: float = 0.98,
    output_modality: str = "all",
) -> str:
    """Find strong axis-aligned wall candidate planes."""

    return await _tool(
        "find_axis_aligned_wall_candidates",
        {
            "bin_size": bin_size,
            "top_k": top_k,
            "z_min": z_min,
            "z_max": z_max,
            "z_min_quantile": z_min_quantile,
            "z_max_quantile": z_max_quantile,
            "output_modality": output_modality,
        },
    )


@mcp.tool()
async def score_wall_support(
    wall: dict[str, Any],
    support_half_width: float = 0.08,
    segment_length: float = 0.25,
    min_segment_support_area: float = 0.03,
    z_min: float | None = None,
    z_max: float | None = None,
    remove_ceiling: bool | None = None,
) -> str:
    """Score mesh support. wall requires id/left/right/z_min/z_max.

    For height-band checks pass remove_ceiling=False HERE, as a top-level argument,
    never inside wall. Use identical settings for the below/above bands.
    """

    return await _tool(
        "score_wall_support",
        {
            "wall": wall,
            "support_half_width": support_half_width,
            "segment_length": segment_length,
            "min_segment_support_area": min_segment_support_area,
            "z_min": z_min,
            "z_max": z_max,
            **({"remove_ceiling": remove_ceiling} if remove_ceiling is not None else {}),
        },
    )


@mcp.tool()
async def find_potential_wall(
    known_walls: list[dict[str, Any]] | None = None,
    ignored_regions: list[dict[str, Any]] | None = None,
    output_modality: str = "json",
    bin_size: float = 0.30,
    ignore_radius: float = 0.60,
    top_k: int = 8,
    grid: bool = True,
    z_min: float | None = None,
    z_max: float | None = None,
    z_min_quantile: float = 0.60,
    z_max_quantile: float = 0.99,
    normal_z_max_abs: float = 0.28,
    remove_ceiling: bool = True,
    ceiling_z_quantile: float = 0.97,
    min_ceiling_xy_coverage: float = 0.2,
) -> str:
    """Find coarse missing-wall hints away from known walls, with local orientation hints."""

    return await _tool(
        "find_potential_wall",
        {
            "known_walls": known_walls or [],
            "ignored_regions": ignored_regions or [],
            "output_modality": output_modality,
            "bin_size": bin_size,
            "ignore_radius": ignore_radius,
            "top_k": top_k,
            "grid": grid,
            "z_min": z_min,
            "z_max": z_max,
            "z_min_quantile": z_min_quantile,
            "z_max_quantile": z_max_quantile,
            "normal_z_max_abs": normal_z_max_abs,
            "remove_ceiling": remove_ceiling,
            "ceiling_z_quantile": ceiling_z_quantile,
            "min_ceiling_xy_coverage": min_ceiling_xy_coverage,
        },
    )


@mcp.tool()
async def record_wall_evidence(
    wall_id: str,
    status: str,
    confidence: float,
    confidence_note: str,
    evidence: dict[str, Any] | None = None,
    evidence_entries: list[dict[str, Any]] | None = None,
    best_estimate: dict[str, Any] | None = None,
) -> str:
    """Append evidence to wall_candidates.json and update one wall hypothesis."""

    return await _tool(
        "record_wall_evidence",
        {
            "wall_id": wall_id,
            "status": status,
            "confidence": confidence,
            "confidence_note": confidence_note,
            "evidence": evidence,
            "evidence_entries": evidence_entries,
            "best_estimate": best_estimate,
        },
    )


@mcp.tool()
async def read_file(path: str, offset: int | None = None, limit: int | None = None) -> str:
    """Read an allowed workspace file using workspace-relative paths."""

    return await _tool("read_file", {"path": path, "offset": offset, "limit": limit})


@mcp.tool()
async def finish_layout() -> str:
    """Export the final layout from accepted walls, or block if wall_candidates.json is not ready."""

    try:
        return _ok(await finish_run())
    except LayoutMcpError as exc:
        return _ok(exc.payload)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
