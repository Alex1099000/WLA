"""Tools for the room layout agent."""

from __future__ import annotations

from tools.base import (
    BaseDeclarativeTool,
    BaseToolInvocation,
    ToolParamsModel,
    ToolResult,
    ToolSchema,
    make_tool_schema,
    validate_tool_params,
)
from tools.registry import ToolRegistry


def build_tool_registry() -> ToolRegistry:
    """Build the default tool registry for the layout agent."""

    from tools.diagonal_wall_candidates import DiagonalWallCandidateTool
    from tools.file_management import ReadFileTool
    from tools.find_potential_wall import FindPotentialWallTool
    from tools.inspect_mesh import InspectMeshTool
    from tools.render_room_segmentation import RenderRoomSegmentationTool
    from tools.render_room_view import RenderRoomViewTool
    from tools.render_region_topdown import RenderRegionTopdownTool
    from tools.render_topdown_view import RenderTopdownViewTool
    from tools.validate import ValidateTool
    from tools.wall_candidates import AxisAlignedWallCandidateTool
    from tools.wall_density_map import WallDensityMapTool
    from tools.wall_evidence import RecordWallEvidenceTool
    from tools.wall_scoring import ScoreWallSupportTool

    return ToolRegistry(
        [
            InspectMeshTool(),
            RenderTopdownViewTool(),
            RenderRegionTopdownTool(),
            RenderRoomViewTool(),
            RenderRoomSegmentationTool(),
            AxisAlignedWallCandidateTool(),
            DiagonalWallCandidateTool(),
            WallDensityMapTool(),
            ScoreWallSupportTool(),
            FindPotentialWallTool(),
            RecordWallEvidenceTool(),
            ValidateTool(),
            ReadFileTool(),
        ]
    )


__all__ = [
    "BaseDeclarativeTool",
    "BaseToolInvocation",
    "AxisAlignedWallCandidateTool",
    "DiagonalWallCandidateTool",
    "FindPotentialWallTool",
    "InspectMeshTool",
    "ReadFileTool",
    "RecordWallEvidenceTool",
    "RenderRoomSegmentationTool",
    "RenderRegionTopdownTool",
    "RenderRoomViewTool",
    "RenderTopdownViewTool",
    "ScoreWallSupportTool",
    "WallDensityMapTool",
    "ToolParamsModel",
    "ToolRegistry",
    "ToolResult",
    "ToolSchema",
    "ValidateTool",
    "build_tool_registry",
    "make_tool_schema",
    "validate_tool_params",
]
