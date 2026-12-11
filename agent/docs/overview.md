# Room Layout Tool Overview

Read this file first. It tells you which tool category to use and where to find the detailed documentation for each tool.

Maintain wall hypotheses in `wall_candidates.json`. The final layout is derived automatically from accepted walls in that file.

## Categories

### Scene Exploration

Use these tools to understand the scan before proposing or editing a layout.

Detailed guide: [`docs/scene_exploration_tools.md`](scene_exploration_tools.md)

Tools:
- `inspect_mesh`: read mesh bounds, point/cell counts, and rough floor/ceiling Z. Details: [`scene_exploration_tools.md`](scene_exploration_tools.md#inspect_mesh).
- `render_topdown_view`: render a global top-down image for footprint, orientation, grid reading, and optional wall overlays. Details: [`scene_exploration_tools.md`](scene_exploration_tools.md#render_topdown_view).
- `render_region_topdown`: render a high-resolution top-down crop of a local `bbox_xy` for corners, protrusions, and object-layout conflicts. Details: [`scene_exploration_tools.md`](scene_exploration_tools.md#render_region_topdown).
- `render_room_view`: render an in-room perspective view from a chosen camera pose, with a required `question` stating what the view should answer. Details: [`scene_exploration_tools.md`](scene_exploration_tools.md#render_room_view).
- `find_axis_aligned_wall_candidates`: get coarse X/Y-aligned wall-plane hints. Details: [`scene_exploration_tools.md`](scene_exploration_tools.md#find_axis_aligned_wall_candidates).
- `find_potential_wall`: get coarse missed-wall regions and local orientation hints for possible diagonal walls. Details: [`scene_exploration_tools.md`](scene_exploration_tools.md#find_potential_wall).

### Probing Layout

Use these tools after you have wall hypotheses and need to test, visualize, or refine them.

Detailed guide: [`docs/probing_layout_tools.md`](probing_layout_tools.md)

Tools:
- `score_wall_support`: score mesh evidence near a proposed wall segment. Details: [`probing_layout_tools.md`](probing_layout_tools.md#score_wall_support).
- `find_potential_wall`: find a coarse high-density bin that may indicate a missed wall. Details: [`probing_layout_tools.md`](probing_layout_tools.md#find_potential_wall).
- `record_wall_evidence`: update the `wall_candidates.json` evidence log after relevant tool calls.
- `render_topdown_view` with `wall_overlays`: inspect proposed wall segments in global context. Details: [`probing_layout_tools.md`](probing_layout_tools.md#render_topdown_view-with-wall-overlays).
- `render_region_topdown` with `wall_overlays`: inspect a local region at high resolution. Details: [`probing_layout_tools.md`](probing_layout_tools.md#render_region_topdown).
- `render_room_view` with `wall_overlays`: inspect proposed wall segments from inside the room with minimap context. Details: [`probing_layout_tools.md`](probing_layout_tools.md#render_room_view-with-wall-overlays).

### File Management

Use this tool when you need to inspect workspace memory or the allowed documentation files.

Detailed guide: [`docs/file_management_tools.md`](file_management_tools.md)

Tools:
- `read_file`: read an exact workspace-relative file with line numbers. Details: [`file_management_tools.md`](file_management_tools.md#read_file).

Working memory:
- OpenRouter uses `wall_candidates.json` as an evidence log with `walls`, per-wall `status`, `confidence`, `best_estimate`, and ordered `evidence`. Each evidence entry has its own `turn` and coordinate fields.
- Use `record_wall_evidence` to update it.
- Accepted walls must include `best_estimate` with endpoints or left/right plus numeric `z_min` and `z_max`.
- Finish only when every discovered wall is either `accepted` or `rejected`.

## How To Use This Documentation

1. Decide whether you are exploring the scene, probing a layout hypothesis, or managing files.
2. Open the corresponding detailed guide linked above.
3. Read the specific tool section before calling that tool.
4. Prefer a small loop: inspect evidence, render, update wall memory, then verify again. Almost every turn should call `record_wall_evidence` for new or updated walls; write `candidate`/`need_check` as soon as you have approximate endpoints.

Important: scan evidence is diagnostic, not absolute truth. Low wall support can happen because of occlusion, noise, or reconstruction gaps.

