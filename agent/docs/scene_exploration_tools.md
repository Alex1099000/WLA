# Scene Exploration Tools

Use these tools before committing to a layout. Their job is to help you build a reliable mental model of the scan: bounds, floor/ceiling height, visible walls, occlusions, and likely wall evidence.

## Recommended Flow

1. Call `inspect_mesh` first to get scene bounds and approximate floor/ceiling Z.
2. Call `render_topdown_view` to understand the global footprint.
3. Call `find_axis_aligned_wall_candidates` only as a coarse hint for X/Y-aligned walls.
4. Review and record useful axis-aligned evidence with `record_wall_evidence`.
5. Call `find_potential_wall` for missed-wall regions and diagonal/non-axis-aligned hints; read `dominant_normal_deg` when present.
6. Call `render_room_view` from selected positions to inspect ambiguous areas from inside the room.
7. Re-call `render_topdown_view` or `render_region_topdown` on later turns when you need coordinates or a local plan crop.

Do not treat any single exploration output as final layout truth. Mesh scans can contain missing walls, furniture, reconstruction noise, and ceiling artifacts.
Before finalizing, check the renders and `find_potential_wall` orientation hints for diagonal or otherwise non-axis-aligned wall evidence.

## `inspect_mesh`

Purpose: get basic geometry facts before deciding camera positions or wall heights.

Use when:
- Starting a new scene.
- You need XY bounds for camera placement.
- You need approximate `z_min`/`z_max` for wall hypotheses.

Required arguments: none.

Optional arguments: none.

Read these result fields:
- `bounds.min`, `bounds.max`, `bounds.extent`: use for room footprint and camera positions.
- `height_estimate.floor_z_p01`: useful lower wall bound.
- `height_estimate.ceiling_z_p99`: useful upper wall bound, but verify visually.
- `coordinate_frame_note`: confirms the assumption that Z is vertical.

Agent guidance:
- Use bounds to avoid placing cameras outside the scene.
- Do not blindly set wall `z_max` to ceiling percentile if the scan has ceiling clutter; use renders to confirm.

## `render_topdown_view`

Purpose: get a global visual view of the room footprint.

Use when:
- You need to understand room shape, scan coverage, and likely wall lines.
- You want to inspect proposed wall overlays in global context.
- You need a coordinate grid for estimating wall endpoints.

Required arguments: none.

Optional arguments:
- `grid`: set `true` when estimating coordinates.
- `wall_overlays`: optional explicit wall segment JSON objects to draw. If omitted, no layout walls are drawn.
- `remove_ceiling`: usually keep `true`.

Read these result fields:
- `wall_overlays`: resolved wall metadata when overlays were supplied.
- `grid`: cell size when `grid=true`.

Agent guidance:
- Use top-down renders to choose candidate wall endpoints, not just wall center lines.
- If a wall is near the scan border, rely on padding and grid labels before choosing coordinates.
- If `wall_overlays` look plausible top-down, still verify from inside the room with `render_room_view`.
- When a grid render gives usable coordinates, record them in the same turn with `record_wall_evidence` using `source: "render_topdown_view"`. Record every distinct wall you can see, including local protrusions and stubs.
- You may call this tool again on later turns when you need a global footprint or coordinates.

## `render_region_topdown`

Purpose: get a high-resolution top-down crop of one local XY region.

Use when:
- A corner, protrusion, alcove, or object-layout conflict is hard to read on the global top-down.
- Room views of a topology region stay occluded or unclear.
- You need local grid coordinates to shorten, extend, add, or move walls.

Required arguments:
- `bbox_xy`: `{x_min, y_min, x_max, y_max}`, `[x_min, y_min, x_max, y_max]`, or `[[x0, y0], [x1, y1]]`.

Optional arguments:
- `grid`: defaults to `true`.
- `wall_overlays`: current and candidate walls to draw in the crop.
- `padding_ratio`: extra framing around the bbox. Defaults to `0.15`.
- `min_extent`: minimum framed size in meters so tiny crops stay readable. Defaults to `1.0`.

Read these result fields:
- `region.requested_bbox_xy` and `region.framed_bbox_xy`.
- `grid`: cell size for the cropped frame.
- `wall_overlays`: resolved overlay metadata.

Agent guidance:
- Use this to inspect the region around found candidate walls; the harness does not invent missing returns for you.
- You may add, move, or resize walls of any local shape after reading the crop.
- Record usable coordinates in the same turn with `source: "render_region_topdown"`, including local protrusions and stubs.

## `render_room_view`

Purpose: inspect local wall evidence and proposed walls from an interior perspective.

Use when:
- Top-down evidence is ambiguous.
- You need to see whether a proposed wall crosses open space, furniture, or missing scan regions.
- You want to inspect a `find_potential_wall` candidate point from nearby camera positions.

Required arguments:
- `question`: the specific question this render should answer, for example `wall_6: is this a real structural wall or furniture/closet clutter?`.
- `position`: camera XY location.
- Provide exactly one of `heading_degrees` or `look_at`.

Optional arguments:
- `camera_height`: default `1.65`.
- `pitch_degrees`: default `-15`.
- `include_minimap`: usually keep `true`.
- `wall_overlays`: optional explicit wall segment JSON objects to draw. If omitted, no layout walls are drawn.

Read these result fields:
- `independent_review`: a stateless visual reviewer verdict. The main agent receives this JSON instead of the raw room-view image.
- `independent_review.answer`: `yes`, `no`, or `unclear` for the render `question`.
- `independent_review.boundary_evidence`, `clutter_evidence`, `visible_issue`, and `notes`: concise visual facts to cite in evidence.
- `independent_review.endpoints_need_change`, `endpoint_change_summary`, and `endpoints_analysis`: whether each visible overlay endpoint matches the room geometry and how it should be shortened or extended.
- `independent_review.topology_analysis`: for multi-overlay regional checks, whether the current or proposed connected boundary path is better supported and how its wall returns connect.
- `independent_review.camera_adjustment`: only when `needs_another_view` or the current frame cannot answer the question. If the wall/region is already clearly visible, `needed` is false and no camera move is suggested.

Agent guidance:
- If some rendering didn't work out (for example, due to occlusion), be sure to redo it.
- After every room view, use `independent_review.answer`, `confidence`, `boundary_evidence`, `clutter_evidence`, and `recommendation` to answer the `question` in your reasoning or evidence note.
- For a topology candidate region, include every listed segment together and inspect it from at least two camera positions. The checkpoint may intentionally provide only one strong line or an approximate orthogonal hint when the tools cannot close a path reliably. Treat its endpoints as uncertain, inspect both ends for returns, and refine the connected path rather than rejecting the region because the initial overlay does not already meet the current walls.
- If `independent_review.answer` is `unclear` or `recommendation` is `needs_another_view`, do not record it as confirmation or rejection; use `camera_adjustment` or inspect the same region with `render_region_topdown` instead of guessing a new pose.
- Do not call `render_room_view` more than 4 times in one assistant turn. Review and record evidence before requesting more views.
- Use `look_at` for inspecting a specific candidate point.
- Use multiple views for important decisions: one looking along the wall, one looking across it.
- Accepting a wall requires at least two renders in which that wall is visible and confirmed as a structural room boundary. A topology-region room view that includes the wall counts.
- A missing wall in the scan does not always mean the geometric wall is invalid.
- A room view that clearly confirms or rejects a wall should be recorded with `record_wall_evidence` using `source: "render_room_view"`.

## `find_axis_aligned_wall_candidates`

Purpose: find strong vertical face histograms for walls parallel to X or Y.

Use when:
- You want quick initial hints in a mostly axis-aligned room.
- You need candidate X/Y coordinates to seed manual wall segments.

Required arguments: none.

Optional arguments:
- `bin_size`: default `0.16`.
- `top_k`: default `4`.
- `z_min`/`z_max` or quantiles: use to focus on wall-height evidence.
- `output_modality`: defaults to `all`, returning both JSON and an annotated image.

Read these result fields:
- `xplanes_top`, `yplanes_top`: ranked axis-aligned plane hints.
- `parameters`: only agent-controlled settings used for the run, such as `bin_size`, `top_k`, and `z_filter`.
- `score`: relative evidence strength, not a final confidence.

Agent guidance:
- This tool only proposes axis-aligned plane coordinates. Convert useful hints into the general wall segment format before probing layout:
- Do not assume all walls are axis-aligned just because this tool only returns X/Y hints.
- Record useful representatives with `record_wall_evidence` using `source: "find_axis_aligned_wall_candidates"`. Deduplicate adjacent bins that describe the same physical wall.

```json
{
  "id": "wall_0",
  "left": [-3.35, -3.2],
  "right": [-3.35, 3.2],
  "z_min": 0.0,
  "z_max": 2.35
}
```

## `find_potential_wall`

Purpose: find coarse missed-wall regions not covered by known walls, including local orientation hints for possible diagonal walls.

Use when:
- Top-down or room-view evidence suggests a missing wall.
- Axis-aligned candidates show diffuse adjacent bins that might be a diagonal wall.
- You need a fallback search after recording obvious axis-aligned candidates.

Required arguments: none.

Optional arguments:
- `known_walls`: accepted or strong wall overlays to suppress before searching for missing regions.
- `ignored_regions`: rejected regions to ignore, usually copied from `ignore_region_hint`.
- `bin_size`: default `0.30`.
- `ignore_radius`: default `0.60`.
- `top_k`: default `8`.
- `z_min`/`z_max` or quantiles: use to focus on wall-height evidence.
- `output_modality`: use `all` when you want both JSON and an annotated top-down image with a coordinate grid plus candidate points/orientations.

Read these result fields:
- `ranked_candidates`: candidate regions with `center_xy`, `score`, and `ignore_region_hint`.
- `dominant_normal_deg`: local dominant horizontal normal angle in `[0, 180)`, or `null` if too little wall-like evidence exists.
- `normal_peak_strength`: how concentrated the local normal histogram is. Values `>= 0.5` are stronger planar hints.
- `wall_like_triangle_count`: number of local wall-like triangles used for orientation.
- `approx_endpoints`: rough local support-segment endpoints when they can be estimated.
- `approx_length`: rough length of the local support segment.
- `endpoint_estimate_method`: `local_support_segment` when endpoints come from local support quantiles.

Agent guidance:
- Record useful candidates with `record_wall_evidence` using `source: "find_potential_wall"`.
- If `dominant_normal_deg` is non-axis-aligned and `normal_peak_strength >= 0.5`, treat the candidate as a likely diagonal wall hint, not as final geometry.
- Treat `approx_endpoints` as estimate-only coordinates for orientation. You may freely change them based on room topology, top-down footprint, and room-view evidence.
- If `dominant_normal_deg` is near 0°, 90°, or 180°, rely on `find_axis_aligned_wall_candidates` for axis-aligned coordinates.
- If `dominant_normal_deg` is null or weak, treat it as an unoriented density hint and inspect with `render_room_view` before rejection.

