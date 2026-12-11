# Probing Layout Tools

Use these tools after you have one or more layout hypotheses. Their job is to test wall segments, visualize them, and find likely missing evidence.

## Wall Segment Format

When a tool asks for a wall JSON object, use the current `best_estimate` from
`wall_candidates.json` or describe a temporary wall to test. Use this shape:

Tool wall JSON format:

```json
{
  "id": "wall_0",
  "left": [-3.35, -3.2],
  "right": [-3.35, 3.2],
  "z_min": 0.0,
  "z_max": 2.35,
  "thickness": 0.12,
  "color": "#ff3333"
}
```

Required fields: `id`, `left`, `right`, `z_min`, `z_max`.

Optional visual fields: `thickness`, `color`, `label`, `face_opacity`,
`top_face_opacity`, `edge_radius`.

`left` and `right` are just endpoint names. Keep them stable while refining the
same wall. Wall segments can be diagonal; do not force endpoints to share X or Y.

For accepted walls, keep the final coordinates in `wall_candidates.json` under
`best_estimate` with either `endpoints: [[x0, y0], [x1, y1]]` or explicit
`left`/`right`, plus numeric `z_min` and `z_max`.


## `score_wall_support`

Purpose: quantify how much vertical mesh evidence lies near a proposed wall segment.

Use when:
- You proposed a wall and want a diagnostic support number.
- You are comparing two possible wall placements.
- You want to identify walls that need visual inspection because scan support is weak.

Required arguments:
- `wall`: one wall segment JSON object with `left`, `right`, `z_min`, `z_max`.

Optional arguments:
- `support_half_width`: default `0.20`, so faces within 20 cm of the segment centerline count.
- `segment_length`: default `0.25`, used for internal support bins.
- `min_segment_support_area`: default `0.01`, minimum area for a length segment to count as supported.
- `z_min`, `z_max`: optional overrides for `wall.z_min` and `wall.z_max`.

Formula:

```text
wall_length = distance(left, right)
wall_height = z_max - z_min
wall_area = wall_length * wall_height

supporting_face_area = sum(face_area * normal_xy_strength)
support_ratio = supporting_face_area / wall_area
```

A face contributes when:
- it is selected by the tool's internal vertical-face filter
- `centroid.z` is inside `[z_min, z_max]`
- the XY distance from the face centroid to the wall segment is at most `support_half_width`
- the projection of the face centroid falls between `left` and `right`

Read these result fields:
- `support_ratio`: area evidence normalized by the wall rectangle area.
- `note`: reminder that low support is not a hard rejection.

Agent guidance:
- Treat `support_ratio` as diagnostic evidence, not a stop factor.
- Low support can mean scan gaps, occlusion, noise, glass, or reconstruction failure.
- High support does not guarantee the wall is semantically correct; verify visually.
- Record meaningful support changes with `record_wall_evidence` using `source: "score_wall_support"`.

## `find_potential_wall`

Purpose: find a coarse high-density bin that is not already covered by known wall segments.

Use when:
- Your current layout may be missing a wall.
- Density map shows wall-like evidence outside your current wall set.
- You want a next place to inspect, not a final wall segment.

Required arguments:
- `known_walls`: explicit list of wall segment JSON objects. A bin is skipped if its center is within `bin_size / 2` of the closest point on any known wall segment.

Optional arguments:
- `ignored_regions`: rejected candidate regions from previous calls.
- `bin_size`: default `0.30`, fine enough to surface short/diagonal wall hints.
- `ignore_radius`: default `0.60`.
- `top_k`: default `8`.
- `z_min_quantile`: default `0.60`, reducing low furniture evidence.

How the candidate point is computed:

```text
center_xy = [
  x_min + (ix + 0.5) * bin_size,
  y_min + (iy + 0.5) * bin_size
]
```

The returned point is the approximate center of the highest-density uncovered `bin_size x bin_size` cell. It is not a wall endpoint and not a complete wall.

Read these result fields:
- `candidate_point.center_xy`: approximate point to inspect.
- `score`: density evidence in that coarse bin.
- `dominant_normal_deg`: local dominant horizontal normal angle, if enough wall-like triangles exist.
- `normal_peak_strength`: local orientation confidence; `>= 0.5` is a stronger planar hint.
- `wall_like_triangle_count`: number of local wall-like triangles used for orientation.
- `approx_endpoints`, `approx_length`, `endpoint_estimate_method`: rough local support-segment geometry when available.
- `ranked_candidates`: alternative candidate points.
- `ignore_region_hint`: pass this into the next call if visual inspection rejects the point.
- `wall_coverage_distance`: equals `bin_size / 2`.

Agent guidance:
- After getting `candidate_point`, render around it with `render_topdown_view` and `render_room_view`.
- If `dominant_normal_deg` is non-axis-aligned and `normal_peak_strength >= 0.5`, treat it as a likely diagonal wall hint and use the angle to choose targeted render views.
- Treat `approx_endpoints` as an initial orientation aid only; adjust endpoints freely based on room geometry and visual evidence.
- If the point is furniture or noise, pass `ignore_region_hint` back as `ignored_regions`.
- To create a wall from this point, infer a segment from surrounding visual/density evidence, then express it with `left/right/z_min/z_max`.
- Choose which `ranked_candidates` matter; record useful ones with `record_wall_evidence` using `source: "find_potential_wall"`.
- Do not reject a recorded density candidate until a `render_room_view` evidence entry shows no wall surface there.

## `render_topdown_view` With Wall Overlays

Purpose: inspect proposed wall segments globally.

Use when:
- You changed wall endpoints.
- You want to see whether walls close the room footprint.
- You need to compare multiple wall hypotheses.

Required arguments: none.

Optional arguments:
- `wall_overlays`: explicit wall segment JSON objects to draw. If omitted, no layout walls are drawn.
- `grid`: set `true` when refining endpoints.
- `remove_ceiling`: usually keep `true`.

Agent guidance:
- if some rendering didn't work out (for example, due to occlusion), be sure to redo it.
- Use distinct `id` and `color` for each wall.
- Check whether endpoints meet plausible corners.
- Look for walls crossing obvious open areas.
- When grid labels refine coordinates, record that in the same turn with `record_wall_evidence` using `source: "render_topdown_view"`. Record every distinct wall you can see, including local protrusions and stubs.
- You may re-call this on later turns when you need a global footprint reminder.

## `render_region_topdown`

Purpose: inspect a local plan region at high resolution.

Use when:
- A topology checkpoint, corner, or object-layout conflict needs coordinates.
- Room views cannot resolve whether a found candidate is a protrusion, a shift, or clutter.

Required arguments:
- `bbox_xy`: the local crop.

Optional arguments:
- `wall_overlays`: current and candidate walls.
- `grid`: defaults to `true`.

Agent guidance:
- The crop shows the walls already found; you decide whether to add, move, or resize walls in that region.
- Record usable local coordinates in the same turn with `source: "render_region_topdown"`, including local protrusions and stubs.

## `render_room_view` With Wall Overlays

Purpose: inspect proposed walls from inside the room.

Use when:
- Top-down evidence is ambiguous.
- A wall has low `score_wall_support`.
- You need to check whether an overlay aligns with visible geometry.

Required arguments:
- `question`: the specific question this render should answer, for example `wall_6: is this a real structural wall or furniture/closet clutter?`.
- `position`: camera XY.
- `heading_degrees` or `look_at`: use `look_at` for a specific wall or candidate point.

Optional arguments:
- `wall_overlays`: explicit wall segment JSON objects to draw. If omitted, no layout walls are drawn.
- `include_minimap`: keep `true`; it shows wall footprints and camera pose.

Read these result fields:
- `independent_review`: a stateless visual reviewer verdict. The main agent receives this JSON instead of the raw room-view image.
- `independent_review.answer`: `yes`, `no`, or `unclear` for the render `question`.
- `independent_review.boundary_evidence`, `clutter_evidence`, and `notes`: concise visual facts to cite in evidence.
- `independent_review.endpoints_need_change`, `endpoint_change_summary`, and `endpoints_analysis`: explicit endpoint visibility/alignment decisions and approximate edit recommendations.
- `independent_review.topology_analysis`: a connected-path decision when current and proposed walls are rendered together as one region.
- `independent_review.camera_adjustment`: suggested next camera pose from the minimap only when another view is needed. A clear accept/reject review does not include a camera move.

Agent guidance:
- After every room view, use `independent_review` to answer the `question` in your reasoning or evidence note.
- For a topology checkpoint, render every listed candidate segment together (plus affected current walls when useful) from two distinct positions. A fallback checkpoint may contain one strong segment or a weak orthogonal supporting hint rather than a closed path. Treat all shown endpoints as approximate: inspect both ends for returns and decide how to shorten, extend, or reposition the candidate before editing the layout.
- If `independent_review.answer` is `unclear` or `recommendation` is `needs_another_view`, do not record it as confirmation or rejection; use `camera_adjustment` or `render_region_topdown` instead of guessing a new pose.
- Do not call `render_room_view` more than 4 times in one assistant turn. Review and record evidence before requesting more.
- A wall needs at least two renders in which it is visible before acceptance. A topology-region room view that includes the wall counts.
- Look both along and across the wall.
- If the scan is sparse, combine visual reasoning with geometric consistency.
- Record clear visual confirmation, trim, or still-open `need_check` evidence in the same turn with `record_wall_evidence` using `source: "render_room_view"`.

