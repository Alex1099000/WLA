# File Management Tools

Use these tools when the agent needs to inspect the allowed documentation or the current wall-memory file.

The file-management tools accept short virtual paths only:
- Use `wall_candidates.json` for durable working memory about candidate walls.
- Use `session_log.md` only if a run-specific note file exists.
- Use only these documentation files: `docs/overview.md`, `docs/probing_layout_tools.md`, `docs/scene_exploration_tools.md`, and `docs/file_management_tools.md`.

Do not use absolute paths, parent-directory segments, or repository-internal paths.

Current layout authoring contract:
- `wall_candidates.json` is the source of truth for the OpenRouter agent.
- Update wall memory with `record_wall_evidence`; do not manually rewrite JSON during normal operation.
- The final layout is derived automatically from walls whose `status` is `accepted`.
- Accepted walls must include `best_estimate` with either `endpoints` or `left`/`right`, plus numeric `z_min` and `z_max`.
- Finish only after every discovered wall hypothesis is either `accepted` or `rejected`.

## Recommended Flow

1. Inspect scene evidence and propose wall hypotheses.
2. After each relevant tool result, and almost every turn, call `record_wall_evidence` to update `wall_candidates.json`. Write `candidate`/`need_check` as soon as you have approximate endpoints; do not wait until a wall is ready to accept.
3. Pass explicit wall JSON to render/scoring tools when probing a hypothesis.
4. Accept walls only when the evidence and topology meet the quality bar.
5. Reject false candidates only after visual evidence shows no structural wall surface.
6. Finish only when no wall remains in `candidate` or `need_check`.

## `wall_candidates.json`

Purpose: preserve coordinate evidence, status, and confidence for each discovered wall hypothesis across turns.

OpenRouter evidence-log shape:

```json
{
  "walls": [
    {
      "wall_id": "partition_west",
      "status": "need_check",
      "confidence": 0.45,
      "confidence_note": "topdown boundary is visible but still needs a room view",
      "best_estimate": {
        "endpoints": [[1.1, -1.4], [1.5, -2.8]],
        "z_min": 0.0,
        "z_max": 2.65
      },
      "evidence": [
        {
          "turn": 3,
          "source": "find_potential_wall",
          "center_xy": [1.36, -1.89],
          "score": 0.196,
          "note": "candidate region worth checking with room view"
        }
      ]
    }
  ]
}
```

Use `record_wall_evidence` to update this file. Keep evidence entries concise: store coordinate estimates, scores, artifacts, camera poses, and conclusions, not full tool outputs. The `turn` key belongs inside each evidence entry, not at the top level.

Final layout derivation is strict:
- `candidate` and `need_check` walls block final layout generation.
- `rejected` walls are ignored by the final layout.
- `accepted` walls are included only if `best_estimate` has valid endpoints and height.
- A run with no accepted walls does not produce a final wall layout.

## `record_wall_evidence`

Purpose: append one or more evidence entries to `wall_candidates.json` and update the current status, confidence, note, and best coordinate estimate for one wall hypothesis.

Use when:
- A tool call produced coordinate evidence for a wall hypothesis.
- A top-down or room-view image changed your confidence.
- You need to create a new wall hypothesis from an axis candidate, diagonal candidate, density peak, grid estimate, room view, or score.

Required arguments:
- `wall_id`: stable identifier for the wall hypothesis.
- `status`: one of `candidate`, `need_check`, `accepted`, `rejected`.
- `confidence`: current confidence from `0.0` to `1.0`.
- `confidence_note`: one sentence explaining the confidence.
- `evidence`: one compact evidence object. It must include `source`, `note`, and coordinates.

Optional arguments:
- `best_estimate`: current best coordinate estimate, usually `endpoints`, `z_min`, and `z_max`. Accepted walls require this field.
- `evidence_entries`: a list of evidence objects for the same wall. Use this when one turn analyzed multiple tool sources, such as `render_topdown_view` and `render_room_view`.

If `confidence_note` mentions evidence from multiple tools, use `evidence_entries` and create one evidence entry per tool. Do not merge multiple tool sources into one evidence entry.

`source` must be the exact tool name that produced the information:
- `find_axis_aligned_wall_candidates`
- `render_topdown_view`
- `render_region_topdown`
- `render_room_view`
- `score_wall_support`
- `find_potential_wall`

Every evidence entry must include coordinates. Use whichever shape best matches the source:
- `approx_endpoints`: for coarse wall segment estimates from candidate tools.
- `endpoints`: for refined wall segment estimates.
- `left` and `right`: for explicit wall endpoints.
- `center_xy`: for density peak or point evidence.
- `wall`: for a scored wall object.
- `coordinates`: for a copied current estimate.

For axis-aligned candidate evidence, store only `coordinates.approx_endpoints`; do not store candidate internals such as `axis`, `coordinate`, `bin_min`, or `bin_max`.

If an evidence entry omits coordinate fields but `best_estimate` is provided, the tool copies `best_estimate` into `evidence.coordinates`.

Example:

```json
{
  "wall_id": "partition_west",
  "status": "need_check",
  "confidence": 0.45,
  "confidence_note": "topdown and density evidence agree, but room view is still needed",
  "best_estimate": {
    "endpoints": [[1.1, -1.4], [1.5, -2.8]],
    "z_min": 0.0,
    "z_max": 2.65
  },
  "evidence": {
    "source": "render_topdown_view",
    "endpoints": [[1.1, -1.4], [1.5, -2.8]],
    "artifact": "turn_05_render_topdown_view_output_path_0001.png",
    "note": "diagonal boundary is visible against grid labels"
  }
}
```

## `read_file`

Purpose: read an exact file with stable line numbers.

Use when:
- You need to inspect `wall_candidates.json` or allowed agent documentation.
- You want a small window of a large file.

Arguments:
- `path`: `wall_candidates.json`, `session_log.md`, `docs/overview.md`, `docs/probing_layout_tools.md`, `docs/scene_exploration_tools.md`, or `docs/file_management_tools.md`.
- `offset`: optional 1-indexed starting line.
- `limit`: optional maximum number of lines.

Returns:
- A string where each line is formatted as `L{line_number}: {content}`.

Agent guidance:
- Treat `L123:` prefixes as metadata, not file content.
- Use `offset` and `limit` to keep context small.

Example:

```json
{
  "path": "docs/overview.md",
  "offset": 1,
  "limit": 40
}
```

