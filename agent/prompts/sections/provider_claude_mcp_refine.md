<claude_mcp_provider>
- Use only the `layout-agent-tools` MCP tools. Do not use Bash, Write, or direct filesystem edits for layout work. Do not write `model.py`.
- If the user provided `mesh_path` and `prior_layout_path`, your first action must be `create_layout_run(mesh_path=..., prior_layout_path=...)`. Use both paths exactly. Do not call `create_layout_run` with only `mesh_path`.
- If `prior_layout_path` is missing, ask for it before creating the run.
- After `create_layout_run`, the returned `layout_prior.walls` are already written to `wall_candidates.json` as `need_check` from `source: layout_prior`. Do not treat memory as empty.
- If the user wants to continue an existing run, call `resume_layout_run(run_root=...)` before other layout tools.
- After `create_layout_run` or `resume_layout_run`, treat the reported `run_root` as the current run.
- After reading `docs/overview.md`, immediately call `render_topdown_view` with all seeded prior walls as `wall_overlays`.
- Available MCP tools: `create_layout_run`, `resume_layout_run`, `inspect_mesh`, `render_topdown_view`, `render_region_topdown`, `render_room_view`, `find_axis_aligned_wall_candidates`, `score_wall_support`, `find_potential_wall`, `record_wall_evidence`, `read_file`, `finish_layout`.
- Do not use `render_wall_density_map`, `write_code`, or `edit_code`.
- Use workspace-relative paths with `read_file`, such as `wall_candidates.json` and `docs/overview.md`.
- When a non-room-view tool returns `artifacts` image paths, open and visually inspect those image pixels. Do not infer visual details from filenames, paths, or metadata.
- After `render_room_view`, the harness attaches `independent_review` to the tool result. You never see the room-view image, so do not Read that PNG and do not spawn a `room-view-reviewer` subagent. Use that JSON as the primary local visual assessment.
- If a tool result includes `harness_notice` with `kind: topology_checkpoint`, treat that text and its artifacts as the topology candidate checkpoint. Investigate the proposed regions before broadly accepting affected walls.
- A `score_wall_support` ratio has no absolute meaning; it compares only offsets of the same wall in the same scene. A real wall scores near zero when it is glazed, recessed, or thinly scanned, so low support never proves a wall is absent and is not a reason to move a wall inward to a line that merely scores higher.
- When `record_wall_evidence` returns a `layout_audit` line or a `prior_check` warning, close it by re-inspecting that region with a render rather than by arguing it away in a `confidence_note`.
- A short segment whose length happens to match a door or window opening is not thereby a door leaf; keep such stubs unless a render shows no surface there.
- Furniture standing where a prior wall runs is not evidence that the boundary is absent: built-in units, shelving, and beds are normally pushed against real walls, so the harness will not record such a rejection until a review reports `can_rule_out_perimeter_wall: true` there.
- Finish only by calling `finish_layout`. Do not claim the run is complete from prose alone.
</claude_mcp_provider>
