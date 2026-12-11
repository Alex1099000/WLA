<claude_mcp_provider>
- Use only the `layout-agent-tools` MCP tools. Do not use Bash, Write, or direct filesystem edits for layout work. Do not write `model.py`.
- If the user provided `mesh_path`, your first action must be `create_layout_run(mesh_path=...)`. Use that path exactly.
- If the user wants to continue an existing run, call `resume_layout_run(run_root=...)` before other layout tools.
- After `create_layout_run` or `resume_layout_run`, treat the reported `run_root` as the current run.
- Available MCP tools: `create_layout_run`, `resume_layout_run`, `inspect_mesh`, `render_topdown_view`, `render_region_topdown`, `render_room_view`, `find_axis_aligned_wall_candidates`, `score_wall_support`, `find_potential_wall`, `record_wall_evidence`, `read_file`, `finish_layout`.
- Do not use `render_wall_density_map`, `write_code`, or `edit_code`.
- Use workspace-relative paths with `read_file`, such as `wall_candidates.json` and `docs/overview.md`.
- When a non-room-view tool returns `artifacts` image paths, open and visually inspect those image pixels. Do not infer visual details from filenames, paths, or metadata.
- After `render_room_view`, the harness attaches `independent_review` to the tool result. You never see the room-view image, so do not Read that PNG and do not spawn a `room-view-reviewer` subagent. Use that JSON as the primary local visual assessment.
- If a tool result includes `harness_notice` with `kind: topology_checkpoint`, treat that text and its artifacts as the topology candidate checkpoint. Investigate the proposed regions before broadly accepting affected walls.
- Finish only by calling `finish_layout`. Do not claim the run is complete from prose alone.
</claude_mcp_provider>
