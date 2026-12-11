"""Claude Code MCP runtime for the two-phase refine agent (copy of the root mcp_layout_runtime.py).

Differences from the root runtime, all in refine runs (a run created with a prior):

* phase ``extend``: the prior walls are seeded as ``accepted`` and frozen, and the agent only
  looks for and verifies new walls. ``record_wall_evidence`` on a prior wall is refused.
  ``finish_layout`` snapshots the layout as ``wall_candidates.phase1.json`` and
  ``final_walls.phase1.json`` and moves the run to ``extend_done``.
* phase ``fix_prior``: a separate, short session started by refine_agent/claude_batch_runner.py.
  ``resume_layout_run`` returns a top-down render of the whole layout. Only
  ``render_topdown_view``, ``render_region_topdown`` (at most ``FIX_PRIOR_MAX_REGION_RENDERS``),
  ``read_file``, ``record_wall_evidence`` (prior walls only, status ``accepted``) and
  ``finish_layout`` work. ``finish_layout`` moves the run to ``done``.
* Tool results do not carry the whole ``wall_candidates.json``. In ``extend`` they carry the
  agent's own new walls in full, in ``fix_prior`` a one-row-per-wall table of the accepted
  layout. The prior is listed once, as a table, when the run is created or resumed. The full
  file stays available through ``read_file``.
* The layout audit and its finish challenge are off: in ``extend`` the prior walls it would
  point at are frozen, and ``fix_prior`` gets no geometric hints by design.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import shutil
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from agent_tools import execute_agent_tool
from refine_agent import evidence_refine as evidence_policy
from refine_agent import geometry_first_refine as geometry_policy
from claude_cli import ClaudeBinaryError, claude_env, resolve_claude_bin
from layout_postprocess import RAW_BACKUP_NAME, apply_to_run as apply_layout_postprocess
from runner import (
    CANDIDATE_CHECKPOINT_TOOLS,
    DEFAULT_MESH_PATH,
    DEFAULT_PREDICTIONS_PATH,
    ExperimentRun,
    MAX_RENDER_ROOM_VIEW_CALLS_PER_TURN,
    REPO_ROOT,
    ROOM_VIEW_REVIEWER_SYSTEM_PROMPT,
    TOPOLOGY_REGION_REQUIRED_VIEWS,
    _agent_relevant_tool_result,
    _compact_room_view_review,
    _format_candidate_checkpoint_message,
    _parse_reviewer_json,
    _pick,
    _read_if_exists,
    _read_wall_memory,
    _summarize_minimap,
    _summarize_wall_overlays,
    _unavailable_room_view_review,
    _wall_memory_has_geometry,
    _wall_memory_overlays,
    build_final_layout_from_wall_candidates,
)
from tools.layout_audit import (
    audit_wall_candidates,
    best_estimate_segment,
    finish_challenge_text,
    layout_walls_from_candidates,
)
from tools.layout_prior import (
    LayoutPriorError,
    high_confidence_prior_lines,
    load_layout_prior,
    prior_edit_check,
    write_seeded_wall_candidates,
)

RUNS_CLAUDE_DIR = REPO_ROOT / "runs_claude"
TOOLS_CONFIG_NAME = "tools_config.json"
RUN_STATE_NAME = "run_state.json"
PHASE1_CANDIDATES_NAME = "wall_candidates.phase1.json"
PHASE1_WALLS_NAME = "final_walls.phase1.json"
FIX_PRIOR_MAX_REGION_RENDERS = 4
FIX_PRIOR_TOOLS = {"render_topdown_view", "render_region_topdown", "read_file", "record_wall_evidence"}
CHECKPOINT_RESULTS_NAME = "checkpoint_tool_results.json"
_SESSION_LOCK = threading.Lock()
ROOM_VIEW_NEXT_STEP = (
    "The harness already reviewed this image: `independent_review` below is the verdict. Do not "
    "Read the room-view PNG and do not spawn a reviewer subagent. Then call record_wall_evidence "
    "for every wall the review confirms, trims, or leaves need_check."
)
# An explicit id: the alias "opus" resolves to the newest Opus (claude-opus-5-5), not Opus 5.
# The batch runner sets LAYOUT_REVIEWER_MODEL to its --model.
REVIEWER_MODEL = "claude-opus-5"
REVIEWER_TIMEOUT_SEC = 300.0
_REVIEWER_LOCK = threading.Lock()
_REVIEWER_BIN: str | None = None
class LayoutMcpError(Exception):
    def __init__(self, message: str, *, payload: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.payload = payload or {"error": message}


def json_text(payload: dict[str, Any] | object) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False)


def ensure_repo_cwd() -> None:
    os.chdir(REPO_ROOT)


async def create_layout_run(
    mesh_path: str,
    timestamp: str | None = None,
    predictions_path: str | None = None,
    prior_layout_path: str | None = None,
) -> dict[str, Any]:
    resolved_mesh = _resolve_existing_file(mesh_path, default=None, label="mesh_path")
    layout_prior = None
    if prior_layout_path:
        try:
            layout_prior = load_layout_prior(
                mesh_path=resolved_mesh,
                prior_layout_path=_resolve_existing_file(prior_layout_path, label="prior_layout_path"),
            )
        except LayoutPriorError as exc:
            raise LayoutMcpError(str(exc)) from exc
    run_id = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment = ExperimentRun(
        root=RUNS_CLAUDE_DIR / run_id,
        mesh_path=resolved_mesh,
        predictions_path=_resolve_optional_path(predictions_path, DEFAULT_PREDICTIONS_PATH),
        timestamp=run_id,
    )
    experiment.available_tools = _mcp_tool_names()
    experiment.prepare()
    config_extra: dict[str, Any] = {}
    if layout_prior is not None:
        write_seeded_wall_candidates(
            experiment.workspace_root / "wall_candidates.json", _frozen_prior_walls(layout_prior["walls"])
        )
        config_extra["prior_layout_path"] = _config_path(Path(layout_prior["prior_layout_path"]))
        config_extra["prior_scene_id"] = layout_prior["scene_id"]
    _write_tools_config(experiment, extra=config_extra)
    state = _default_run_state()
    if layout_prior is not None:
        state["phase"] = "extend"
        if os.environ.get("LAYOUT_GEOMETRY_FIRST_REFINE") == "1":
            state["geometry_first_refine"] = True
        if os.environ.get("LAYOUT_EVIDENCE_REFINE") == "1":
            state["evidence_refine"] = True
            if os.environ.get("LAYOUT_PHASE2_HEIGHT_REFINE") == "1":
                state["phase2_height_refine"] = True
        state["fix_prior_allow_reject"] = os.environ.get("LAYOUT_FIX_PRIOR_ALLOW_REJECT") == "1"
        state["prior_wall_ids"] = [str(wall.get("wall_id")) for wall in layout_prior["walls"] if wall.get("wall_id")]
        state["prior_high_confidence_lines"] = {
            wall_id: [list(segment[0]), list(segment[1])]
            for wall_id, segment in high_confidence_prior_lines(layout_prior).items()
        }
    _write_run_state(experiment.root, state)
    _bind_process_env(experiment)
    experiment.write_action(
        "claude_mcp_run_created",
        {
            "mesh_path": str(experiment.mesh_path),
            "provider": "claude_mcp",
            **(
                {
                    "prior_layout_path": layout_prior["prior_layout_path"],
                    "prior_scene_id": layout_prior["scene_id"],
                    "prior_wall_count": layout_prior["wall_count"],
                }
                if layout_prior is not None
                else {}
            ),
        },
    )
    payload: dict[str, Any] = {
        "run_id": experiment.timestamp,
        "run_root": str(experiment.root),
        "workspace_root": str(experiment.workspace_root),
        "artifacts_dir": str(experiment.artifacts_dir),
        "config_path": str(experiment.root / TOOLS_CONFIG_NAME),
        "mesh_path": str(experiment.mesh_path),
        "next_steps": [
            "Call inspect_mesh, then read_file(path='docs/overview.md').",
            "Inspect top-down/crop/candidate artifacts yourself.",
            "render_room_view returns independent_review; do not Read that PNG or spawn a reviewer.",
            "Finish with finish_layout.",
        ],
    }
    if layout_prior is not None:
        payload["prior_walls"] = _prior_table(layout_prior)
        payload["prior_wall_count"] = layout_prior["wall_count"]
        payload["next_steps"] = [
            "The layout prior is already in wall_candidates.json as accepted, frozen walls.",
            "Read the top-down render in `prior_topdown.artifacts`: the prior walls over the mesh.",
            "Call inspect_mesh, then read_file(path='docs/overview.md').",
            "Run find_axis_aligned_wall_candidates and find_potential_wall (known_walls = prior walls).",
            "Record, verify, and accept or reject only new walls.",
            "render_room_view returns independent_review; do not Read that PNG or spawn a reviewer.",
            "Finish with finish_layout.",
        ]
        payload["prior_topdown"] = await _render_prior_topdown(experiment)
    if state.get("geometry_first_refine"):
        payload["next_steps"] = [
            "Read prior_topdown and inspect_mesh. The prior records are frozen, not the room boundary.",
            "Place new walls from observed room geometry, even when they do not meet an erroneous prior.",
            "Save prior_conflict notes using record_wall_evidence; fix prior XY only in phase 2.",
            "A temporary prior/new-wall mismatch is allowed. Never add a connector merely to close it.",
        ]
    return payload


def _frozen_prior_walls(walls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prior walls enter the run accepted: phase ``extend`` does not verify them."""

    frozen = []
    for wall in walls:
        wall = dict(wall)
        wall["status"] = "accepted"
        wall["confidence_note"] = (
            "Layout prior wall, accepted and frozen during phase 1 (extend). Its endpoints can be "
            "corrected only in phase 2 (fix_prior). " + str(wall.get("confidence_note") or "")
        ).strip()
        frozen.append(wall)
    return frozen


def _layout_overlays(experiment: ExperimentRun, prior_ids: set[str]) -> list[dict[str, Any]]:
    """Accepted walls as overlays; prior walls are labelled `<id> prior`."""

    readiness = build_final_layout_from_wall_candidates(
        experiment.workspace_root / "wall_candidates.json", require_resolved=False
    )
    overlays = []
    for overlay in readiness.get("wall_overlays") or []:
        overlay = dict(overlay)
        wall_id = str(overlay.get("id") or "")
        overlay["label"] = f"{wall_id} prior" if wall_id in prior_ids else f"{wall_id} new"
        overlays.append(overlay)
    return overlays


async def _render_prior_topdown(experiment: ExperimentRun) -> dict[str, Any]:
    """The run's first render: the seeded prior over the mesh, so the agent starts from it."""

    state = _read_run_state(experiment.root)
    overlays = _layout_overlays(experiment, set(state.get("prior_wall_ids") or []))
    overlays = [_pick(o, ["id", "label", "left", "right", "z_min", "z_max"]) for o in overlays]
    try:
        result = await execute_agent_tool("render_topdown_view", {"grid": True, "wall_overlays": overlays})
    except Exception as exc:  # noqa: BLE001 - the agent can still render it itself
        return {"error": f"initial top-down render failed: {exc}"}
    experiment.write_action("prior_topdown", {"artifacts": result.get("artifacts") or []})
    return {"artifacts": result.get("artifacts") or [], "wall_overlays": overlays}


async def resume_layout_run(run_root: str) -> dict[str, Any]:
    experiment = _load_experiment(Path(run_root).expanduser().resolve())
    _bind_process_env(experiment)
    state = _read_run_state(experiment.root)
    phase = state.get("phase") or ""
    experiment.write_action("claude_mcp_run_resumed", {"run_root": str(experiment.root), "phase": phase})
    payload = {
        "run_id": experiment.timestamp,
        "run_root": str(experiment.root),
        "workspace_root": str(experiment.workspace_root),
        "artifacts_dir": str(experiment.artifacts_dir),
        "config_path": str(experiment.root / TOOLS_CONFIG_NAME),
        "mesh_path": str(experiment.mesh_path),
        "phase": phase,
        "wall_candidates": _wall_candidates_snapshot(experiment),
    }
    if phase == "fix_prior":
        prior_ids = sorted(state.get("prior_wall_ids") or [], key=_wall_id_order)
        payload.pop("wall_candidates", None)
        payload["prior_wall_ids"] = prior_ids
        payload["walls"] = _wall_table(experiment, state, accepted_only=True)
        if state.get("geometry_first_refine"):
            payload["prior_conflicts"] = state.get("prior_conflicts", {})
            payload["geometry_policy"] = geometry_policy.PHASE2_GUIDANCE
        payload["layout_topdown"] = await _render_layout_topdown(experiment, set(prior_ids))
        if state.get("evidence_refine") and state.get("phase2_height_refine"):
            # Reuse already paid phase-1 mesh statistics; no extra tool or model call.
            state.pop("phase2_height_reference", None)
            try:
                trajectory = json.loads((experiment.root / "trajectory.json").read_text())
            except (OSError, ValueError):
                trajectory = {}
            _write_run_state(experiment.root, state)
            for action in reversed(trajectory.get("actions", [])):
                if action.get("tool_name") == "inspect_mesh":
                    reference = (action.get("result") or {}).get("height_estimate")
                    if isinstance(reference, dict):
                        state["phase2_height_reference"] = reference
                        _write_run_state(experiment.root, state)
                        payload["height_reference"] = reference
                        break
            payload["height_refine_enabled"] = True

    return payload


def _wall_id_order(wall_id: str) -> tuple[int, str]:
    match = re.search(r"(\d+)$", wall_id)
    return (int(match.group(1)) if match else 1 << 30, wall_id)


async def _render_layout_topdown(experiment: ExperimentRun, prior_ids: set[str]) -> dict[str, Any]:
    """Phase 2 opening render: every accepted wall, prior and new, over the mesh."""

    overlays = [_pick(o, ["id", "label", "left", "right", "z_min", "z_max"]) for o in _layout_overlays(experiment, prior_ids)]
    try:
        result = await execute_agent_tool("render_topdown_view", {"grid": True, "wall_overlays": overlays})
    except Exception as exc:  # noqa: BLE001
        return {"error": f"layout top-down render failed: {exc}"}
    experiment.write_action("fix_prior_topdown", {"artifacts": result.get("artifacts") or []})
    return {"artifacts": result.get("artifacts") or [], "wall_overlays": overlays}


async def execute_layout_tool(tool_name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    args = dict(args or {})
    with _SESSION_LOCK:
        experiment = _require_experiment()
        state = _read_run_state(experiment.root)
        refused = _phase_refusal(state, tool_name, args)
        if refused is not None:
            experiment.write_action(
                "phase_tool_refused",
                {"phase": state.get("phase"), "tool_name": tool_name, "wall_id": args.get("wall_id")},
            )
            return _with_session_fields(experiment, state, {"error": refused})
        if tool_name == "render_region_topdown" and state.get("phase") == "fix_prior":
            state["fix_prior_region_renders"] = int(state.get("fix_prior_region_renders") or 0) + 1
        if tool_name == "render_room_view":
            if state["room_views_since_record"] >= MAX_RENDER_ROOM_VIEW_CALLS_PER_TURN:
                return _with_session_fields(
                    experiment,
                    state,
                    {
                        "error": (
                            f"Only {MAX_RENDER_ROOM_VIEW_CALLS_PER_TURN} render_room_view calls are "
                            "allowed before the next record_wall_evidence. Read the "
                            "independent_review verdicts you already have, record evidence, then "
                            "request more views."
                        )
                    },
                )
            state["room_views_since_record"] += 1
        if (tool_name == "record_wall_evidence" and state.get("geometry_first_refine")
                and state.get("phase") == "extend" and geometry_policy.is_conflict_note(args)):
            if str(args.get("wall_id")) not in set(state.get("prior_wall_ids",[])):
                return _with_session_fields(experiment,state,{"error":"prior_conflict may refer only to an original prior wall."})
            error = geometry_policy.validate_conflict(args, _wall_records(experiment))
            if error:
                return _with_session_fields(experiment,state,{"error":error})
            wid = str(args["wall_id"])
            state["tool_call_seq"] += 1
            entry = {"wall_id":wid,"turn":state["tool_call_seq"],"evidence_entries":geometry_policy.conflict_entries(args)}
            state.setdefault("prior_conflicts",{})[wid] = entry
            (experiment.workspace_root / "prior_conflicts.json").write_text(json.dumps(state["prior_conflicts"],indent=2)+"\n")
            _write_run_state(experiment.root,state)
            experiment.write_action("prior_conflict_saved",entry)
            return _with_session_fields(experiment,state,{"result":{"status":"prior_conflict_saved","wall_id":wid,"prior_unchanged":True}})
        if tool_name == "record_wall_evidence":
            if state.get("geometry_first_refine"):
                correction_error = geometry_policy.correction_refusal(state,args,_wall_records(experiment))
                if correction_error:
                    return _with_session_fields(experiment,state,{"error":correction_error})
            evidence_error = evidence_policy.refusal(state, args, _wall_records(experiment)) if state.get("evidence_refine") else None
            if evidence_error:
                experiment.write_action("geometry_evidence_refused", {"wall_id": args.get("wall_id"), "reason": evidence_error})
                return _with_session_fields(experiment, state, {"error": evidence_error})
            blocked = _furniture_rejection_block(experiment, state, args)
            if blocked is not None:
                experiment.write_action("prior_wall_rejection_blocked", {"wall_id": args.get("wall_id")})
                return _with_session_fields(experiment, state, {"error": blocked})
        state["tool_call_seq"] += 1
        if tool_name == "record_wall_evidence":
            args["current_turn"] = state["tool_call_seq"]
            state["room_views_since_record"] = 0
            state["pending_room_views"] = []
        _write_run_state(experiment.root, state)
        tool_call_seq = state["tool_call_seq"]

    payload = await execute_agent_tool(tool_name, args)
    raw_result = payload.get("result") if isinstance(payload, dict) else None
    compact = _compact_result(
        tool_name, raw_result, include_height_fields=bool(state.get("phase2_height_refine")
                                                       and state.get("phase") == "fix_prior")
    ) if isinstance(raw_result, dict) else raw_result
    response: dict[str, Any]
    if isinstance(payload, dict) and "error" in payload and "result" not in payload:
        response = {"error": payload.get("error")}
    else:
        response = {
            "result": compact,
            "artifacts": payload.get("artifacts", []) if isinstance(payload, dict) else [],
        }

    with _SESSION_LOCK:
        experiment = _require_experiment()
        state = _read_run_state(experiment.root)
        if tool_name in CANDIDATE_CHECKPOINT_TOOLS and isinstance(raw_result, dict):
            _store_checkpoint_tool_result(experiment.root, tool_name, raw_result)
            seen = set(state.get("checkpoint_tools_seen") or [])
            seen.add(tool_name)
            state["checkpoint_tools_seen"] = sorted(seen)
        experiment.write_action(
            "tool_result",
            {
                "turn": tool_call_seq,
                "tool_name": tool_name,
                "args": args if tool_name != "record_wall_evidence" else {k: v for k, v in args.items() if k != "current_turn"},
                "result": compact if "error" not in response else response,
            },
        )
        if tool_name == "record_wall_evidence" and "error" not in response:
            if not state.get("geometry_first_refine"):
                _attach_prior_check(experiment, state, args, response)
            _attach_layout_audit(experiment, state, response)
        should_checkpoint = _checkpoint_ready(experiment, state)
        _write_run_state(experiment.root, state)

    if tool_name == "render_room_view" and "error" not in response:
        await _attach_room_view_review(experiment, response, payload, seq=tool_call_seq)

    notice = await _maybe_checkpoint_notice(experiment) if should_checkpoint else None
    with _SESSION_LOCK:
        experiment = _require_experiment()
        state = _read_run_state(experiment.root)
        if state.get("evidence_refine"):
            evidence_policy.observe(state, tool_name, args, response)
            _write_run_state(experiment.root, state)
        if notice is not None:
            response["harness_notice"] = notice
        return _with_session_fields(experiment, state, response)


def _phase_refusal(state: dict[str, Any], tool_name: str, args: dict[str, Any]) -> str | None:
    """Why this call is not allowed in the run's current phase, or None."""

    phase = state.get("phase") or ""
    prior_ids = set(state.get("prior_wall_ids") or [])
    wall_id = str(args.get("wall_id") or "")
    if phase == "extend":
        if tool_name == "record_wall_evidence" and wall_id in prior_ids:
            if state.get("geometry_first_refine") and geometry_policy.is_conflict_note(args):
                return None
            return (
                f"{wall_id} is a layout prior wall. Prior walls are accepted and frozen in this phase: "
                "do not verify, edit, or reject them, and do not add a new wall in place of one. If "
                "its endpoints look wrong, you will correct them in the final prior-fix step. Record "
                "evidence only for new walls, under new wall ids."
            )
        return None
    if phase in {"extend_done", "done"}:
        return f"This run's {'phase 1' if phase == 'extend_done' else 'layout'} is already finished; stop now."
    if phase != "fix_prior":
        return None
    if state.get("geometry_first_refine"):
        if tool_name not in FIX_PRIOR_TOOLS | geometry_policy.EXTRA_PHASE2_TOOLS:
            return "Geometry-first phase 2 is a short prior correction pass; no scene re-search or room-review loop."
        if tool_name == "record_wall_evidence":
            if wall_id not in prior_ids or args.get("status") != "accepted":
                return "Geometry-first phase 2 may correct accepted prior walls only; verified added walls are fixed."
            if geometry_policy.is_conflict_note(args):
                return "Resolve prior conflicts with an XY correction or leave the wall unchanged; notes are created in phase 1."
        if tool_name == "render_region_topdown" and int(state.get("fix_prior_region_renders") or 0) >= FIX_PRIOR_MAX_REGION_RENDERS:
            return "Crop budget exhausted; resolve from existing observations or keep uncertain prior geometry."
        return None
    if state.get("evidence_refine"):
        if tool_name not in FIX_PRIOR_TOOLS | evidence_policy.EXTRA_PHASE2_TOOLS:
            return f"{tool_name} is not available in evidence-refine phase 2. Use topdown/crops, room views, support probes and record_wall_evidence."
        if tool_name == "render_region_topdown" and int(state.get("fix_prior_region_renders") or 0) >= evidence_policy.MAX_REGION_RENDERS:
            return "Evidence-refine phase 2 allows at most 8 region crops; keep uncertain geometry unchanged."
        if tool_name == "record_wall_evidence" and args.get("status") not in {"accepted", "rejected", "candidate", "need_check"}:
            return "Use accepted/rejected, or candidate/need_check for new walls only."
        return None
    if tool_name not in FIX_PRIOR_TOOLS:
        return (
            f"{tool_name} is not available in the prior-fix step. Use render_topdown_view, at most "
            f"{FIX_PRIOR_MAX_REGION_RENDERS} render_region_topdown calls, record_wall_evidence on "
            "prior walls, and finish_layout."
        )
    if tool_name == "render_region_topdown" and int(state.get("fix_prior_region_renders") or 0) >= FIX_PRIOR_MAX_REGION_RENDERS:
        return (
            f"The prior-fix step allows at most {FIX_PRIOR_MAX_REGION_RENDERS} render_region_topdown calls "
            "and they are used up. Decide from the top-down renders you have."
        )
    if tool_name == "record_wall_evidence":
        if wall_id not in prior_ids:
            return (
                f"{wall_id} is not a layout prior wall. In the prior-fix step only prior walls "
                f"({', '.join(sorted(prior_ids, key=_wall_id_order))}) may change; new walls are final."
            )
        allowed = {"accepted", "rejected"} if state.get("fix_prior_allow_reject") else {"accepted"}
        if args.get("status") not in allowed:
            if "rejected" in allowed:
                return (
                    "In the prior-fix step a prior wall is either 'accepted' with corrected "
                    "best_estimate endpoints or 'rejected' when no room boundary runs along it. "
                    "It cannot be reopened as candidate or need_check."
                )
            return (
                "In the prior-fix step a prior wall stays accepted: record it with status 'accepted' "
                "and corrected best_estimate endpoints. It cannot be rejected or reopened."
            )
    return None


def _restore_raw_wall_candidates(candidates_path: Path) -> None:
    """Put the untouched agent output back if the post-processed layout fails to build."""
    backup = candidates_path.with_name(RAW_BACKUP_NAME)
    if backup.is_file():
        shutil.copy2(backup, candidates_path)


async def finish_layout() -> dict[str, Any]:
    with _SESSION_LOCK:
        experiment = _require_experiment()
        state = _read_run_state(experiment.root)
        phase = state.get("phase") or ""
        if phase in {"extend_done", "done"}:
            return _with_session_fields(experiment, state, {"error": _phase_refusal(state, "finish_layout", {})})
    candidates_path = experiment.workspace_root / "wall_candidates.json"
    readiness = build_final_layout_from_wall_candidates(candidates_path)
    if readiness.get("status") != "success":
        payload = {
            "error": "Finish is blocked because wall_candidates.json is not ready for final layout export.",
            "readiness": readiness,
            "next_step": (
                "Every wall hypothesis must be accepted or rejected, and accepted walls must have "
                "valid best_estimate geometry. Use record_wall_evidence, then call finish_layout again."
            ),
        }
        with _SESSION_LOCK:
            experiment = _require_experiment()
            experiment.write_action("final_layout_readiness_blocked_finish", payload)
            state = _read_run_state(experiment.root)
            return _with_session_fields(experiment, state, payload)

    with _SESSION_LOCK:
        experiment = _require_experiment()
        state = _read_run_state(experiment.root)
        challenge = _layout_audit_finish_payload(experiment, state)
        if challenge is not None:
            _write_run_state(experiment.root, state)
            return _with_session_fields(experiment, state, challenge)

    # final algorithmic pass: straighten near-axis walls, close corner gaps
    if state.get("evidence_refine") or state.get("geometry_first_refine"):
        # Evidence was checked on these exact coordinates; do not silently weld away a notch.
        postprocess_report = {"status": "skipped", "changed": False,
                              "reason": ("geometry-first preserves observed geometry and deferred prior conflicts; input prior was prepared separately"
                                         if state.get("geometry_first_refine") else
                                         "evidence-refine preserves verified geometry; input prior was prepared separately")}
    else:
        postprocess_report = apply_layout_postprocess(
            experiment.workspace_root, experiment.artifacts_dir
        )
    if postprocess_report.get("changed"):
        rebuilt = build_final_layout_from_wall_candidates(candidates_path)
        if rebuilt.get("status") == "success":
            readiness = rebuilt
        else:   # keep the pre-postprocess layout rather than failing the finish
            postprocess_report = {
                **postprocess_report,
                "status": "reverted",
                "reason": rebuilt.get("error"),
            }
            _restore_raw_wall_candidates(candidates_path)
    with _SESSION_LOCK:
        experiment = _require_experiment()
        experiment.write_action("layout_postprocess", postprocess_report)

    walls_path = experiment.artifacts_dir / "final_walls.json"
    walls_payload = {
        "layout_name": readiness.get("layout_name"),
        "wall_count": readiness.get("wall_count"),
        "walls": readiness.get("wall_overlays", []),
        "postprocess": postprocess_report,
    }
    walls_path.write_text(json.dumps(walls_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    topdown = await execute_agent_tool(
        "render_topdown_view",
        {"grid": True, "wall_overlays": readiness.get("wall_overlays") or []},
    )
    artifacts = [str(walls_path)]
    artifacts.extend(topdown.get("artifacts") or [])
    result = {
        "status": "success" if "error" not in topdown else "partial",
        "walls_json": {"status": "success", "path": str(walls_path)},
        "postprocess": postprocess_report,
        "topdown": topdown.get("result") if "error" not in topdown else {"error": topdown.get("error")},
        "artifacts": artifacts,
        "readiness": readiness,
    }
    with _SESSION_LOCK:
        experiment = _require_experiment()
        experiment.add_artifact(kind="final_walls", path=walls_path)
        state = _read_run_state(experiment.root)
        if phase == "extend":
            # the layout before the prior fix, so both can be scored
            shutil.copy2(candidates_path, experiment.workspace_root / PHASE1_CANDIDATES_NAME)
            shutil.copy2(walls_path, experiment.artifacts_dir / PHASE1_WALLS_NAME)
            state["phase"] = "extend_done"
            result["next_step"] = (
                "Phase 1 is finished. Stop now and do not call any more tools: the prior-fix step "
                "runs as a separate session."
            )
        elif phase == "fix_prior":
            state["phase"] = "done"
        _write_run_state(experiment.root, state)
        experiment.write_action("run_finished", {"reason": "finish_layout", "phase": phase, "artifacts": artifacts})
        return _with_session_fields(experiment, state, result)


def _mcp_tool_names() -> list[str]:
    return [
        "create_layout_run",
        "resume_layout_run",
        "inspect_mesh",
        "render_topdown_view",
        "render_region_topdown",
        "render_room_view",
        "find_axis_aligned_wall_candidates",
        "score_wall_support",
        "find_potential_wall",
        "record_wall_evidence",
        "read_file",
        "finish_layout",
    ]


def _default_run_state() -> dict[str, Any]:
    return {
        "tool_call_seq": 0,
        "checkpoint_tools_seen": [],
        "checkpoint_completed": False,
        "room_views_since_record": 0,
        "pending_room_views": [],
        "layout_audit_enabled": False,
        "prior_wall_ids": [],
        "decisive_review_wall_ids": [],
        "prior_high_confidence_lines": {},
        "prior_edit_warned": [],
        "last_layout_audit": "",
        "layout_audit_finish_challenged": False,
        # "" (no prior) | extend | extend_done | fix_prior | done
        "phase": "",
        "fix_prior_region_renders": 0,
        # set from LAYOUT_FIX_PRIOR_ALLOW_REJECT when the run is created
        "fix_prior_allow_reject": False,
    }


def _response_body(response: dict[str, Any]) -> dict[str, Any]:
    body = response.get("result")
    return body if isinstance(body, dict) else response


def _layout_audit_message(experiment: ExperimentRun, state: dict[str, Any]) -> str:
    if state.get("geometry_first_refine") or not state.get("layout_audit_enabled"):
        return ""
    return audit_wall_candidates(
        experiment.workspace_root / "wall_candidates.json",
        experiment.mesh_path,
    )


def _attach_layout_audit(
    experiment: ExperimentRun,
    state: dict[str, Any],
    response: dict[str, Any],
) -> None:
    message = _layout_audit_message(experiment, state)
    # Repeating an unchanged verdict every turn would bury it; report each new one once.
    if message == state.get("last_layout_audit", ""):
        return
    state["last_layout_audit"] = message
    if not message:
        return
    _response_body(response)["layout_audit"] = message
    experiment.write_action(
        "layout_audit",
        {"turn": state.get("tool_call_seq", 0), "message": message},
    )


def _layout_audit_finish_payload(
    experiment: ExperimentRun,
    state: dict[str, Any],
) -> dict[str, Any] | None:
    """Raise a whole-layout regression once, right before the agent locks the answer in."""

    if state.get("layout_audit_finish_challenged"):
        return None
    message = _layout_audit_message(experiment, state)
    if not message:
        return None
    state["layout_audit_finish_challenged"] = True
    payload = {
        "error": "Finish is blocked once so you can answer a whole-layout check.",
        "layout_audit": message,
        "next_step": finish_challenge_text(message),
    }
    experiment.write_action("layout_audit_finish_challenge", payload)
    return payload


def _attach_prior_check(
    experiment: ExperimentRun,
    state: dict[str, Any],
    args: dict[str, Any],
    response: dict[str, Any],
) -> None:
    wall_id = str(args.get("wall_id") or "")
    lines = state.get("prior_high_confidence_lines") or {}
    warned = set(state.get("prior_edit_warned") or [])
    # One warning per wall, on the turn the conflict first appears; repeating it every time the
    # agent re-records the same wall only burns context and gets tuned out.
    if wall_id in warned or wall_id not in lines:
        return
    stored = lines[wall_id]
    check = prior_edit_check(args, ([float(stored[0][0]), float(stored[0][1])], [float(stored[1][0]), float(stored[1][1])]))
    if check is None:
        return
    warned.add(wall_id)
    state["prior_edit_warned"] = sorted(warned)
    _response_body(response)["prior_check"] = check["text"]
    experiment.write_action(
        "high_confidence_prior_edit",
        {
            "turn": state.get("tool_call_seq", 0),
            "wall_id": wall_id,
            "status": check["status"],
            "moved_m": check["moved_m"],
        },
    )


FURNITURE_REASON = re.compile(
    r"furniture|cabinet|bookshelf|shelf|shelving|wardrobe|closet|\bbed\b|bunk|headboard|desk|"
    r"couch|sofa|dresser|counter|appliance|fridge|refrigerator|curtain",
    re.IGNORECASE,
)
# Two segments this close in heading and offset are one wall drawn twice, not two boundaries.
DUPLICATE_ANGLE_TOL_DEG = 12.0
DUPLICATE_OFFSET_TOL_M = 0.25


def _rejection_reason_text(args: dict[str, Any]) -> str:
    parts = [str(args.get("confidence_note") or "")]
    for key in ("evidence", "evidence_entries"):
        if args.get(key) is not None:
            parts.append(json.dumps(args[key], ensure_ascii=False))
    return " ".join(parts)


def _is_collinear_duplicate(segment: Any, others: list[Any]) -> bool:
    """True when the segment lies on the line of a wall the agent keeps, so dropping it is a merge."""

    (ax, ay), (bx, by) = segment
    heading = math.degrees(math.atan2(by - ay, bx - ax)) % 180.0
    for (cx, cy), (dx, dy) in others:
        other = math.degrees(math.atan2(dy - cy, dx - cx)) % 180.0
        gap = abs(heading - other)
        if min(gap, 180.0 - gap) > DUPLICATE_ANGLE_TOL_DEG:
            continue
        length = math.dist((cx, cy), (dx, dy))
        if length < 1e-6:
            continue
        nx, ny = -(dy - cy) / length, (dx - cx) / length
        offsets = (abs(nx * (ax - cx) + ny * (ay - cy)), abs(nx * (bx - cx) + ny * (by - cy)))
        if max(offsets) <= DUPLICATE_OFFSET_TOL_M:
            return True
    return False


def _furniture_rejection_block(experiment: ExperimentRun, state: dict[str, Any], args: dict[str, Any]) -> str | None:
    """Refuse to delete a prior wall merely because furniture stands against it.

    Across the refine batches four of five such rejections removed a wall the prior had placed
    within 0.15 m of ground truth, and no room view ever ruled out a boundary there. Rejections
    that merge a duplicate collinear segment stay allowed, because those are usually right.
    """

    if not state.get("layout_audit_enabled") or args.get("status") != "rejected":
        return None
    wall_id = str(args.get("wall_id") or "")
    if wall_id not in set(state.get("prior_wall_ids") or []):
        return None
    if wall_id in set(state.get("decisive_review_wall_ids") or []):
        return None
    if not FURNITURE_REASON.search(_rejection_reason_text(args)):
        return None

    candidates_path = experiment.workspace_root / "wall_candidates.json"
    kept = [wall["segment"] for wall in layout_walls_from_candidates(candidates_path) if wall["wall_id"] != wall_id]
    segment = best_estimate_segment(args.get("best_estimate"))
    if segment is None:
        segment = next(
            (w["segment"] for w in layout_walls_from_candidates(candidates_path) if w["wall_id"] == wall_id),
            None,
        )
    if segment is not None and _is_collinear_duplicate(segment, kept):
        return None

    return (
        f"Rejection of {wall_id} not recorded. The prior asserts a boundary here and no room-view "
        "review has ruled one out, so furniture standing against the surface is not enough to "
        "delete it: built-in units and beds are usually pushed against real walls. Either obtain a "
        "review that reports can_rule_out_perimeter_wall: true for this wall, or keep it."
    )


def _reviewer_binary() -> str:
    """The `claude` executable used for reviews, so they bill to the same subscription."""

    global _REVIEWER_BIN
    with _REVIEWER_LOCK:
        if _REVIEWER_BIN is None:
            try:
                _REVIEWER_BIN = resolve_claude_bin()
            except ClaudeBinaryError as exc:
                raise RuntimeError(str(exc)) from exc
    return _REVIEWER_BIN


async def _run_reviewer_cli(prompt: str, image_dirs: list[str]) -> dict[str, Any]:
    """One headless `claude` session with only the reviewer prompt and read access to the renders.

    Returns the CLI result payload, so the caller keeps the reviewer token usage next to the verdict.
    """

    argv = [
        _reviewer_binary(),
        "-p",
        prompt,
        "--system-prompt",
        ROOM_VIEW_REVIEWER_SYSTEM_PROMPT,
        "--model",
        os.environ.get("LAYOUT_REVIEWER_MODEL") or REVIEWER_MODEL,
        "--permission-mode",
        "auto",
        "--allowedTools",
        "Read",
        "--disallowedTools",
        "Bash,Edit,Write,Task,WebFetch,WebSearch",
        # A reviewer that could reach the layout MCP server would see run state it must not use.
        "--strict-mcp-config",
        "--output-format",
        "json",
    ]
    for directory in image_dirs:
        argv += ["--add-dir", directory]

    process = await asyncio.create_subprocess_exec(
        *argv,
        cwd=str(REPO_ROOT),
        env=claude_env(),
        # Without a closed stdin the CLI stalls for seconds waiting for piped input that never comes.
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=REVIEWER_TIMEOUT_SEC)
    except TimeoutError:
        process.kill()
        await process.wait()
        raise RuntimeError(f"reviewer timed out after {REVIEWER_TIMEOUT_SEC:.0f}s") from None
    # The CLI reports API failures as JSON on stdout and still exits non-zero, so read stdout first.
    try:
        payload = json.loads((stdout or b"").decode("utf-8", "replace"))
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict) and payload.get("is_error"):
        raise RuntimeError(f"reviewer failed: {str(payload.get('result'))[:400]}")
    if process.returncode != 0 or payload is None:
        detail = (stderr or b"").decode("utf-8", "replace").strip()[-400:]
        raise RuntimeError(f"reviewer exited with {process.returncode}: {detail}")
    return payload


def _reviewer_usage(payload: dict[str, Any]) -> dict[str, Any]:
    """The reviewer's own token spend, so a run can be costed without reading CLI transcripts."""

    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    return {
        "session_id": payload.get("session_id"),
        "model": payload.get("model") or os.environ.get("LAYOUT_REVIEWER_MODEL") or REVIEWER_MODEL,
        "num_turns": payload.get("num_turns"),
        "total_cost_usd": payload.get("total_cost_usd"),
        "usage": {
            key: usage.get(key)
            for key in (
                "input_tokens",
                "output_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
            )
            if isinstance(usage.get(key), int)
        },
    }


def _reviewer_prompt(batch: list[dict[str, Any]]) -> str:
    """Ask for the same batch verdict OpenRouter asks for, with the images named as files."""

    lines = [
        "Read each room-view image listed below with the Read tool, then review them independently.",
        "Do not assume any prior wall status or confidence.",
        "Return strict JSON only, with one entry in `reviews` per render id.",
        "",
    ]
    for view in batch:
        lines.append(f"Render id: {view['item'].get('render_id')}")
        lines.append(f"Image: {view['image_path']}")
        lines.append(f"Metadata:\n{json.dumps(view['item'], ensure_ascii=False)}")
        lines.append("")
    return "\n".join(lines)


def _room_view_image(payload: dict[str, Any] | None) -> str | None:
    artifacts = payload.get("artifacts") if isinstance(payload, dict) else None
    if not isinstance(artifacts, list):
        return None
    for artifact in artifacts:
        if isinstance(artifact, str) and artifact.lower().endswith((".png", ".jpg", ".jpeg")):
            return artifact
    return None


def _remember_room_view(experiment: ExperimentRun, entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Room views taken since the last record_wall_evidence, newest last.

    This window is the Claude Code equivalent of one OpenRouter turn, where the reviewer sees
    every room view of that turn at once and can read one camera against another.
    """

    with _SESSION_LOCK:
        state = _read_run_state(experiment.root)
        pending = [item for item in (state.get("pending_room_views") or []) if isinstance(item, dict)]
        pending.append(entry)
        pending = pending[-MAX_RENDER_ROOM_VIEW_CALLS_PER_TURN:]
        state["pending_room_views"] = pending
        _write_run_state(experiment.root, state)
    return pending


async def _attach_room_view_review(
    experiment: ExperimentRun,
    response: dict[str, Any],
    payload: dict[str, Any] | None,
    *,
    seq: int,
) -> None:
    """Review the room view here instead of letting the agent review its own render.

    The agent still chooses the camera and the question, but the verdict comes from a fixed
    reviewer prompt and lands in the run record, so it can be audited afterwards.
    """

    body = _response_body(response)
    image_path = _room_view_image(payload)
    render_id = f"room_view_{seq:03d}"
    if image_path is None:
        body["independent_review"] = _compact_room_view_review(_unavailable_room_view_review(render_id))
        return

    batch = _remember_room_view(
        experiment,
        {
            "image_path": image_path,
            "item": {
                "render_id": render_id,
                "question": body.get("question"),
                "room_view": body.get("room_view"),
                "wall_overlays": body.get("wall_overlays"),
            },
        },
    )
    items = [view["item"] for view in batch]
    experiment.write_action("room_view_review_request", {"turn": seq, "items": items})
    image_dirs = sorted({str(Path(view["image_path"]).parent) for view in batch})
    reviewer_usage: dict[str, Any] | None = None
    try:
        completion = await _run_reviewer_cli(_reviewer_prompt(batch), image_dirs)
        reviewer_usage = _reviewer_usage(completion)
        review_payload = _parse_reviewer_json(str(completion.get("result") or ""))
    except Exception as exc:  # noqa: BLE001 - a reviewer outage must not abort the run
        review_payload = {"reviews": [], "error": str(exc)}
    experiment.write_action(
        "room_view_review_response",
        {"turn": seq, "review": review_payload, "reviewer_usage": reviewer_usage},
    )

    reviews = review_payload.get("reviews") if isinstance(review_payload, dict) else []
    reviews = [item for item in reviews if isinstance(item, dict)] if isinstance(reviews, list) else []
    # Earlier renders were answered in earlier tool results; this call reports on the newest one.
    review = next((item for item in reviews if item.get("render_id") == render_id), None)
    if review is None and len(reviews) == len(batch):
        review = reviews[-1]
    if review is None:
        review = _unavailable_room_view_review(render_id)
    review = dict(review)
    review["render_id"] = render_id
    if review.get("can_rule_out_perimeter_wall") is True:
        _remember_decisive_review(experiment, body.get("wall_overlays"))
    body["independent_review"] = _compact_room_view_review(review)


def _remember_decisive_review(experiment: ExperimentRun, overlays: Any) -> None:
    """Record which walls a review could rule out, so their rejection stops being blocked."""

    ids = [str(o.get("id")) for o in overlays or [] if isinstance(o, dict) and o.get("id")]
    if not ids:
        return
    with _SESSION_LOCK:
        state = _read_run_state(experiment.root)
        state["decisive_review_wall_ids"] = sorted(set(state.get("decisive_review_wall_ids") or []) | set(ids))
        _write_run_state(experiment.root, state)


def _compact_result(tool_name: str, result: dict[str, Any], *, include_height_fields: bool = False) -> dict[str, Any]:
    if tool_name == "render_room_view":
        room_view = result.get("room_view") if isinstance(result.get("room_view"), dict) else {}
        return {
            "question": room_view.get("question"),
            "room_view": _pick(
                room_view,
                ["position_xy", "heading_degrees", "look_at_xy", "camera_height", "pitch_degrees", "fov_degrees"],
            ),
            "minimap": _summarize_minimap(result.get("minimap")),
            "wall_overlays": _summarize_wall_overlays(result.get("wall_overlays")),
            "next_step": ROOM_VIEW_NEXT_STEP,
        }
    compact = _agent_relevant_tool_result(result, tool_name=tool_name)
    if tool_name == "score_wall_support" and include_height_fields:
        compact.update(_pick(result, ["z_range", "supported_segments", "total_segments"]))
    return compact


def _recording_nudge(experiment: ExperimentRun, state: dict[str, Any]) -> str:
    wall_memory = _read_wall_memory(experiment.workspace_root / "wall_candidates.json")
    wall_count = len(_wall_memory_overlays(wall_memory))
    nudge = (
        "Almost every turn must include record_wall_evidence for new or updated walls. "
        "Do not wait until a wall is ready to accept. Write candidate/need_check as soon as "
        "this turn gave approximate endpoints, including local protrusions, stubs, and jogs."
    )
    if wall_count == 0:
        nudge += (
            " wall_candidates.json currently has no walls. Record the walls you already see "
            "from top-down, crop, axis, potential-wall, or room-view evidence in this turn."
        )
    elif not state.get("checkpoint_completed"):
        nudge += " Keep writing visible walls so the topology checkpoint can compare against them."
    return nudge


def _wall_candidates_snapshot(experiment: ExperimentRun) -> str:
    return _read_if_exists(experiment.workspace_root / "wall_candidates.json")


def _wall_records(experiment: ExperimentRun) -> list[dict[str, Any]]:
    payload = _read_wall_memory(experiment.workspace_root / "wall_candidates.json")
    walls = payload.get("walls") if isinstance(payload, dict) else None
    return [wall for wall in walls if isinstance(wall, dict)] if isinstance(walls, list) else []


def _endpoints(best_estimate: Any) -> tuple[list[float], list[float]] | None:
    if not isinstance(best_estimate, dict):
        return None
    pair = best_estimate.get("endpoints")
    if not (isinstance(pair, list) and len(pair) == 2):
        left, right = best_estimate.get("left"), best_estimate.get("right")
        pair = [left, right] if isinstance(left, list) and isinstance(right, list) else None
    if pair is None:
        return None
    try:
        return ([round(float(pair[0][0]), 3), round(float(pair[0][1]), 3)],
                [round(float(pair[1][0]), 3), round(float(pair[1][1]), 3)])
    except (TypeError, ValueError, IndexError):
        return None


def _wall_row(wall: dict[str, Any], *, prior: bool, confidence_level: str | None = None) -> dict[str, Any]:
    """One compact line for a wall: what the agent needs to reason about it, nothing else."""

    row: dict[str, Any] = {"wall_id": wall.get("wall_id"), "status": wall.get("status")}
    endpoints = _endpoints(wall.get("best_estimate"))
    if endpoints is not None:
        row["left"], row["right"] = endpoints
        row["length"] = round(math.dist(endpoints[0], endpoints[1]), 2)
    best_estimate = wall.get("best_estimate") or {}
    for key in ("z_min", "z_max"):
        if isinstance(best_estimate.get(key), (int, float)):
            row[key] = round(float(best_estimate[key]), 2)
    row["source"] = "layout_prior" if prior else "found by you"
    if confidence_level:
        row["prior_confidence"] = confidence_level
    return row


def _wall_table(experiment: ExperimentRun, state: dict[str, Any], *, accepted_only: bool = False) -> list[dict[str, Any]]:
    prior_ids = set(state.get("prior_wall_ids") or [])
    rows = []
    for wall in _wall_records(experiment):
        if accepted_only and wall.get("status") != "accepted":
            continue
        rows.append(_wall_row(wall, prior=str(wall.get("wall_id")) in prior_ids))
    return rows


def _new_wall_records(experiment: ExperimentRun, state: dict[str, Any]) -> list[dict[str, Any]]:
    """The agent's own walls, in full. Prior walls are frozen in this phase and are not repeated."""

    prior_ids = set(state.get("prior_wall_ids") or [])
    return [wall for wall in _wall_records(experiment) if str(wall.get("wall_id")) not in prior_ids]


def _prior_table(layout_prior: dict[str, Any]) -> list[dict[str, Any]]:
    levels = layout_prior.get("confidence_levels") or {}
    return [
        _wall_row(wall, prior=True, confidence_level=levels.get(str(wall.get("wall_id"))))
        for wall in layout_prior.get("walls") or []
    ]


def _with_session_fields(
    experiment: ExperimentRun,
    state: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Attach the run's working memory to a tool result, in the shape this phase needs.

    The whole ``wall_candidates.json`` used to ride on every tool result. In a refine run it is
    mostly the prior, which does not change, so it was the largest single item in the context.
    """

    merged = dict(payload)
    merged["run_root"] = str(experiment.root)
    merged["tool_call_seq"] = state.get("tool_call_seq", 0)
    phase = state.get("phase") or ""
    if phase == "extend":
        new_walls = _new_wall_records(experiment, state)
        merged["new_walls"] = new_walls
        merged["new_walls_note"] = (
            "Your own walls only. The prior walls are frozen and were listed once by "
            "create_layout_run; read_file('wall_candidates.json') has the whole file."
        )
        if any(wall.get("status") in {"candidate", "need_check"} for wall in new_walls):
            merged["recording_nudge"] = _recording_nudge(experiment, state)
    elif phase == "fix_prior":
        merged["walls"] = _wall_table(experiment, state, accepted_only=True)
        merged["walls_note"] = (
            "One line per accepted wall, with its current endpoints. "
            "read_file('wall_candidates.json') has the whole file."
        )
    else:
        merged["recording_nudge"] = _recording_nudge(experiment, state)
        merged["wall_candidates"] = _wall_candidates_snapshot(experiment)
    if state.get("geometry_first_refine"):
        merged.pop("recording_nudge",None)
        merged["geometry_first_note"] = (geometry_policy.PHASE1_GUIDANCE if phase == "extend"
                                         else geometry_policy.PHASE2_GUIDANCE)
        if isinstance(merged.get("result"),dict) and "next_step" in merged["result"]:
            merged["result"] = dict(merged["result"],next_step=merged["geometry_first_note"])
    return merged


def _checkpoint_ready(experiment: ExperimentRun, state: dict[str, Any]) -> bool:
    if state.get("geometry_first_refine"):
        return False
    if state.get("checkpoint_completed"):
        return False
    seen = set(state.get("checkpoint_tools_seen") or [])
    if not CANDIDATE_CHECKPOINT_TOOLS.issubset(seen):
        return False
    return _wall_memory_has_geometry(_read_wall_memory(experiment.workspace_root / "wall_candidates.json"))


async def _maybe_checkpoint_notice(experiment: ExperimentRun) -> dict[str, Any] | None:
    with _SESSION_LOCK:
        state = _read_run_state(experiment.root)
        if not _checkpoint_ready(experiment, state):
            return None
        state["checkpoint_completed"] = True
        _write_run_state(experiment.root, state)
        tool_call_seq = state["tool_call_seq"]

    wall_memory = _read_wall_memory(experiment.workspace_root / "wall_candidates.json")

    from tools.candidate_aggregation import (
        build_topology_candidate_digest,
        overlays_for_candidate_digest,
        proposal_is_already_found,
    )

    stored = _read_checkpoint_tool_results(experiment.root)
    digest = build_topology_candidate_digest(
        mesh_path=experiment.mesh_path,
        axis_result=stored.get("find_axis_aligned_wall_candidates") or {},
        potential_result=stored.get("find_potential_wall") or {},
        object_bbox_result=stored.get("check_object_bboxes") or {},
        segmentation_result={},
        wall_memory=wall_memory,
        predictions_path=experiment.predictions_path,
        max_proposals=2,
    )
    proposals = digest.get("proposals") if isinstance(digest.get("proposals"), list) else []
    proposals = [
        proposal
        for proposal in proposals
        if isinstance(proposal, dict) and not proposal_is_already_found(proposal, wall_memory)
    ]
    if not proposals:
        with _SESSION_LOCK:
            experiment = _require_experiment()
            experiment.write_action(
                "candidate_checkpoint_skipped",
                {"reason": "no strong unexplained topology proposal", "digest": digest},
            )
        return None

    questions_path = experiment.workspace_root / "topology_questions.json"
    questions_path.write_text(
        json.dumps(
            {
                "created_turn": tool_call_seq,
                "status": "needs_review",
                "proposals": proposals,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    overlays = overlays_for_candidate_digest(wall_memory, proposals)
    topdown = await execute_agent_tool("render_topdown_view", {"grid": True, "wall_overlays": overlays})
    text = _format_candidate_checkpoint_message(proposals, required_views=TOPOLOGY_REGION_REQUIRED_VIEWS)
    image_paths = topdown.get("artifacts") if isinstance(topdown, dict) else []
    with _SESSION_LOCK:
        experiment = _require_experiment()
        experiment.write_action(
            "candidate_topology_checkpoint",
            {"proposals": proposals, "topdown_artifacts": image_paths, "text": text},
        )
    return {
        "kind": "topology_checkpoint",
        "text": text,
        "artifacts": image_paths or [],
    }


def _require_experiment() -> ExperimentRun:
    config_path = os.environ.get("LAYOUT_AGENT_TOOLS_CONFIG")
    if not config_path:
        raise LayoutMcpError(
            "No active layout run. Call create_layout_run(mesh_path=...) or resume_layout_run(run_root=...) first."
        )
    return _load_experiment(Path(config_path).expanduser().resolve().parent)


def _load_experiment(run_root: Path) -> ExperimentRun:
    config_path = run_root / TOOLS_CONFIG_NAME
    if not run_root.is_dir() or not config_path.exists():
        raise LayoutMcpError(f"Not a layout run directory: {run_root}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise LayoutMcpError(f"Invalid tools_config.json in {run_root}")
    experiment = ExperimentRun(
        root=run_root,
        mesh_path=_resolve_existing_file(str(config.get("mesh_path") or DEFAULT_MESH_PATH), label="mesh_path"),
        predictions_path=_resolve_optional_path(config.get("predictions_path"), DEFAULT_PREDICTIONS_PATH),
        timestamp=run_root.name,
    )
    experiment.available_tools = _mcp_tool_names()
    trajectory = experiment.trajectory_path
    if trajectory.exists():
        try:
            payload = json.loads(trajectory.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = {}
        if isinstance(payload, dict) and isinstance(payload.get("actions"), list):
            experiment.actions = payload["actions"]
            experiment.artifacts = payload.get("artifacts") if isinstance(payload.get("artifacts"), list) else []
    return experiment


def _bind_process_env(experiment: ExperimentRun) -> None:
    os.environ["LAYOUT_AGENT_TOOLS_CONFIG"] = str(experiment.root / TOOLS_CONFIG_NAME)
    os.environ["LAYOUT_AGENT_WORKSPACE_ROOT"] = str(experiment.workspace_root)
    os.environ["LAYOUT_AGENT_MESH_PATH"] = str(experiment.mesh_path)
    os.environ["LAYOUT_AGENT_ARTIFACTS_DIR"] = str(experiment.artifacts_dir)
    os.environ["LAYOUT_AGENT_PREDICTIONS_PATH"] = str(experiment.predictions_path)


def _write_tools_config(experiment: ExperimentRun, extra: dict[str, Any] | None = None) -> None:
    config = {
        "mesh_path": _config_path(experiment.mesh_path),
        "workspace_root": _config_path(experiment.workspace_root),
        "artifacts_dir": _config_path(experiment.artifacts_dir),
        "predictions_path": _config_path(experiment.predictions_path),
        "artifact_prefix": "tool",
        "provider": "claude_mcp",
    }
    if extra:
        config.update(extra)
    (experiment.root / TOOLS_CONFIG_NAME).write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _read_run_state(run_root: Path) -> dict[str, Any]:
    path = run_root / RUN_STATE_NAME
    if not path.exists():
        return _default_run_state()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return _default_run_state()
    state = _default_run_state()
    state.update(payload)
    return state


def _write_run_state(run_root: Path, state: dict[str, Any]) -> None:
    (run_root / RUN_STATE_NAME).write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _store_checkpoint_tool_result(run_root: Path, tool_name: str, result: dict[str, Any]) -> None:
    payload = _read_checkpoint_tool_results(run_root)
    payload[tool_name] = result
    (run_root / CHECKPOINT_RESULTS_NAME).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _read_checkpoint_tool_results(run_root: Path) -> dict[str, Any]:
    path = run_root / CHECKPOINT_RESULTS_NAME
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _resolve_existing_file(mesh_path: str, *, default: Path | None = None, label: str) -> Path:
    raw = mesh_path or (str(default) if default is not None else "")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    path = path.resolve()
    if not path.is_file():
        raise LayoutMcpError(f"{label} does not exist or is not a file: {path}")
    return path


def _resolve_optional_path(value: Any, default: Path) -> Path:
    if value is None or value == "":
        return Path(default).expanduser().resolve()
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def _config_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())
