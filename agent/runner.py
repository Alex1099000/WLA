from __future__ import annotations

import argparse
import asyncio
import base64
import copy
import json
import math
import mimetypes
import os
import random
import shutil
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from agent_tools import agent_visible_tool_schemas, filter_tool_schemas_by_name
from prompts.loader import DEFAULT_OPENROUTER_REFINE_PROMPT_NAME, load_system_prompt_text
from tools import ToolResult, build_tool_registry
from tools.layout_audit import audit_wall_candidates, finish_challenge_text
from tools.layout_prior import (
    LayoutPriorError,
    high_confidence_prior_lines,
    load_layout_prior,
    prior_confidence_listing,
    prior_edit_check,
    write_seeded_wall_candidates,
)
from tools.registry import ToolRegistry

DEFAULT_OPENROUTER_MODEL = "anthropic/claude-opus-5"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MAX_TURNS = 30
DEFAULT_OPENROUTER_SEED = 7
MAX_RENDER_ROOM_VIEW_CALLS_PER_TURN = 4
CANDIDATE_CHECKPOINT_MAX_TURN = 8
CANDIDATE_CHECKPOINT_TOOLS = {
    "render_topdown_view",
    "find_axis_aligned_wall_candidates",
    "find_potential_wall",
}
TOPOLOGY_REGION_REQUIRED_VIEWS = 2
# A topology proposal must not hold wall acceptance hostage for the rest of the run: after
# this many turns the block lifts on its own so the remaining budget goes to the layout.
TOPOLOGY_BLOCK_MAX_TURNS = 6
ROOM_VIEW_REVIEWER_SYSTEM_PROMPT = """You are an independent visual room-boundary reviewer.
You receive room-view renders from a 3D scan and questions about highlighted wall overlays.
You have no memory and must not infer from previous agent decisions.
Evaluate only the visible image evidence.
Room-view images do not contain a coordinate grid; do not invent exact endpoint coordinates.
If wall overlays are present, judge whether they align with the visible wall and explicitly analyze every visible endpoint. You may recommend concise approximate endpoint edits, such as shortening the right endpoint to the visible corner or extending it until it meets wall_4.
Candidate overlay lengths and endpoints are deliberately rough and may be substantially overextended. If only part of a candidate follows a visible boundary, recommend shortening it to that supported subsegment; do not reject the whole candidate merely because an approximate tail crosses open space, furniture, or another surface.
When several current/proposed overlays meet in one local region, review them as one topology question: identify which connections form the visible room boundary, whether the current or proposed path is better supported, and which existing walls would need shortening or extension. Do not independently accept each segment while ignoring their connections.
Be conservative: if the image is ambiguous, answer "unclear" and recommend another view.
When recommendation is needs_another_view, look at the top-down minimap inset (it has a coordinate grid and a camera cone) and propose the next camera pose in scene coordinates. Do not invent coordinates from the perspective view; read them from the minimap grid.
If the current render already answers the question clearly — the relevant wall or region is visible enough for accept_evidence or reject_evidence — do not suggest a camera move. Set camera_adjustment.needed to false and leave suggested_position_xy, suggested_look_at_xy, and suggested_reason null.
Do not classify a boundary as a low partition merely because the upper wall or ceiling is missing from the scan. Missing geometry is scan incompleteness, not evidence of absence.
For possible external room-perimeter boundaries, use "no" only when the visible image can rule out a perimeter wall, such as clear open space/no wall beyond the overlay or a distinct low partition with enough surrounding geometry to prove it is not the room boundary. If white holes, missing upper geometry, cut-off mesh, occlusion, severe clutter, or distortion prevent this, answer "unclear".

Return strict JSON only:
{
  "reviews": [
    {
      "render_id": "tool_call_id",
      "answer": "yes|no|unclear",
      "confidence": 0.0,
      "overlay_alignment": "aligned|misaligned|not_visible|unclear",
      "visible_surface_type": "structural_wall|partition|furniture|open_space|unknown",
      "visible_height": "full_height|partial_height|low_only|unknown",
      "scan_issue": "none|missing_top|missing_side|occluded|cut_off|distorted|too_close|too_far|bad_angle|other",
      "can_rule_out_perimeter_wall": false,
      "boundary_evidence": "short visual facts supporting structural-boundary interpretation",
      "clutter_evidence": "short visual facts supporting furniture/clutter/open-space interpretation",
      "visible_issue": "none|occluded|cut_off|too_close|too_far|bad_angle|other",
      "recommendation": "accept_evidence|reject_evidence|needs_another_view",
      "endpoints_need_change": true,
      "endpoint_change_summary": "overall concise answer saying whether endpoints should change and how; use null/unclear when not visible",
      "endpoints_analysis": [
        {
          "wall_id": "overlay wall id",
          "left_endpoint_visible": true,
          "right_endpoint_visible": false,
          "assessment": "aligned|left_too_long|left_too_short|right_too_long|right_too_short|both_need_change|unclear",
          "needs_change": false,
          "recommended_change": "concise visual recommendation without invented exact coordinates"
        }
      ],
      "topology_analysis": {
        "assessment": "supports_current_path|supports_proposed_path|both_possible|not_applicable|unclear",
        "connections": "which visible wall returns/endpoints connect in this region",
        "region_change_recommended": false,
        "recommended_change": "how the connected boundary path should change, or null"
      },
      "camera_adjustment": {
        "needed": false,
        "suggested_position_xy": [0.0, 0.0],
        "suggested_look_at_xy": [0.0, 0.0],
        "suggested_reason": "why this pose should answer the question, or null when not needed"
      },
      "notes": "one concise sentence with the most important observation or approximate overlay adjustment"
    }
  ]
}
"""
REPO_ROOT = Path(__file__).resolve().parent
RUNS_DIR = REPO_ROOT / "runs"
DEFAULT_MESH_PATH = REPO_ROOT / "test_aligned_scenes" / "scene0000_00_aligned.ply"
DEFAULT_PREDICTIONS_PATH = REPO_ROOT / "scene_predictions"
AGENT_DOC_FILES = {
    "overview.md",
    "probing_layout_tools.md",
    "scene_exploration_tools.md",
    "file_management_tools.md",
}
ANALYSIS_CONTEXT_INSTRUCTION = (
    "This is your execution history for the completed layout-agent run; use it to analyze errors, "
    "answer follow-up questions, and clarify decisions without calling tools."
)
DEFAULT_TASK_PROMPT = (
    "Infer the room wall layout for the provided scene. Explore the scan, maintain "
    "wall_candidates.json as the wall evidence memory, verify accepted walls with renders and diagnostic wall support, "
    "and finish with a concise summary of the walls and evidence."
)
DEFAULT_REFINE_TASK_PROMPT = (
    "Refine the approximate room wall layout for the provided scene. The layout prior is already "
    "in wall_candidates.json as need_check walls. Confirm, edit endpoints, add missed walls, or "
    "reject extras. Do not rebuild from scratch without evidence. Verify accepted walls with "
    "renders and diagnostic wall support, and finish with a concise summary of the walls and evidence."
)
ALL_AGENT_TOOL_NAMES = {
    "inspect_mesh",
    "render_topdown_view",
    "render_region_topdown",
    "render_room_view",
    "find_axis_aligned_wall_candidates",
    "find_diagonal_wall_candidates",
    "render_wall_density_map",
    "score_wall_support",
    "find_potential_wall",
    "record_wall_evidence",
    "validate",
    "read_file",
}
# Set this to a subset of ALL_AGENT_TOOL_NAMES to expose only those tools.
# Keep as None to expose every registered layout-agent tool except disabled ones.
# ENABLED_AGENT_TOOLS: set[str] | None = None
# DISABLED_AGENT_TOOLS: set[str] = set()
ENABLED_AGENT_TOOLS = None
DISABLED_AGENT_TOOLS = set(
    ["render_wall_density_map", "find_diagonal_wall_candidates", "validate"]
)


def openrouter_api_keys_from_env(env: dict[str, str] | None = None) -> list[str]:
    values = os.environ if env is None else env

    def split(raw: str | None) -> list[str]:
        if not raw:
            return []
        return [token.strip() for token in raw.replace("\n", ",").split(",") if token.strip()]

    keys: list[str] = []
    primary = values.get("OPENROUTER_API_KEY")
    if primary and primary.strip():
        keys.append(primary.strip())
    keys.extend(split(values.get("OPENROUTER_API_KEYS")))

    unique: list[str] = []
    seen: set[str] = set()
    for key in keys:
        if key in seen:
            continue
        unique.append(key)
        seen.add(key)
    return unique


def openrouter_api_key_from_env(env: dict[str, str] | None = None) -> str | None:
    keys = openrouter_api_keys_from_env(env)
    return random.choice(keys) if keys else None


@dataclass
class OpenRouterClient:
    model: str = DEFAULT_OPENROUTER_MODEL
    thinking_level: str = "high"
    dry_run: bool = False

    def __post_init__(self) -> None:
        self.max_tokens = _env_int("OPENROUTER_MAX_TOKENS", 8192)
        self.request_timeout_seconds = _env_float("OPENROUTER_REQUEST_TIMEOUT_SECONDS", 900.0)
        self.max_attempts = max(1, _env_int("OPENROUTER_MAX_ATTEMPTS", 4))
        self.retry_base_seconds = _env_float("OPENROUTER_RETRY_BASE_SECONDS", 0.5)
        self.retry_max_seconds = _env_float("OPENROUTER_RETRY_MAX_SECONDS", 20.0)
        self.seed = _env_int("OPENROUTER_SEED", DEFAULT_OPENROUTER_SEED)
        self._client: Any = None
        self._client_is_async = False
        if self.dry_run:
            return

        api_key = openrouter_api_key_from_env()
        if not api_key:
            raise ValueError("OpenRouter credentials not found. Set OPENROUTER_API_KEY or OPENROUTER_API_KEYS.")
        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "base_url": OPENROUTER_BASE_URL,
            "max_retries": 0,
        }
        headers = _openrouter_default_headers()
        if headers:
            client_kwargs["default_headers"] = headers
        if self.request_timeout_seconds > 0:
            client_kwargs["timeout"] = self.request_timeout_seconds

        try:
            from openai import AsyncOpenAI  # type: ignore

            self._client = AsyncOpenAI(**client_kwargs)
            self._client_is_async = True
        except Exception:
            try:
                from openai import OpenAI  # type: ignore
            except Exception as exc:
                raise RuntimeError("Install the `openai` package to use the OpenRouter runner.") from exc
            self._client = OpenAI(**client_kwargs)
            self._client_is_async = False

    def build_payload(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                *_convert_chat_messages(messages),
            ],
            "extra_body": {"reasoning": _reasoning_config_from_thinking_level(self.thinking_level)},
            "temperature": 0,
            "seed": self.seed,
        }
        if tools:
            payload["tools"] = _convert_tools(tools)
        if self.max_tokens > 0:
            payload["max_tokens"] = self.max_tokens
        return payload

    async def generate(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if self._client is None:
            raise RuntimeError("OpenRouter client is unavailable in dry-run mode.")
        payload = self.build_payload(system_prompt=system_prompt, messages=messages, tools=tools)

        async def request_once() -> Any:
            if self._client_is_async:
                return await self._client.chat.completions.create(**payload)
            return await asyncio.to_thread(self._client.chat.completions.create, **payload)

        response = await _async_retry(
            request_once,
            max_attempts=self.max_attempts,
            base_delay=self.retry_base_seconds,
            max_delay=self.retry_max_seconds,
        )
        return _convert_response(response)

    async def generate_without_tools(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if self._client is None:
            raise RuntimeError("OpenRouter client is unavailable in dry-run mode.")
        payload = self.build_payload(system_prompt=system_prompt, messages=messages, tools=[])

        async def request_once() -> Any:
            if self._client_is_async:
                return await self._client.chat.completions.create(**payload)
            return await asyncio.to_thread(self._client.chat.completions.create, **payload)

        response = await _async_retry(
            request_once,
            max_attempts=self.max_attempts,
            base_delay=self.retry_base_seconds,
            max_delay=self.retry_max_seconds,
        )
        return _convert_response(response)

    async def close(self) -> None:
        close = getattr(self._client, "close", None)
        if close is None:
            return
        result = close()
        if asyncio.iscoroutine(result):
            await result


class ExperimentRun:
    def __init__(
        self,
        *,
        root: Path | None = None,
        mesh_path: Path | None = None,
        predictions_path: Path | None = None,
        timestamp: str | None = None,
    ) -> None:
        self.timestamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.root = (root or RUNS_DIR / self.timestamp).resolve()
        self.workspace_root = self.root / "workspace"
        self.artifacts_dir = self.root / "artifacts"
        self.trajectory_path = self.root / "trajectory.json"
        self.agent_context_path = self.root / "agent_context.json"
        self.mesh_path = (mesh_path or DEFAULT_MESH_PATH).expanduser().resolve()
        self.predictions_path = (
            predictions_path or DEFAULT_PREDICTIONS_PATH
        ).expanduser().resolve()
        self.system_prompt_path: str | None = None
        self.system_prompt: str | None = None
        self.available_tools: list[str] = []
        self.actions: list[dict[str, Any]] = []
        self.artifacts: list[dict[str, Any]] = []

    def prepare(self) -> None:
        self.workspace_root.mkdir(parents=True, exist_ok=False)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        (self.workspace_root / "wall_candidates.json").write_text(
            json.dumps({"walls": []}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        docs_root = self.workspace_root / "docs"
        docs_root.mkdir(parents=True, exist_ok=True)
        for doc_name in sorted(AGENT_DOC_FILES):
            shutil.copy2(REPO_ROOT / "docs" / doc_name, docs_root / doc_name)
        self.flush()

    def write_action(self, action_type: str, payload: dict[str, Any]) -> None:
        self.actions.append(
            {
                "index": len(self.actions),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "type": action_type,
                **_json_safe(payload),
            }
        )
        self.flush()

    def add_artifact(self, *, kind: str, path: Path, metadata: dict[str, Any] | None = None) -> None:
        record = {
            "kind": kind,
            "path": str(path),
            "relative_path": path.relative_to(self.root).as_posix()
            if _is_relative_to(path, self.root)
            else str(path),
        }
        self.artifacts.append(record)

    def flush(self) -> None:
        total_cost, total_cost_usage_count = _trajectory_total_cost(self.actions)
        payload = {
            "run_dir": str(self.root),
            "workspace_root": str(self.workspace_root),
            "mesh_path": str(self.mesh_path),
            "predictions_path": str(self.predictions_path),
            "system_prompt_path": self.system_prompt_path,
            "system_prompt": self.system_prompt,
            "available_tools": self.available_tools,
            "actions": self.actions,
            "total_cost": total_cost,
            "total_cost_usage_count": total_cost_usage_count,
        }
        self.trajectory_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def write_agent_context(self, *, last_iteration_text: str, reason: str, final_text: str) -> None:
        payload = {
            "schema_version": 1,
            "kind": "layout_agent_analysis_context",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "run_dir": str(self.root),
            "workspace_root": str(self.workspace_root),
            "mesh_path": str(self.mesh_path),
            "predictions_path": str(self.predictions_path),
            "system_prompt_path": self.system_prompt_path,
            "system_prompt": self.system_prompt or "",
            "instruction": ANALYSIS_CONTEXT_INSTRUCTION,
            "last_iteration_text": last_iteration_text,
            "completion": {
                "reason": reason,
                "final_text": final_text,
            },
        }
        self.agent_context_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _trajectory_total_cost(actions: list[dict[str, Any]]) -> tuple[float, int]:
    costs: list[float] = []
    for action in actions:
        usage = action.get("usage") if isinstance(action, dict) else None
        if isinstance(usage, dict) and isinstance(usage.get("cost"), (int, float)):
            costs.append(float(usage["cost"]))
    return round(sum(costs), 6), len(costs)


class LayoutAgentRunner:
    def __init__(
        self,
        *,
        model: str = DEFAULT_OPENROUTER_MODEL,
        prompt_path: str | None = None,
        max_turns: int = DEFAULT_MAX_TURNS,
        thinking_level: str = "high",
        dry_run: bool = False,
        run_root: Path | None = None,
        mesh_path: Path | None = None,
        predictions_path: Path | None = None,
        use_images: bool = True,
        final_layout_review: bool = False,
        prior_layout: dict[str, Any] | None = None,
    ) -> None:
        self.experiment = ExperimentRun(
            root=run_root,
            mesh_path=mesh_path,
            predictions_path=predictions_path,
        )
        self.prior_layout = prior_layout
        if not dry_run:
            self.experiment.prepare()
            os.environ["LAYOUT_AGENT_WORKSPACE_ROOT"] = str(self.experiment.workspace_root)
            os.environ["LAYOUT_AGENT_PREDICTIONS_PATH"] = str(self.experiment.predictions_path)
            self._seed_layout_prior()
        self.prompt_path, self.system_prompt = load_system_prompt_text(prompt_path, provider="openrouter")
        self.experiment.system_prompt_path = str(self.prompt_path)
        self.experiment.system_prompt = self.system_prompt
        if not dry_run:
            self.experiment.flush()
        self.tool_registry: ToolRegistry | None
        try:
            self.tool_registry = build_tool_registry()
            self.available_tool_names = _resolve_available_tool_names(self.tool_registry.get_all_tool_names())
            self.experiment.available_tools = sorted(self.available_tool_names)
            if not dry_run:
                self.experiment.flush()
            self.tools = agent_visible_tool_schemas(
                filter_tool_schemas_by_name(
                    self.tool_registry.get_tool_schemas(),
                    self.available_tool_names,
                )
            )
        except ModuleNotFoundError:
            if not dry_run:
                raise
            self.tool_registry = None
            self.available_tool_names = _resolve_available_tool_names(sorted(ALL_AGENT_TOOL_NAMES))
            self.experiment.available_tools = sorted(self.available_tool_names)
            self.tools = agent_visible_tool_schemas(
                filter_tool_schemas_by_name(
                    _fallback_tool_schemas_for_preview(),
                    self.available_tool_names,
                )
            )
        self.max_turns = max_turns
        self.client = OpenRouterClient(model=model, thinking_level=thinking_level, dry_run=dry_run)
        self.use_images = bool(use_images)
        self.final_layout_review = bool(final_layout_review)
        self._current_turn = 0
        self._last_context_messages: list[dict[str, Any]] = []
        self._candidate_tool_results: dict[str, dict[str, Any]] = {}
        self._candidate_tool_args: dict[str, dict[str, Any]] = {}
        self._candidate_checkpoint_completed = False
        self._active_topology_proposals: list[dict[str, Any]] = []
        self._topology_region_view_positions: dict[str, list[list[float]]] = {}
        self._topology_region_view_reviews: dict[str, list[dict[str, Any]]] = {}
        self._topology_decided_wall_ids: set[str] = set()
        self._topology_block_created_turn: int | None = None
        self._topology_block_expiry_logged = False
        self._topology_expiry_notice_shown = False
        self._high_confidence_prior_lines = high_confidence_prior_lines(self.prior_layout)
        self._prior_edit_warned: set[str] = set()
        self._last_layout_audit_message: str | None = None
        self._layout_audit_finish_challenged = False
    def _seed_layout_prior(self) -> None:
        if self.prior_layout is None:
            return
        write_seeded_wall_candidates(
            self.experiment.workspace_root / "wall_candidates.json",
            self.prior_layout["walls"],
        )
        self.experiment.write_action(
            "layout_prior_seeded",
            {
                "scene_id": self.prior_layout["scene_id"],
                "prior_layout_path": self.prior_layout["prior_layout_path"],
                "prior_wall_count": self.prior_layout["wall_count"],
            },
        )

    def build_initial_messages(self, user_prompt: str) -> list[dict[str, Any]]:
        workspace_root = self.experiment.workspace_root if self.experiment.workspace_root.exists() else REPO_ROOT
        docs_hint = _read_if_exists(workspace_root / "docs" / "overview.md")
        prior_note = ""
        if self.prior_layout is not None:
            prior_note = (
                "The layout prior is already seeded in wall_candidates.json as need_check walls "
                f"(source: layout_prior, {self.prior_layout['wall_count']} walls for "
                f"{self.prior_layout['scene_id']}). Confirm or edit those walls; do not treat "
                "memory as empty.\n\n"
            )
            listing = prior_confidence_listing(self.prior_layout)
            if listing:
                prior_note += f"Prior confidence per seeded wall: {listing}.\n\n"
        content = (
            f"{user_prompt.strip()}\n\n"
            "<workspace_context>\n"
            f"{prior_note}"
            "Files are isolated to this experiment workspace.\n"
            "Use workspace-relative paths with file tools.\n"
            "Durable working-memory file: wall_candidates.json. "
            "Use record_wall_evidence for normal wall_candidates.json updates.\n\n"
            "Available docs: docs/overview.md, docs/probing_layout_tools.md, "
            "docs/scene_exploration_tools.md, docs/file_management_tools.md.\n\n"
            "Current docs/overview.md:\n"
            f"{docs_hint}\n"
            "</workspace_context>"
        )
        return [{"role": "user", "content": content}]

    def build_request_preview(self, user_prompt: str) -> dict[str, Any]:
        messages = self._with_current_wall_candidates_message(self.build_initial_messages(user_prompt))
        return self.client.build_payload(
            system_prompt=self.system_prompt,
            messages=messages,
            tools=self.tools,
        )

    async def run(self, user_prompt: str) -> str:
        messages = self.build_initial_messages(user_prompt)
        final_text = ""
        completion_reason = "max_turns_exhausted"
        awaiting_final_layout_confirmation = False
        try:
            for turn in range(1, self.max_turns + 1):
                self._current_turn = turn
                messages = self._with_current_wall_candidates_message(messages)
                checkpoint_message = await self._maybe_build_candidate_checkpoint_message()
                if checkpoint_message is not None:
                    messages.append(checkpoint_message)
                self._last_context_messages = copy.deepcopy(messages)
                print(f"\n[turn {turn:02d}/{self.max_turns}] sending request")
                self.experiment.write_action(
                    "request_to_agent",
                    {
                        "turn": turn,
                        "text": _format_request_text(messages),
                    },
                )
                response = await self.client.generate(
                    system_prompt=self.system_prompt,
                    messages=messages,
                    tools=self.tools,
                )
                messages = _drop_latest_batch_image_messages(messages)
                self.experiment.write_action(
                    "agent_response",
                    {
                        "turn": turn,
                        "text": str(response.get("content") or ""),
                        "finish_reason": response.get("finish_reason"),
                        "usage": _compact_usage(response.get("usage")),
                        "reasoning": _extract_reasoning_text(response.get("extra_content")),
                        "tool_calls": _simplify_tool_calls(
                            response.get("tool_calls")
                            if isinstance(response.get("tool_calls"), list)
                            else []
                        ),
                    },
                )
                print(f"[turn {turn:02d}] received response")
                assistant_message = _build_assistant_message(response)
                messages.append(assistant_message)
                text = str(response.get("content") or "").strip()
                tool_calls = response.get("tool_calls") if isinstance(response.get("tool_calls"), list) else []
                if text:
                    final_text = text
                    print(f"\n[assistant turn {turn}]\n{text}\n")
                if not text and not tool_calls:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous response was empty and contained no tool calls. "
                                "Continue the task now: call an appropriate tool or return a substantive final answer."
                            ),
                        }
                    )
                    self.experiment.write_action(
                        "empty_agent_response",
                        {
                            "turn": turn,
                            "text": "Empty agent response with no tool calls; runner requested continuation.",
                        },
                    )
                    continue
                if not tool_calls:
                    readiness_message = self._build_final_layout_readiness_block_message(final_text)
                    if readiness_message is not None:
                        messages.append(readiness_message)
                        awaiting_final_layout_confirmation = False
                        continue
                    if awaiting_final_layout_confirmation:
                        completion_reason = "agent_confirmed_final_layout"
                        return await self._finish_run(final_text, completion_reason)
                    if not self.final_layout_review:
                        completion_reason = "agent_finished"
                        return await self._finish_run(final_text, completion_reason)
                    review_message = await self._build_final_layout_review_message(final_text)
                    if review_message is None:
                        completion_reason = "agent_finished"
                        return await self._finish_run(final_text, completion_reason)
                    messages.append(review_message)
                    awaiting_final_layout_confirmation = True
                    self.experiment.write_action(
                        "final_layout_review_requested",
                        {
                            "turn": turn,
                            "text": _message_content_to_text(review_message.get("content")),
                        },
                    )
                    continue
                awaiting_final_layout_confirmation = False
                image_messages: list[dict[str, Any]] = []
                tool_names_in_batch = {_tool_call_name(tool_call) for tool_call in tool_calls}
                block_diagonal_candidates = {
                    "find_axis_aligned_wall_candidates",
                    "find_diagonal_wall_candidates",
                }.issubset(tool_names_in_batch)
                render_room_view_count = 0
                executed_tool_entries: list[dict[str, Any]] = []
                for tool_call in tool_calls:
                    tool_name = _tool_call_name(tool_call)
                    print(f"[turn {turn:02d}] executing tool: {tool_name}")
                    if tool_name == "find_diagonal_wall_candidates" and block_diagonal_candidates:
                        raw_tool_message = _blocked_diagonal_candidate_tool_message(tool_call)
                    elif tool_name == "render_room_view":
                        render_room_view_count += 1
                        if render_room_view_count > MAX_RENDER_ROOM_VIEW_CALLS_PER_TURN:
                            raw_tool_message = _blocked_render_room_view_batch_message(tool_call)
                        else:
                            raw_tool_message = await self._execute_tool_call(tool_call)
                    else:
                        raw_tool_message = await self._execute_tool_call(tool_call)
                    executed_tool_entries.append(
                        {
                            "tool_call": tool_call,
                            "tool_name": tool_name,
                            "raw_tool_message": raw_tool_message,
                        }
                    )
                room_view_reviews = await self._review_room_view_batch(executed_tool_entries)
                for entry in executed_tool_entries:
                    tool_call = entry["tool_call"]
                    tool_name = entry["tool_name"]
                    raw_tool_message = entry["raw_tool_message"]
                    if tool_name == "render_room_view":
                        review = room_view_reviews.get(str(raw_tool_message.get("tool_call_id") or ""))
                        if review is None and _extract_image_path_from_tool_message(raw_tool_message) is not None:
                            review = _unavailable_room_view_review(str(raw_tool_message.get("tool_call_id") or ""))
                        if review is not None:
                            raw_tool_message = _attach_independent_review(raw_tool_message, review)
                            entry["raw_tool_message"] = raw_tool_message
                        reviewed_result = _extract_tool_result(raw_tool_message)
                        if isinstance(reviewed_result, dict):
                            self._record_topology_region_view(reviewed_result)
                    agent_tool_message = _agent_facing_tool_message(raw_tool_message, tool_name)
                    messages.append(agent_tool_message)
                    if self.use_images and tool_name != "render_room_view":
                        image_message = self._image_message_from_tool_message(raw_tool_message)
                        if image_message is not None:
                            image_messages.append(image_message)
                    self.experiment.write_action(
                        "tool_result",
                        {
                            "turn": turn,
                            "tool_call": _simplify_tool_call(tool_call),
                            "result": _compact_tool_message(raw_tool_message, tool_name),
                        },
                    )
                    print(f"[turn {turn:02d} tool {raw_tool_message.get('name')}]: {agent_tool_message.get('content')[:600]}")
                for image_message in image_messages:
                    messages.append(image_message)
            return await self._run_max_turns_final_decision(
                messages,
                final_text or f"Stopped after max_turns={self.max_turns} without a final answer.",
                completion_reason,
            )
        finally:
            await self.client.close()

    def _with_current_wall_candidates_message(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        candidates_path = self.experiment.workspace_root / "wall_candidates.json"
        candidates_text = _read_if_exists(candidates_path)
        wall_memory = _read_wall_memory(candidates_path)
        wall_count = len(_wall_memory_overlays(wall_memory))
        recording_nudge = (
            "Almost every turn must include record_wall_evidence for new or updated walls. "
            "Do not wait until a wall is ready to accept. Write candidate/need_check as soon as "
            "this turn gave approximate endpoints, including local protrusions, stubs, and jogs. "
            "You may call record_wall_evidence in the same turn as render/score/exploration tools. "
            "Use record_wall_evidence rather than manual JSON edits for normal updates."
        )
        if wall_count == 0:
            recording_nudge += (
                " wall_candidates.json currently has no walls. Record the walls you already see "
                "from top-down, crop, axis, potential-wall, or room-view evidence in this turn."
            )
        elif not self._candidate_checkpoint_completed and self._current_turn < CANDIDATE_CHECKPOINT_MAX_TURN:
            recording_nudge += (
                f" Topology candidates are generated by turn {CANDIDATE_CHECKPOINT_MAX_TURN}; "
                "keep writing visible walls now so that checkpoint can compare against them."
            )
        state_message = {
            "role": "user",
            "_layout_agent_state": "wall_candidates",
            "content": (
                f"{self._turn_budget_summary()}\n"
                "Current wall_candidates.json evidence log. "
                "Use this state when choosing the next action. "
                f"{recording_nudge}\n\n"
                f"{candidates_text}"
            ),
        }
        return [
            message
            for message in messages
            if message.get("_layout_agent_state") != "wall_candidates"
        ] + [state_message]

    async def _maybe_build_candidate_checkpoint_message(self) -> dict[str, Any] | None:
        if self._candidate_checkpoint_completed:
            return None
        if self._current_turn > CANDIDATE_CHECKPOINT_MAX_TURN:
            self._candidate_checkpoint_completed = True
            return None

        wall_memory = _read_wall_memory(self.experiment.workspace_root / "wall_candidates.json")
        has_geometry = _wall_memory_has_geometry(wall_memory)
        at_deadline = self._current_turn >= CANDIDATE_CHECKPOINT_MAX_TURN
        if not has_geometry and not at_deadline:
            return None

        current_overlays = _wall_memory_overlays(wall_memory)
        await self._ensure_candidate_checkpoint_tools(current_overlays)
        if not at_deadline and not CANDIDATE_CHECKPOINT_TOOLS.issubset(self._candidate_tool_results):
            return None

        from tools.candidate_aggregation import (
            build_topology_candidate_digest,
            overlays_for_candidate_digest,
            proposal_is_already_found,
        )

        digest = await asyncio.to_thread(
            build_topology_candidate_digest,
            mesh_path=self.experiment.mesh_path,
            axis_result=self._candidate_tool_results.get("find_axis_aligned_wall_candidates") or {},
            potential_result=self._candidate_tool_results.get("find_potential_wall") or {},
            object_bbox_result=self._candidate_tool_results.get("check_object_bboxes") or {},
            segmentation_result={},
            wall_memory=wall_memory,
            predictions_path=self.experiment.predictions_path,
            max_proposals=2,
        )
        proposals = digest.get("proposals") if isinstance(digest.get("proposals"), list) else []
        proposals = [
            proposal
            for proposal in proposals
            if isinstance(proposal, dict)
            and not proposal_is_already_found(proposal, wall_memory)
        ]
        self._candidate_checkpoint_completed = True
        if not proposals:
            self.experiment.write_action(
                "candidate_checkpoint_skipped",
                {
                    "turn": self._current_turn,
                    "reason": "no strong unexplained topology proposal",
                    "digest": digest,
                },
            )
            return None

        self._active_topology_proposals = proposals
        self._topology_block_created_turn = self._current_turn
        self._topology_region_view_positions = {
            str(proposal["proposal_id"]): [] for proposal in proposals
        }
        self._topology_region_view_reviews = {
            str(proposal["proposal_id"]): [] for proposal in proposals
        }
        questions_path = self.experiment.workspace_root / "topology_questions.json"
        questions_path.write_text(
            json.dumps(
                {
                    "created_turn": self._current_turn,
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
        artifact = await self._save_layout_topdown(
            overlays,
            kind="candidate_topology_checkpoint",
        )
        image_path = (
            artifact.get("path")
            if isinstance(artifact, dict) and artifact.get("status") == "success"
            else None
        )
        text = _format_candidate_checkpoint_message(
            proposals,
            required_views=TOPOLOGY_REGION_REQUIRED_VIEWS,
        )
        self.experiment.write_action(
            "candidate_topology_checkpoint",
            {
                "turn": self._current_turn,
                "proposals": proposals,
                "topdown_path": image_path,
                "text": text,
            },
        )
        content: str | list[dict[str, Any]] = text
        if self.use_images and isinstance(image_path, str) and image_path:
            content = [
                {"type": "input_text", "text": text},
                {"type": "input_image", "image_path": image_path, "detail": "high"},
            ]
        return {
            "role": "user",
            "_layout_agent_image_batch": "latest",
            "_layout_agent_candidate_checkpoint": True,
            "content": content,
        }

    async def _ensure_candidate_checkpoint_tools(
        self,
        current_overlays: list[dict[str, Any]],
    ) -> None:
        missing = CANDIDATE_CHECKPOINT_TOOLS - set(self._candidate_tool_results)
        potential_args = self._candidate_tool_args.get("find_potential_wall", {})
        if (
            "find_potential_wall" not in missing
            and not potential_args.get("known_walls")
        ):
            missing.add("find_potential_wall")
        tool_args: dict[str, dict[str, Any]] = {
            "render_topdown_view": {"grid": True, "wall_overlays": current_overlays},
            "find_axis_aligned_wall_candidates": {
                "output_modality": "all",
                "top_k": 6,
                "bin_size": 0.1,
            },
            "find_potential_wall": {
                "output_modality": "all",
                "top_k": 8,
                "known_walls": current_overlays,
            },
        }
        for name in (
            "render_topdown_view",
            "find_axis_aligned_wall_candidates",
            "find_potential_wall",
        ):
            if name not in missing:
                continue
            tool_call = {
                "id": f"candidate_checkpoint_{name}_{uuid.uuid4().hex}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(tool_args[name], ensure_ascii=False),
                },
            }
            raw_tool_message = await self._execute_tool_call(tool_call)
            compact = _compact_tool_message(raw_tool_message, name)
            self.experiment.write_action(
                "candidate_checkpoint_auto_tool",
                {
                    "turn": self._current_turn,
                    "tool_call": _simplify_tool_call(tool_call),
                    "result": compact,
                },
            )

    def _is_max_turns_final_decision(self) -> bool:
        return self._current_turn > self.max_turns

    def _turn_budget_summary(self) -> str:
        if self._is_max_turns_final_decision():
            lines = [
                f"Turn budget: exhausted. This is the final decision turn "
                f"({self._current_turn}/{self.max_turns}). Topology acceptance blocks are lifted. "
                "Write the final accepted layout yourself with record_wall_evidence."
            ]
        else:
            remaining = max(self.max_turns - self._current_turn, 0)
            lines = [
                f"Turn budget: {self._current_turn}/{self.max_turns} ({remaining} remaining)."
            ]
            if not self._candidate_checkpoint_completed:
                if self._current_turn < CANDIDATE_CHECKPOINT_MAX_TURN:
                    lines.append(
                        f"Record visible walls this turn. Topology candidates are generated by "
                        f"turn {CANDIDATE_CHECKPOINT_MAX_TURN} even if wall_candidates is still incomplete."
                    )
                else:
                    lines.append(
                        "Record visible walls this turn. Topology candidates are generated now "
                        "from available tool outputs even if wall_candidates is empty."
                    )
        blocking: list[str] = []
        for proposal in self._active_topology_proposals:
            if self._topology_proposal_resolved(proposal):
                continue
            proposal_id = str(proposal.get("proposal_id") or "unknown")
            affected = ", ".join(
                str(wall_id)
                for wall_id in proposal.get("affected_wall_ids", [])
                if isinstance(wall_id, str)
            ) or "no affected walls"
            reviews = self._topology_region_view_reviews.get(proposal_id, [])
            decisive = sum(
                1
                for review in reviews
                if review.get("decision") in {"supports_current_path", "supports_proposed_path"}
            )
            blocking.append(
                f"{proposal_id} blocks {affected}; "
                f"decisive reviews {decisive}/{TOPOLOGY_REGION_REQUIRED_VIEWS}"
            )
        if blocking and self._topology_block_has_expired():
            # Say this once. Repeating it every remaining turn made the agent restate decisions it
            # had already recorded instead of moving on.
            if not self._topology_expiry_notice_shown:
                self._topology_expiry_notice_shown = True
                lines.append(
                    "Topology acceptance blocks have expired and are lifted ("
                    + "; ".join(blocking)
                    + "). Decide those walls now from the evidence you already have and "
                    "do not spend more room views on the proposal region."
                )
        elif blocking:
            remaining_block_turns = max(
                TOPOLOGY_BLOCK_MAX_TURNS
                - (self._current_turn - (self._topology_block_created_turn or self._current_turn)),
                0,
            )
            lines.append(
                "Active topology blocks: "
                + "; ".join(blocking)
                + f". These blocks lift automatically in {remaining_block_turns} turn(s)."
            )
        return " ".join(lines)

    def _topology_block_has_expired(self) -> bool:
        if self._topology_block_created_turn is None:
            return False
        if self._current_turn - self._topology_block_created_turn < TOPOLOGY_BLOCK_MAX_TURNS:
            return False
        if not self._topology_block_expiry_logged:
            self._topology_block_expiry_logged = True
            self.experiment.write_action(
                "topology_block_expired",
                {
                    "turn": self._current_turn,
                    "created_turn": self._topology_block_created_turn,
                    "max_turns": TOPOLOGY_BLOCK_MAX_TURNS,
                    "unresolved_proposal_ids": [
                        str(proposal.get("proposal_id"))
                        for proposal in self._active_topology_proposals
                        if not self._topology_proposal_review_complete(proposal)
                    ],
                },
            )
        return True

    def _record_wall_acceptance_is_blocked(self, args: dict[str, Any]) -> bool:
        if self._is_max_turns_final_decision():
            return False
        if args.get("status") != "accepted":
            return False
        if self._topology_block_has_expired():
            return False
        wall_id = str(args.get("wall_id") or "")
        return any(
            wall_id in proposal.get("affected_wall_ids", [])
            and not self._topology_proposal_review_complete(proposal)
            for proposal in self._active_topology_proposals
        )

    def _topology_acceptance_block_error(self, wall_id: str) -> str:
        proposal_ids = [
            str(proposal.get("proposal_id"))
            for proposal in self._active_topology_proposals
            if wall_id in proposal.get("affected_wall_ids", [])
            and not self._topology_proposal_review_complete(proposal)
        ]
        remaining_block_turns = max(
            TOPOLOGY_BLOCK_MAX_TURNS
            - (self._current_turn - (self._topology_block_created_turn or self._current_turn)),
            0,
        )
        return (
            f"Acceptance of {wall_id!r} is temporarily blocked by topology proposal(s) "
            f"{', '.join(proposal_ids)}; the block lifts automatically in "
            f"{remaining_block_turns} turn(s). Render the proposed connected region from "
            f"{TOPOLOGY_REGION_REQUIRED_VIEWS} distinct camera positions with the `primary` "
            "candidate segment in the wall_overlays batch; secondary hint segments are optional. "
            "Candidate lengths and both endpoints are "
            "rough investigation bounds: shorten, extend, or reposition them instead of rejecting "
            "a supported subsegment because an approximate tail is wrong. Only clear, decisive "
            "reviews count; occluded, unclear, or low-confidence reviews do not clear this block. "
            "Use the returned topology_analysis and "
            "endpoints_analysis to decide whether to trim the current walls and add the proposed "
            "path or retain the current path. Recheck the checkpoint/global top-down when it shows "
            "the footprint more clearly than a local room view."
        )

    def _record_topology_region_view(self, result: dict[str, Any]) -> None:
        overlays = result.get("wall_overlays")
        room_view = result.get("room_view")
        if not isinstance(overlays, list) or not isinstance(room_view, dict):
            return
        position = room_view.get("position_xy")
        if not isinstance(position, list) or len(position) != 2:
            return
        for proposal in self._active_topology_proposals:
            if not _room_view_covers_topology_proposal(overlays, proposal):
                continue
            proposal_id = str(proposal.get("proposal_id"))
            positions = self._topology_region_view_positions.setdefault(proposal_id, [])
            reviews = self._topology_region_view_reviews.setdefault(proposal_id, [])
            point = [float(position[0]), float(position[1])]
            if all(math.dist(point, previous) >= 0.3 for previous in positions):
                positions.append(point)
                reviews.append(
                    _topology_region_review_summary(
                        result.get("independent_review"),
                        position=point,
                    )
                )
                self._persist_topology_question_progress()

    def _topology_proposal_review_complete(self, proposal: dict[str, Any]) -> bool:
        proposal_id = str(proposal.get("proposal_id"))
        decisive = [
            review.get("decision")
            for review in self._topology_region_view_reviews.get(proposal_id, [])
            if review.get("decision") in {"supports_current_path", "supports_proposed_path"}
        ]
        if len(decisive) < TOPOLOGY_REGION_REQUIRED_VIEWS:
            return False
        recent = decisive[-TOPOLOGY_REGION_REQUIRED_VIEWS:]
        if len(set(recent)) != 1:
            return False
        # A conflicting earlier decisive view requires one additional decisive
        # camera before the newer consensus can clear the topology blocker.
        if any(decision != recent[-1] for decision in decisive[:-TOPOLOGY_REGION_REQUIRED_VIEWS]):
            return len(decisive) >= TOPOLOGY_REGION_REQUIRED_VIEWS + 1
        return True

    def _topology_proposal_resolved(self, proposal: dict[str, Any]) -> bool:
        affected = {
            str(wall_id)
            for wall_id in proposal.get("affected_wall_ids", [])
            if isinstance(wall_id, str)
        }
        if not affected.issubset(self._topology_decided_wall_ids):
            return False
        # Once the block has expired the agent is told to decide from the evidence it already has,
        # so its recorded decisions close the proposal even without two decisive regional reviews.
        return self._topology_proposal_review_complete(proposal) or self._topology_block_has_expired()

    def _record_topology_wall_decision(self, args: dict[str, Any]) -> None:
        wall_id = str(args.get("wall_id") or "")
        if not wall_id:
            return
        changed = False
        for proposal in self._active_topology_proposals:
            if wall_id in proposal.get("affected_wall_ids", []) and (
                self._topology_proposal_review_complete(proposal)
                or self._topology_block_has_expired()
            ):
                self._topology_decided_wall_ids.add(wall_id)
                changed = True
        if changed:
            self._persist_topology_question_progress()

    def _layout_audit_message(self) -> str:
        """Check the working layout against room-level invariants; empty when it is clean."""

        if self.prior_layout is None:
            return ""
        return audit_wall_candidates(
            self.experiment.workspace_root / "wall_candidates.json",
            self.experiment.mesh_path,
        )

    def _attach_layout_audit(self, result: ToolResult) -> None:
        if not isinstance(result.output, dict):
            return
        message = self._layout_audit_message()
        # Repeating an unchanged verdict every turn would bury it; report each new one once.
        if message == self._last_layout_audit_message:
            return
        self._last_layout_audit_message = message
        if not message:
            return
        result.output["layout_audit"] = message
        self.experiment.write_action(
            "layout_audit",
            {"turn": self._current_turn, "message": message},
        )

    def _warn_on_high_confidence_prior_edit(self, args: dict[str, Any], result: ToolResult) -> None:
        wall_id = str(args.get("wall_id") or "")
        prior_endpoints = self._high_confidence_prior_lines.get(wall_id)
        # One warning per wall, on the turn the conflict first appears; repeating it every time the
        # agent re-records the same wall only burns context and gets tuned out.
        if prior_endpoints is None or wall_id in self._prior_edit_warned or not isinstance(result.output, dict):
            return
        check = prior_edit_check(args, prior_endpoints)
        if check is None:
            return
        self._prior_edit_warned.add(wall_id)
        result.output["prior_check"] = check["text"]
        self.experiment.write_action(
            "high_confidence_prior_edit",
            {
                "turn": self._current_turn,
                "wall_id": wall_id,
                "status": check["status"],
                "moved_m": check["moved_m"],
            },
        )

    def _persist_topology_question_progress(self) -> None:
        path = self.experiment.workspace_root / "topology_questions.json"
        if not path.exists():
            return
        payload = _read_wall_memory(path)
        payload["status"] = (
            "resolved"
            if all(
                self._topology_proposal_resolved(proposal)
                for proposal in self._active_topology_proposals
            )
            else (
                "reviewed"
                if all(
                    self._topology_proposal_review_complete(proposal)
                    for proposal in self._active_topology_proposals
                )
                else "needs_review"
            )
        )
        payload["region_view_positions"] = self._topology_region_view_positions
        payload["region_view_reviews"] = self._topology_region_view_reviews
        payload["decided_wall_ids"] = sorted(self._topology_decided_wall_ids)
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def _topology_readiness_block_message(
        self,
        final_text: str,
    ) -> dict[str, Any] | None:
        unresolved = [
            proposal
            for proposal in self._active_topology_proposals
            if not self._topology_proposal_resolved(proposal)
        ]
        if not unresolved:
            return None
        summary = [
            {
                "proposal_id": proposal.get("proposal_id"),
                "affected_wall_ids": proposal.get("affected_wall_ids"),
                "completed_region_views": len(
                    self._topology_region_view_positions.get(
                        str(proposal.get("proposal_id")),
                        [],
                    )
                ),
                "decisive_region_reviews": sum(
                    review.get("decision")
                    in {"supports_current_path", "supports_proposed_path"}
                    for review in self._topology_region_view_reviews.get(
                        str(proposal.get("proposal_id")),
                        [],
                    )
                ),
                "required_region_views": TOPOLOGY_REGION_REQUIRED_VIEWS,
                "affected_walls_with_recorded_decision": sorted(
                    set(proposal.get("affected_wall_ids", []))
                    & self._topology_decided_wall_ids
                ),
            }
            for proposal in unresolved
        ]
        message = (
            "Finish is blocked by unresolved high-priority topology regions.\n\n"
            f"{json.dumps(summary, indent=2, ensure_ascii=False)}\n\n"
            "For each proposal, render the whole connected region from distinct camera positions "
            "with every proposed/investigation segment in one wall_overlays batch. The displayed "
            "lengths and endpoints are deliberately rough investigation bounds: use "
            "topology_analysis and endpoints_analysis to shorten, extend, or reposition them. Do "
            "not reject a supported candidate merely because one approximate tail crosses open "
            "space. Occluded, unclear, or low-confidence reviews do not count. "
            "If room views conflict with the checkpoint/global top-down, inspect "
            "the top-down footprint again; it can be more reliable for plan topology. Then call "
            "record_wall_evidence for every affected current wall to explicitly record whether it "
            "was trimmed/replaced or retained.\n\n"
            f"Your previous final answer was:\n{final_text}"
        )
        return {"role": "user", "content": message}

    def _layout_audit_finish_message(self) -> dict[str, Any] | None:
        """Raise a whole-layout regression once, right before the agent locks the answer in."""

        if self._layout_audit_finish_challenged:
            return None
        message = self._layout_audit_message()
        if not message:
            return None
        self._layout_audit_finish_challenged = True
        text = finish_challenge_text(message)
        self.experiment.write_action(
            "layout_audit_finish_challenge",
            {"turn": self._current_turn, "text": text},
        )
        return {"role": "user", "content": text}

    def _build_final_layout_readiness_block_message(self, final_text: str) -> dict[str, Any] | None:
        topology_block = self._topology_readiness_block_message(final_text)
        if topology_block is not None:
            return topology_block
        readiness = build_final_layout_from_wall_candidates(self.experiment.workspace_root / "wall_candidates.json")
        if readiness.get("status") == "success":
            return self._layout_audit_finish_message()
        message = (
            "Finish is blocked because wall_candidates.json is not ready for final layout export.\n\n"
            "Before finishing, every wall hypothesis must be resolved: accepted walls must have valid "
            "best_estimate geometry, and every candidate/need_check wall must be either accepted or rejected.\n\n"
            "Readiness check result:\n"
            f"{json.dumps(readiness, indent=2, ensure_ascii=False)}\n\n"
            f"Your previous final answer was:\n{final_text}\n\n"
            "Continue now. Use `record_wall_evidence` to accept/reject unresolved walls or fix invalid accepted walls. "
            "Do not finish until this readiness check can pass."
        )
        self.experiment.write_action(
            "final_layout_readiness_blocked_finish",
            {
                "turn": self._current_turn,
                "readiness": readiness,
                "text": message,
            },
        )
        return {"role": "user", "content": message}

    async def _run_max_turns_final_decision(
        self,
        messages: list[dict[str, Any]],
        final_text: str,
        completion_reason: str,
    ) -> str:
        self._current_turn = self.max_turns + 1
        messages = self._with_current_wall_candidates_message(messages)
        topdown_artifact = await self._save_current_accepted_topdown(kind="max_turns_final_topdown")
        final_decision_message = self._build_max_turns_final_decision_message(
            final_text,
            topdown_artifact=topdown_artifact,
        )
        messages.append(final_decision_message)
        self._last_context_messages = copy.deepcopy(messages)
        self.experiment.write_action(
            "max_turns_final_decision_requested",
            {
                "turn": self._current_turn,
                "completion_reason": completion_reason,
                "topdown_artifact": topdown_artifact,
                "text": _message_content_to_text(final_decision_message.get("content")),
            },
        )
        print(f"\n[turn {self._current_turn:02d}/{self.max_turns} final decision] sending request")
        response = await self.client.generate(
            system_prompt=self.system_prompt,
            messages=messages,
            tools=_filter_tool_schemas_for_names(self.tools, {"record_wall_evidence"}),
        )
        self.experiment.write_action(
            "agent_response",
            {
                "turn": self._current_turn,
                "text": str(response.get("content") or ""),
                "finish_reason": response.get("finish_reason"),
                "usage": _compact_usage(response.get("usage")),
                "reasoning": _extract_reasoning_text(response.get("extra_content")),
                "tool_calls": _simplify_tool_calls(
                    response.get("tool_calls") if isinstance(response.get("tool_calls"), list) else []
                ),
                "phase": "max_turns_final_decision",
            },
        )
        text = str(response.get("content") or "").strip()
        if text:
            final_text = text
            print(f"\n[assistant final decision]\n{text}\n")
        tool_calls = response.get("tool_calls") if isinstance(response.get("tool_calls"), list) else []
        if not tool_calls:
            self.experiment.write_action(
                "max_turns_final_decision_no_tools",
                {
                    "turn": self._current_turn,
                    "text": "Agent returned no record_wall_evidence calls during final decision turn.",
                },
            )
        for tool_call in tool_calls:
            tool_name = _tool_call_name(tool_call)
            if tool_name != "record_wall_evidence":
                raw_tool_message = _blocked_max_turns_final_tool_message(tool_call)
            else:
                raw_tool_message = await self._execute_tool_call(tool_call)
            self.experiment.write_action(
                "tool_result",
                {
                    "turn": self._current_turn,
                    "tool_call": _simplify_tool_call(tool_call),
                    "result": _compact_tool_message(raw_tool_message, tool_name),
                    "phase": "max_turns_final_decision",
                },
            )
            print(f"[turn {self._current_turn:02d} final tool {raw_tool_message.get('name')}]: {raw_tool_message.get('content', '')[:600]}")
        return await self._finish_run(final_text, "max_turns_final_decision", require_resolved=False)

    def _build_max_turns_final_decision_message(
        self,
        final_text: str,
        *,
        topdown_artifact: dict[str, Any] | None,
    ) -> dict[str, Any]:
        topdown_text = (
            f"Current accepted-wall top-down render: {topdown_artifact.get('path')}"
            if isinstance(topdown_artifact, dict) and topdown_artifact.get("status") == "success"
            else f"Current accepted-wall top-down render unavailable: {topdown_artifact}"
        )
        audit_message = self._layout_audit_message()
        audit_text = f"{audit_message} Fix this now or keep it deliberately.\n\n" if audit_message else ""
        text = (
            "The normal turn budget is exhausted. You have exactly one final decision turn.\n\n"
            "Topology acceptance blocks are lifted for this turn. Decide the final layout yourself: "
            "do not wait for remaining topology reviews, and do not expect the harness to invent a closed contour. "
            "Use the current accepted-wall top-down render below. "
            "Record every final decision with `record_wall_evidence` in this response. You may add missing walls, accept "
            "`need_check`/`candidate` walls, reject walls that should not be in the final layout, or update endpoints for "
            "walls that should be accepted. Every wall you want in the final exported layout must have `status: \"accepted\"` "
            "and a valid `best_estimate`. Walls you do not want in the final layout should be marked `rejected`. "
            "The export will use the accepted walls you write, even if the perimeter is still open.\n\n"
            "Do not call exploratory tools. Do not finish with prose only. Write the final state through `record_wall_evidence` now.\n\n"
            f"{audit_text}"
            f"{topdown_text}\n\n"
            f"Previous final/summary text:\n{final_text}"
        )
        content: str | list[dict[str, Any]] = text
        image_path = topdown_artifact.get("path") if isinstance(topdown_artifact, dict) else None
        if self.use_images and isinstance(image_path, str) and image_path:
            content = [
                {"type": "input_text", "text": text},
                {"type": "input_image", "image_path": image_path, "detail": "high"},
            ]
        return {"role": "user", "_layout_agent_image_batch": "latest", "content": content}

    async def _finish_run(self, final_text: str, reason: str, *, require_resolved: bool = True) -> str:
        last_iteration_text = _format_request_text(self._last_context_messages)
        final_artifacts = await self._save_final_layout_artifacts(require_resolved=require_resolved)
        self.experiment.write_action(
            "run_finished",
            {
                "reason": reason,
                "text": final_text,
                "artifacts": _artifact_paths_from_final_artifacts(final_artifacts),
            },
        )
        self.experiment.write_agent_context(
            last_iteration_text=last_iteration_text,
            reason=reason,
            final_text=final_text,
        )
        artifact_text = _format_final_artifact_text(final_artifacts)
        print(f"\n[run finished] reason={reason}{artifact_text}")
        return f"{final_text}\n\nRun finished: {reason}{artifact_text}".strip()

    async def _execute_tool_call(self, tool_call: dict[str, Any]) -> dict[str, Any]:
        tool_call_id = str(tool_call.get("id") or f"call_{uuid.uuid4().hex}")
        name, args, parse_error = _parse_tool_call(tool_call)
        if parse_error:
            result = ToolResult(error=parse_error, tool_call_id=tool_call_id)
        elif not name:
            result = ToolResult(error="Tool call has no function name.", tool_call_id=tool_call_id)
        elif self.tool_registry is None:
            result = ToolResult(error="Tool registry is unavailable.", tool_call_id=tool_call_id)
        elif name not in self.available_tool_names:
            result = ToolResult(error=f"Tool `{name}` is not available in this run.", tool_call_id=tool_call_id)
        elif name == "record_wall_evidence" and self._record_wall_acceptance_is_blocked(args):
            result = ToolResult(
                error=self._topology_acceptance_block_error(str(args.get("wall_id") or "")),
                tool_call_id=tool_call_id,
            )
        else:
            try:
                args = self._normalize_tool_args(name, args)
                result = await _execute_registered_tool(self.tool_registry, name, args, tool_call_id)
                result = await self._postprocess_tool_result(name, args, result)
            except Exception as exc:
                result = ToolResult(
                    error=(
                        f"Runner failed while preparing `{name}`: {exc}. "
                        "Check the tool arguments and retry."
                    ),
                    tool_call_id=tool_call_id,
                )
        return {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": name,
            "content": json.dumps(
                {k: v for k, v in result.to_dict().items() if k != "tool_call_id"},
                ensure_ascii=False,
            ),
        }

    def _image_message_from_tool_message(self, tool_message: dict[str, Any]) -> dict[str, Any] | None:
        image_path = _extract_image_path_from_tool_message(tool_message)
        if image_path is None:
            return None
        return {
            "role": "user",
            "_layout_agent_image_batch": "latest",
            "content": [
                {
                    "type": "input_text",
                    "text": (
                        f"The previous `{tool_message.get('name')}` call "
                        f"({tool_message.get('tool_call_id')}) produced this image. "
                        "Inspect it directly; you do not need to read it from a path."
                    ),
                },
                {
                    "type": "input_image",
                    "image_path": str(image_path),
                    "detail": "high",
                },
            ],
        }

    async def _review_room_view_batch(self, entries: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        if not self.use_images:
            return {}
        review_items: list[dict[str, Any]] = []
        content: list[dict[str, Any]] = []
        for entry in entries:
            if entry.get("tool_name") != "render_room_view":
                continue
            raw_tool_message = entry.get("raw_tool_message")
            if not isinstance(raw_tool_message, dict):
                continue
            image_path = _extract_image_path_from_tool_message(raw_tool_message)
            result = _extract_tool_result(raw_tool_message)
            if image_path is None or not isinstance(result, dict):
                continue
            render_id = str(raw_tool_message.get("tool_call_id") or "")
            room_view = result.get("room_view") if isinstance(result.get("room_view"), dict) else {}
            wall_overlays = _summarize_wall_overlays(result.get("wall_overlays"))
            review_items.append(
                {
                    "render_id": render_id,
                    "question": room_view.get("question"),
                    "room_view": _pick(room_view, ["position_xy", "heading_degrees", "look_at_xy", "camera_height", "pitch_degrees", "fov_degrees"]),
                    "wall_overlays": wall_overlays,
                }
            )
            content.append(
                {
                    "type": "input_text",
                    "text": (
                        f"Render id: {render_id}\n"
                        f"Metadata:\n{json.dumps(review_items[-1], ensure_ascii=False)}"
                    ),
                }
            )
            content.append({"type": "input_image", "image_path": str(image_path), "detail": "high"})
        if not review_items:
            return {}

        request_messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "Review this batch of render_room_view images independently. "
                            "Do not assume any prior wall status or confidence. Return strict JSON only."
                        ),
                    },
                    *content,
                ],
            }
        ]
        self.experiment.write_action(
            "room_view_review_request",
            {
                "turn": self._current_turn,
                "items": review_items,
            },
        )
        try:
            response = await self.client.generate_without_tools(
                system_prompt=ROOM_VIEW_REVIEWER_SYSTEM_PROMPT,
                messages=request_messages,
            )
            review_payload = _parse_reviewer_json(str(response.get("content") or ""))
            review_usage = _compact_usage(response.get("usage"))
        except Exception as exc:
            review_payload = {"reviews": [], "error": str(exc)}
            review_usage = None
        self.experiment.write_action(
            "room_view_review_response",
            {
                "turn": self._current_turn,
                "review": review_payload,
                "usage": review_usage,
            },
        )
        reviews = review_payload.get("reviews") if isinstance(review_payload, dict) else None
        if not isinstance(reviews, list):
            return {}
        by_id: dict[str, dict[str, Any]] = {}
        for review in reviews:
            if not isinstance(review, dict):
                continue
            render_id = review.get("render_id")
            if isinstance(render_id, str) and render_id:
                by_id[render_id] = review
        return by_id

    async def _build_final_layout_review_message(self, final_text: str) -> dict[str, Any] | None:
        if not self.use_images:
            return None
        review_artifact = await self._save_final_layout_review_topdown()
        if not isinstance(review_artifact, dict) or review_artifact.get("status") != "success":
            self.experiment.write_action(
                "final_layout_review_skipped",
                {
                    "turn": self._current_turn,
                    "reason": review_artifact.get("error") if isinstance(review_artifact, dict) else "no review artifact",
                },
            )
            return None
        image_path = review_artifact.get("path")
        if not isinstance(image_path, str) or not image_path:
            return None
        return {
            "role": "user",
            "_layout_agent_image_batch": "latest",
            "content": [
                {
                    "type": "input_text",
                    "text": (
                        "You indicated that the run is ready to finish. Inspect this final layout top-down render "
                        "before the run is closed.\n\n"
                        "Answer whether you are confident this layout is correct. If you are not confident, call "
                        "`record_wall_evidence` to update wall_candidates.json, and use any render/evidence tools needed "
                        "to resolve the issue. If you are confident, reply with a concise final confirmation and "
                        "do not call tools.\n\n"
                        f"Your previous final answer was:\n{final_text}"
                    ),
                },
                {
                    "type": "input_image",
                    "image_path": image_path,
                    "detail": "high",
                },
            ],
        }

    async def _postprocess_tool_result(
        self,
        name: str,
        args: dict[str, Any],
        result: ToolResult,
    ) -> ToolResult:
        if result.is_success():
            metadata = result.output if isinstance(result.output, dict) else {}
            if name in CANDIDATE_CHECKPOINT_TOOLS:
                self._candidate_tool_results[name] = copy.deepcopy(metadata)
                self._candidate_tool_args[name] = copy.deepcopy(args)
            if name == "record_wall_evidence":
                self._record_topology_wall_decision(args)
                self._warn_on_high_confidence_prior_edit(args, result)
                self._attach_layout_audit(result)
            for path in _extract_artifact_paths(result.output):
                if path.exists() and _is_relative_to(path, self.experiment.root):
                    self.experiment.add_artifact(kind=name, path=path, metadata=metadata)
        return result

    async def _save_final_layout_artifacts(self, *, require_resolved: bool = True) -> dict[str, Any]:
        candidates_path = self.experiment.workspace_root / "wall_candidates.json"
        final_layout = build_final_layout_from_wall_candidates(
            candidates_path,
            require_resolved=require_resolved,
        )
        if final_layout.get("status") != "success":
            return final_layout
        final_layout = self._apply_layout_postprocess(candidates_path, final_layout, require_resolved)
        walls_artifact = self._save_final_walls_json(final_layout)
        topdown_artifact = await self._save_layout_topdown(final_layout["wall_overlays"], kind="final_topdown")
        status = "success"
        if not isinstance(topdown_artifact, dict) or topdown_artifact.get("status") != "success":
            status = "partial"
        return {
            "status": status,
            "topdown": topdown_artifact,
            "walls_json": walls_artifact,
        }

    async def _save_current_accepted_topdown(self, *, kind: str) -> dict[str, Any]:
        accepted_layout = build_final_layout_from_wall_candidates(
            self.experiment.workspace_root / "wall_candidates.json",
            require_resolved=False,
        )
        if accepted_layout.get("status") != "success":
            return accepted_layout
        artifact = await self._save_layout_topdown(accepted_layout["wall_overlays"], kind=kind)
        if not isinstance(artifact, dict):
            return {"status": "skipped", "error": "mesh path is unavailable"}
        return artifact

    async def _save_final_layout_review_topdown(self) -> dict[str, Any]:
        final_layout = build_final_layout_from_wall_candidates(self.experiment.workspace_root / "wall_candidates.json")
        if final_layout.get("status") != "success":
            return final_layout
        artifact = await self._save_layout_topdown(final_layout["wall_overlays"], kind="final_review_topdown")
        if not isinstance(artifact, dict):
            return {"status": "skipped", "error": "mesh path is unavailable"}
        return artifact

    def _apply_layout_postprocess(
        self,
        candidates_path: Path,
        final_layout: dict[str, Any],
        require_resolved: bool,
    ) -> dict[str, Any]:
        """Straighten near-axis walls and close corner gaps, then rebuild the layout."""
        from layout_postprocess import RAW_BACKUP_NAME
        from layout_postprocess import apply_to_run as apply_layout_postprocess

        report = apply_layout_postprocess(self.experiment.workspace_root, self.experiment.artifacts_dir)
        if report.get("changed"):
            rebuilt = build_final_layout_from_wall_candidates(
                candidates_path,
                require_resolved=require_resolved,
            )
            if rebuilt.get("status") == "success":
                final_layout = rebuilt
            else:   # keep the pre-postprocess layout rather than failing the finish
                backup = candidates_path.with_name(RAW_BACKUP_NAME)
                if backup.is_file():
                    shutil.copy2(backup, candidates_path)
                report = {**report, "status": "reverted", "reason": rebuilt.get("error")}
        self.experiment.write_action("layout_postprocess", report)
        final_layout = {**final_layout, "postprocess": report}
        return final_layout

    def _save_final_walls_json(self, validation: dict[str, Any]) -> dict[str, Any]:
        artifact_path = self._artifact_path("final_walls", suffix=".json")
        payload = {
            "layout_name": validation.get("layout_name"),
            "wall_count": validation.get("wall_count"),
            "walls": validation.get("wall_overlays", []),
            "postprocess": validation.get("postprocess"),
        }
        artifact_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        self.experiment.add_artifact(kind="final_walls", path=artifact_path)
        return {"status": "success", "path": str(artifact_path)}

    async def _save_layout_topdown(
        self,
        wall_overlays: list[dict[str, Any]],
        *,
        kind: str,
    ) -> dict[str, Any] | None:
        if not self.mesh_path_exists():
            return None
        artifact_path = self._artifact_path(kind, suffix=".png")
        try:
            from tools.render_topdown_view import RenderTopdownViewTool

            invocation = await RenderTopdownViewTool().build(
                {
                    "mesh_path": str(self.experiment.mesh_path),
                    "output_path": str(artifact_path),
                    "wall_overlays": wall_overlays,
                    "grid": True,
                }
            )
            render_result = await invocation.execute()
            if not render_result.is_success():
                return {"status": "error", "error": render_result.error}
            metadata = render_result.output if isinstance(render_result.output, dict) else {}
            self.experiment.add_artifact(kind=kind, path=artifact_path, metadata=metadata)
            return {"status": "success", "path": str(artifact_path), "metadata": metadata}
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    def mesh_path_exists(self) -> bool:
        return self.experiment.mesh_path.exists()

    def _artifact_path(self, stem: str, *, suffix: str) -> Path:
        safe_stem = _safe_filename_stem(stem)
        return self.experiment.artifacts_dir / (
            f"turn_{self._current_turn:02d}_{safe_stem}_{len(self.experiment.artifacts):04d}{suffix}"
        )

    def _normalize_tool_args(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        normalized = dict(args)
        scene_path_tool_args = {
            "inspect_mesh": "path",
            "render_topdown_view": "mesh_path",
            "render_region_topdown": "mesh_path",
            "render_room_segmentation": "mesh_path",
            "check_object_bboxes": "mesh_path",
            "render_room_view": "mesh_path",
            "find_axis_aligned_wall_candidates": "mesh_path",
            "find_diagonal_wall_candidates": "mesh_path",
            "render_wall_density_map": "mesh_path",
            "score_wall_support": "mesh_path",
            "find_potential_wall": "mesh_path",
        }
        scene_arg = scene_path_tool_args.get(name)
        if scene_arg is not None:
            normalized[scene_arg] = str(self.experiment.mesh_path)
        if name in {"render_room_segmentation", "check_object_bboxes"}:
            normalized["predictions_path"] = str(self.experiment.predictions_path)
        if name == "record_wall_evidence":
            normalized["current_turn"] = self._current_turn

        render_output_args = {
            "render_topdown_view": {"output_path": ".png"},
            "render_region_topdown": {"output_path": ".png"},
            "render_room_segmentation": {"output_path": ".png"},
            "check_object_bboxes": {"output_path": ".png"},
            "render_room_view": {"output_path": ".png"},
            "render_wall_density_map": {"output_path": ".png"},
            "find_axis_aligned_wall_candidates": {"image_path": ".png", "output_path": ".json"},
            "find_diagonal_wall_candidates": {"image_path": ".png", "output_path": ".json"},
            "find_potential_wall": {"image_path": ".png", "output_path": ".json"},
        }
        path_args = render_output_args.get(name)
        if path_args is None:
            return normalized
        candidate_tools_with_images = {
            "find_axis_aligned_wall_candidates",
            "find_diagonal_wall_candidates",
            "find_potential_wall",
        }
        if name == "find_axis_aligned_wall_candidates" and "output_modality" not in normalized:
            normalized["output_modality"] = "all"
        if name in candidate_tools_with_images and normalized.get("output_modality") in {"image", "all"}:
            pass
        elif name in candidate_tools_with_images and any(arg in normalized for arg in path_args):
            normalized["output_modality"] = "all"
        for arg_name, suffix in path_args.items():
            if name in candidate_tools_with_images and arg_name == "image_path":
                if normalized.get("output_modality") not in {"image", "all"}:
                    continue
            normalized[arg_name] = str(self._artifact_path(f"{name}_{arg_name}", suffix=suffix))
        return normalized


async def _execute_registered_tool(
    registry: ToolRegistry,
    name: str,
    args: dict[str, Any],
    tool_call_id: str,
) -> ToolResult:
    try:
        invocation = await registry.build_invocation(name, args)
        if invocation is None:
            return ToolResult(error=f"Unknown tool: {name}", tool_call_id=tool_call_id)
        result = await invocation.execute()
        result.tool_call_id = tool_call_id
        return result
    except Exception as exc:
        return ToolResult(error=_format_tool_exception(name, args, exc), tool_call_id=tool_call_id)


def _parse_tool_call(tool_call: dict[str, Any]) -> tuple[str, dict[str, Any], str | None]:
    function = tool_call.get("function") if isinstance(tool_call, dict) else None
    if not isinstance(function, dict):
        return "", {}, "Tool call is missing a function payload."
    name = str(function.get("name") or "")
    raw_args = function.get("arguments") or "{}"
    if isinstance(raw_args, dict):
        args = raw_args
    else:
        try:
            args = json.loads(str(raw_args))
        except json.JSONDecodeError as exc:
            return name, {}, f"Invalid JSON in tool arguments: {exc}"
    if not isinstance(args, dict):
        return name, {}, "Tool arguments must be a JSON object."
    return name, args, None


def _format_tool_exception(name: str, args: dict[str, Any], exc: Exception) -> str:
    try:
        import importlib

        ValidationError = getattr(importlib.import_module("pydantic"), "ValidationError")
    except Exception:  # pragma: no cover
        ValidationError = ()  # type: ignore

    if isinstance(exc, ValidationError):
        details: list[str] = []
        for error in exc.errors():
            loc = ".".join(str(part) for part in error.get("loc", [])) or "<root>"
            message = str(error.get("msg", "invalid value"))
            details.append(f"{loc}: {message}")
        detail_text = "; ".join(details) if details else str(exc)
        return (
            f"Invalid arguments for `{name}`: {detail_text}. "
            f"Received arguments: {json.dumps(args, ensure_ascii=False)}. "
            "Check the tool documentation for required and optional arguments, then retry with corrected JSON."
        )
    return (
        f"Tool `{name}` failed before execution: {exc}. "
        "Check the tool documentation, fix the arguments, and retry."
    )


def _tool_call_name(tool_call: dict[str, Any]) -> str:
    function = tool_call.get("function") if isinstance(tool_call, dict) else None
    if isinstance(function, dict) and isinstance(function.get("name"), str):
        return function["name"]
    return ""


def _filter_tool_schemas_for_names(tools: list[dict[str, Any]], names: set[str]) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for tool in tools:
        function = tool.get("function") if isinstance(tool.get("function"), dict) else None
        name = function.get("name") if isinstance(function, dict) else None
        if isinstance(name, str) and name in names:
            filtered.append(tool)
    return filtered


def _blocked_max_turns_final_tool_message(tool_call: dict[str, Any]) -> dict[str, Any]:
    tool_call_id = str(tool_call.get("id") or f"call_{uuid.uuid4().hex}")
    name = _tool_call_name(tool_call) or "unknown"
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "name": name,
        "content": json.dumps(
            {
                "error": (
                    "The max-turn final decision step only allows `record_wall_evidence`. "
                    "No exploratory tools can run after the normal turn budget is exhausted."
                )
            },
            ensure_ascii=False,
        ),
    }


def _blocked_diagonal_candidate_tool_message(tool_call: dict[str, Any]) -> dict[str, Any]:
    tool_call_id = str(tool_call.get("id") or f"call_{uuid.uuid4().hex}")
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "name": "find_diagonal_wall_candidates",
        "content": json.dumps(
            {
                "error": (
                    "Do not call find_axis_aligned_wall_candidates and find_diagonal_wall_candidates "
                    "in the same assistant turn. The axis-aligned candidate output was returned for "
                    "this turn; if diagonal candidates are still useful, call find_diagonal_wall_candidates "
                    "in the next iteration after reviewing and recording the axis-aligned evidence."
                )
            },
            ensure_ascii=False,
        ),
    }


def _blocked_render_room_view_batch_message(tool_call: dict[str, Any]) -> dict[str, Any]:
    tool_call_id = str(tool_call.get("id") or f"call_{uuid.uuid4().hex}")
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "name": "render_room_view",
        "content": json.dumps(
            {
                "error": (
                    f"Only {MAX_RENDER_ROOM_VIEW_CALLS_PER_TURN} render_room_view calls are allowed per assistant turn. "
                    "Review the room-view images already returned in this turn, record evidence for any answered "
                    "questions, then request additional room views in the next turn if needed."
                )
            },
            ensure_ascii=False,
        ),
    }


def build_final_layout_from_wall_candidates(candidates_path: Path, *, require_resolved: bool = True) -> dict[str, Any]:
    if not candidates_path.exists():
        return {"status": "error", "error": "wall_candidates.json is missing in the experiment workspace."}
    try:
        payload = json.loads(candidates_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {"status": "error", "error": f"wall_candidates.json is invalid JSON: {exc}"}
    except OSError as exc:
        return {"status": "error", "error": f"Could not read wall_candidates.json: {exc}"}
    if not isinstance(payload, dict):
        return {"status": "error", "error": "wall_candidates.json must contain a JSON object."}
    walls = payload.get("walls")
    if not isinstance(walls, list):
        return {"status": "error", "error": "wall_candidates.json field 'walls' must be a list."}

    unresolved: list[str] = []
    invalid: list[str] = []
    accepted_overlays: list[dict[str, Any]] = []
    for index, item in enumerate(walls):
        if not isinstance(item, dict):
            invalid.append(f"wall at index {index} is not an object")
            continue
        wall_id = str(item.get("wall_id") or f"wall_{index}")
        status = item.get("status")
        if status in {"candidate", "need_check"}:
            unresolved.append(wall_id)
            continue
        if status == "rejected":
            continue
        if status != "accepted":
            invalid.append(f"{wall_id}: unknown status {status!r}")
            continue
        try:
            accepted_overlays.append(_accepted_candidate_to_overlay(item, index=index))
        except ValueError as exc:
            invalid.append(f"{wall_id}: {exc}")

    if unresolved and require_resolved:
        return {
            "status": "error",
            "error": "wall_candidates.json has unresolved walls; accept or reject every candidate before finishing.",
            "unresolved_walls": unresolved,
        }
    if invalid:
        return {
            "status": "error",
            "error": "wall_candidates.json has invalid accepted wall records.",
            "invalid_walls": invalid,
        }
    if not accepted_overlays:
        return {"status": "skipped", "error": "wall_candidates.json has no accepted walls."}

    try:
        from tools.wall_overlays import validate_wall_overlays

        validate_wall_overlays(accepted_overlays)
    except Exception as exc:
        return {"status": "error", "error": f"accepted wall overlay validation failed: {exc}"}
    return {
        "status": "success",
        "layout_name": "accepted_wall_candidates",
        "wall_count": len(accepted_overlays),
        "wall_overlays": accepted_overlays,
        "unresolved_walls": unresolved,
    }


def _accepted_candidate_to_overlay(candidate: dict[str, Any], *, index: int) -> dict[str, Any]:
    wall_id = str(candidate.get("wall_id") or f"wall_{index}")
    best_estimate = candidate.get("best_estimate")
    if not isinstance(best_estimate, dict):
        raise ValueError("accepted wall must include best_estimate object")
    left, right = _best_estimate_endpoints(best_estimate)
    z_min = _required_float(best_estimate, "z_min")
    z_max = _required_float(best_estimate, "z_max")
    overlay: dict[str, Any] = {
        "id": wall_id,
        "left": left,
        "right": right,
        "z_min": z_min,
        "z_max": z_max,
        "label": str(best_estimate.get("label") or candidate.get("label") or wall_id),
    }
    for key in ("thickness", "face_opacity", "top_face_opacity", "edge_radius"):
        if key in best_estimate:
            overlay[key] = _required_float(best_estimate, key)
    color = best_estimate.get("color")
    if color is not None:
        if not isinstance(color, str):
            raise ValueError("best_estimate.color must be a string")
        overlay["color"] = color
    return overlay


def _read_wall_memory(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return {"walls": []}
    return payload if isinstance(payload, dict) else {"walls": []}


def _wall_memory_has_geometry(memory: dict[str, Any]) -> bool:
    overlays = _wall_memory_overlays(memory)
    if len(overlays) < 3:
        return False
    points = [point for overlay in overlays for point in (overlay["left"], overlay["right"])]
    x_extent = max(point[0] for point in points) - min(point[0] for point in points)
    y_extent = max(point[1] for point in points) - min(point[1] for point in points)
    return x_extent >= 0.5 and y_extent >= 0.5


def _wall_memory_overlays(memory: dict[str, Any]) -> list[dict[str, Any]]:
    overlays: list[dict[str, Any]] = []
    walls = memory.get("walls")
    if not isinstance(walls, list):
        return overlays
    for index, wall in enumerate(walls):
        if not isinstance(wall, dict) or wall.get("status") == "rejected":
            continue
        try:
            overlays.append(_candidate_to_overlay(wall, index=index))
        except ValueError:
            continue
    return overlays


def _candidate_to_overlay(candidate: dict[str, Any], *, index: int) -> dict[str, Any]:
    wall_id = str(candidate.get("wall_id") or f"wall_{index}")
    estimate = candidate.get("best_estimate")
    if not isinstance(estimate, dict):
        raise ValueError("wall candidate has no best_estimate")
    left, right = _best_estimate_endpoints(estimate)
    return {
        "id": wall_id,
        "label": str(estimate.get("label") or candidate.get("label") or wall_id),
        "left": left,
        "right": right,
        "z_min": float(estimate.get("z_min", 0.0)),
        "z_max": float(estimate.get("z_max", 2.2)),
    }


def _format_candidate_checkpoint_message(
    proposals: list[dict[str, Any]],
    *,
    required_views: int,
) -> str:
    compact = []
    for proposal in proposals:
        compact.append(
            {
                "proposal_id": proposal.get("proposal_id"),
                "priority": proposal.get("priority"),
                "type": proposal.get("type"),
                "investigation_kind": proposal.get("investigation_kind"),
                "anchors": proposal.get("anchors"),
                "current_path": proposal.get("current_path"),
                "proposed_path": proposal.get("proposed_path"),
                "affected_wall_ids": proposal.get("affected_wall_ids"),
                "evidence_sources": proposal.get("evidence_sources"),
                "endpoints_are_approximate": proposal.get("endpoints_are_approximate"),
                "endpoint_uncertainty_m": proposal.get("endpoint_uncertainty_m"),
                "topology_reason": proposal.get("topology_reason"),
                "verification_request": proposal.get("verification_request"),
            }
        )
    return (
        "Topology candidate checkpoint (one-time, generated before broad wall verification).\n\n"
        "The attached top-down view shows the current layout in gray/red and proposed connected "
        "boundary paths or rough investigation segments in cyan. These are hypotheses, not "
        "accepted walls. Candidate lengths and both endpoints are approximate investigation bounds, "
        "not proposed final geometry. They may be substantially too long or too short. You can and "
        "should shorten, extend, or reposition them to the supported subsegment instead of rejecting "
        "a strong candidate because one rough tail crosses open space or furniture. They were promoted "
        "because several independent tools agree and they are not already represented in "
        "wall_candidates.json.\n\n"
        f"{json.dumps(compact, indent=2, ensure_ascii=False)}\n\n"
        "Required next action:\n"
        f"1. Investigate each proposed/candidate region, using {required_views} "
        "render_room_view calls from distinct camera positions.\n"
        "2. In each call include every listed candidate segment together in wall_overlays; also "
        "include the affected current walls when useful. For a single strong segment, inspect both "
        "ends for a missing perpendicular return. Ask which boundary path matches the room, how "
        "the endpoints should move, and which current walls are too long/short. Judge the supported "
        "portion separately from overextended tails.\n"
        "   A segment with role `weak_return_hint` is deliberately below the standalone evidence "
        "threshold: use it only to choose where to inspect for a short return, and freely move or "
        "reject it after the regional views.\n"
        "3. Use topology_analysis and endpoints_analysis from the independent reviewer, but keep the "
        "checkpoint/global top-down footprint as room-level evidence. Plan topology and short returns "
        "can be clearer from above than in an occluded room view. An unclear/occluded room view, or a "
        "negative review with can_rule_out_perimeter_wall=false, is not rejection evidence and does "
        "not complete the review. If the "
        "proposal is correct, trim/split affected current walls and add the full proposed path. "
        "If it is wrong, retain the current path and record the negative regional evidence.\n"
        "4. Keep affected walls need_check until the regional review is complete. Acceptance of "
        "only those walls is temporarily blocked; unrelated walls may continue normally.\n"
        "5. How to clear a topology block: render the `primary` candidate segment (you may shorten, "
        "extend, or move it; pass proposal_id/segment_id on overlays when possible) from two "
        "distinct cameras. Secondary hint segments do not have to be in the same batch. A review "
        "counts as decisive from its topology_assessment and confidence, not from how you phrased "
        "the question, so rephrasing the same question will "
        "not change the outcome. After two decisive regional reviews, call record_wall_evidence on "
        "the affected current walls to accept, trim, replace, or keep them. Recording a rejected "
        "wall whose wall_id equals the proposal_id does not clear the block. If two rounds of room "
        "views stay unclear, stop searching for cameras and inspect the same region with "
        "render_region_topdown or render_topdown_view; the block also "
        f"lifts on its own {TOPOLOGY_BLOCK_MAX_TURNS} turns after this checkpoint, so do not spend "
        "the remaining budget on it. The checkpoint shows only walls the "
        "tools already found; you may add, move, or resize walls of any local shape."
    )


def _topology_region_review_summary(
    review: Any,
    *,
    position: list[float],
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "position_xy": position,
        "decision": "unclear",
    }
    if not isinstance(review, dict):
        summary["reason"] = "independent_review_missing"
        return summary

    topology = review.get("topology_analysis")
    topology = topology if isinstance(topology, dict) else {}
    assessment = str(topology.get("assessment") or "unclear")
    answer = str(review.get("answer") or "unclear")
    recommendation = str(review.get("recommendation") or "needs_another_view")
    scan_issue = str(review.get("scan_issue") or "other")
    visible_issue = str(review.get("visible_issue") or "other")
    confidence_value = review.get("confidence")
    confidence = (
        float(confidence_value)
        if isinstance(confidence_value, int | float) and not isinstance(confidence_value, bool)
        else 0.0
    )
    can_rule_out = review.get("can_rule_out_perimeter_wall") is True

    summary.update(
        {
            "render_id": review.get("render_id"),
            "answer": answer,
            "confidence": confidence,
            "recommendation": recommendation,
            "scan_issue": scan_issue,
            "visible_issue": visible_issue,
            "can_rule_out_perimeter_wall": can_rule_out,
            "topology_assessment": assessment,
            "region_change_recommended": topology.get("region_change_recommended"),
        }
    )

    # `answer` and `recommendation` are relative to the agent's own free-text question, so a
    # reviewer that agrees with the current path answers "yes" or "no" depending only on how
    # the question was phrased. Decide on the topology fields, which are question-independent.
    blocking_visibility = _review_has_blocking_visibility(scan_issue, visible_issue)
    if blocking_visibility or confidence < 0.5:
        summary["reason"] = "review_is_unclear_occluded_or_not_decisive"
    elif (
        assessment == "supports_proposed_path"
        and topology.get("region_change_recommended") is True
    ):
        summary["decision"] = "supports_proposed_path"
        summary["reason"] = "clear_positive_topology_evidence"
    # `can_rule_out_perimeter_wall` says the image proves no perimeter wall is there, which is what
    # dropping a wall needs. Keeping the current path needs the opposite evidence, so requiring the
    # flag here made this verdict unreachable on scans whose wall tops are cut off.
    elif assessment == "supports_current_path":
        summary["decision"] = "supports_current_path"
        summary["reason"] = "clear_topology_evidence_for_current_path"
    else:
        summary["reason"] = "review_is_unclear_occluded_or_not_decisive"
    return summary


BLOCKING_ROOM_VIEW_ISSUES = {
    "occluded",
    "cut_off",
    "too_close",
    "too_far",
    "bad_angle",
    "distorted",
}


def _review_has_blocking_visibility(scan_issue: str, visible_issue: str) -> bool:
    return scan_issue in BLOCKING_ROOM_VIEW_ISSUES or visible_issue in BLOCKING_ROOM_VIEW_ISSUES


def _room_view_covers_topology_proposal(
    overlays: list[dict[str, Any]],
    proposal: dict[str, Any],
) -> bool:
    proposed_path = proposal.get("proposed_path")
    segments = proposed_path.get("segments") if isinstance(proposed_path, dict) else None
    if not isinstance(segments, list) or not segments:
        return False
    usable = [
        segment
        for segment in segments
        if isinstance(segment, dict) and isinstance(segment.get("endpoints"), list)
    ]
    if not usable:
        return False
    # Only the primary line has to be in view. Secondary hints such as `weak_return_hint`
    # are short, low-scoring guesses whose endpoints are often wrong, so demanding them in
    # the same overlay batch made the block unclearable in practice.
    required = [
        segment
        for segment in usable
        if str(segment.get("role") or segment.get("segment_id") or "") == "primary"
    ] or usable
    return all(
        any(
            _overlay_matches_segment(
                overlay,
                segment["endpoints"],
                proposal=proposal,
                segment=segment,
            )
            for overlay in overlays
            if isinstance(overlay, dict)
        )
        for segment in required
    )


def _overlay_matches_segment(
    overlay: dict[str, Any],
    endpoints: list[list[float]],
    *,
    proposal: dict[str, Any] | None = None,
    segment: dict[str, Any] | None = None,
    tolerance: float = 0.35,
) -> bool:
    if proposal is not None:
        overlay_proposal = overlay.get("proposal_id")
        proposal_id = proposal.get("proposal_id")
        if (
            overlay_proposal is not None
            and proposal_id is not None
            and str(overlay_proposal) != str(proposal_id)
        ):
            return False
        overlay_segment = overlay.get("segment_id") or overlay.get("role")
        segment_id = None
        if isinstance(segment, dict):
            segment_id = segment.get("segment_id") or segment.get("role")
        if (
            overlay_segment is not None
            and segment_id is not None
            and str(overlay_segment) != str(segment_id)
        ):
            return False
    return _overlay_same_line(overlay, endpoints, line_tolerance=tolerance)


def _overlay_same_line(
    overlay: dict[str, Any],
    endpoints: list[list[float]],
    *,
    line_tolerance: float = 0.35,
    interval_expand: float = 0.6,
) -> bool:
    left, right = overlay.get("left"), overlay.get("right")
    if not (
        isinstance(left, list)
        and isinstance(right, list)
        and len(left) == 2
        and len(right) == 2
        and isinstance(endpoints, list)
        and len(endpoints) == 2
    ):
        return False
    try:
        overlay_a = [float(left[0]), float(left[1])]
        overlay_b = [float(right[0]), float(right[1])]
        segment_a = [float(endpoints[0][0]), float(endpoints[0][1])]
        segment_b = [float(endpoints[1][0]), float(endpoints[1][1])]
    except (TypeError, ValueError, IndexError):
        return False
    direction = [segment_b[0] - segment_a[0], segment_b[1] - segment_a[1]]
    length = math.hypot(direction[0], direction[1])
    if length <= 1e-6:
        return False
    unit = [direction[0] / length, direction[1] / length]

    def _perp(point: list[float]) -> float:
        rel_x = point[0] - segment_a[0]
        rel_y = point[1] - segment_a[1]
        return abs(rel_x * unit[1] - rel_y * unit[0])

    if _perp(overlay_a) > line_tolerance or _perp(overlay_b) > line_tolerance:
        return False

    def _proj(point: list[float]) -> float:
        return (point[0] - segment_a[0]) * unit[0] + (point[1] - segment_a[1]) * unit[1]

    overlay_lo, overlay_hi = sorted((_proj(overlay_a), _proj(overlay_b)))
    return overlay_hi >= -interval_expand and overlay_lo <= length + interval_expand


def _best_estimate_endpoints(best_estimate: dict[str, Any]) -> tuple[list[float], list[float]]:
    if "endpoints" in best_estimate:
        endpoints = best_estimate["endpoints"]
        if not isinstance(endpoints, list) or len(endpoints) != 2:
            raise ValueError("best_estimate.endpoints must be a two-point list")
        return _xy_point(endpoints[0], "best_estimate.endpoints[0]"), _xy_point(
            endpoints[1],
            "best_estimate.endpoints[1]",
        )
    if "left" in best_estimate and "right" in best_estimate:
        return _xy_point(best_estimate["left"], "best_estimate.left"), _xy_point(
            best_estimate["right"],
            "best_estimate.right",
        )
    raise ValueError("accepted wall best_estimate must include endpoints or left/right")


def _xy_point(value: Any, field_name: str) -> list[float]:
    if not isinstance(value, list | tuple) or len(value) != 2:
        raise ValueError(f"{field_name} must be [x, y]")
    return [_float_value(value[0], f"{field_name}[0]"), _float_value(value[1], f"{field_name}[1]")]


def _required_float(source: dict[str, Any], key: str) -> float:
    if key not in source:
        raise ValueError(f"best_estimate.{key} is required")
    return _float_value(source[key], f"best_estimate.{key}")


def _float_value(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{field_name} must be a number")
    return float(value)


def _build_assistant_message(response: dict[str, Any]) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": response.get("content") or None}
    tool_calls = response.get("tool_calls")
    if tool_calls:
        message["tool_calls"] = tool_calls
    extra_content = response.get("extra_content")
    if isinstance(extra_content, dict):
        message["extra_content"] = extra_content
    return message


def _extract_image_path_from_tool_message(tool_message: dict[str, Any]) -> Path | None:
    result = _extract_tool_result(tool_message)
    if not isinstance(result, dict):
        return None
    candidates: list[Any] = [
        result.get("output_path"),
        result.get("path"),
    ]
    image = result.get("image")
    if isinstance(image, dict):
        candidates.extend([image.get("path"), image.get("output_path")])
    artifact = result.get("layout_artifact")
    if isinstance(artifact, dict):
        candidates.append(artifact.get("path"))
    for candidate in candidates:
        if not isinstance(candidate, str) or not candidate:
            continue
        path = Path(candidate).expanduser().resolve()
        if path.exists() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            return path
    return None


def _extract_tool_result(tool_message: dict[str, Any]) -> Any:
    try:
        payload = json.loads(str(tool_message.get("content") or "{}"))
    except json.JSONDecodeError:
        return None
    return payload.get("result") if isinstance(payload, dict) else None


def _attach_independent_review(tool_message: dict[str, Any], review: dict[str, Any]) -> dict[str, Any]:
    try:
        payload = json.loads(str(tool_message.get("content") or "{}"))
    except json.JSONDecodeError:
        return tool_message
    result = payload.get("result") if isinstance(payload, dict) else None
    if not isinstance(result, dict):
        return tool_message
    result["independent_review"] = _compact_room_view_review(review)
    updated = dict(tool_message)
    updated["content"] = json.dumps(payload, ensure_ascii=False)
    return updated


def _compact_room_view_review(review: dict[str, Any]) -> dict[str, Any]:
    compact = _pick(
        review,
        [
            "render_id",
            "answer",
            "confidence",
            "overlay_alignment",
            "visible_surface_type",
            "visible_height",
            "scan_issue",
            "can_rule_out_perimeter_wall",
            "boundary_evidence",
            "clutter_evidence",
            "visible_issue",
            "recommendation",
            "endpoints_need_change",
            "endpoint_change_summary",
            "endpoints_analysis",
            "topology_analysis",
            "camera_adjustment",
            "notes",
        ],
    )
    compact["camera_adjustment"] = _normalize_camera_adjustment(compact)
    return compact


def _normalize_camera_adjustment(review: dict[str, Any]) -> dict[str, Any] | None:
    recommendation = str(review.get("recommendation") or "")
    answer = str(review.get("answer") or "")
    if recommendation in {"accept_evidence", "reject_evidence"} and answer in {"yes", "no"}:
        return {
            "needed": False,
            "suggested_position_xy": None,
            "suggested_look_at_xy": None,
            "suggested_reason": None,
        }
    adjustment = review.get("camera_adjustment")
    return adjustment if isinstance(adjustment, dict) else None


def _unavailable_room_view_review(render_id: str) -> dict[str, Any]:
    return {
        "render_id": render_id,
        "answer": "unclear",
        "confidence": 0.0,
        "overlay_alignment": "unclear",
        "visible_surface_type": "unknown",
        "visible_height": "unknown",
        "scan_issue": "other",
        "can_rule_out_perimeter_wall": False,
        "boundary_evidence": "Independent visual review was unavailable.",
        "clutter_evidence": "Independent visual review was unavailable.",
        "visible_issue": "other",
        "recommendation": "needs_another_view",
        "endpoints_need_change": None,
        "endpoint_change_summary": "Endpoint visibility could not be reviewed.",
        "endpoints_analysis": [],
        "topology_analysis": {
            "assessment": "unclear",
            "connections": "Independent visual review was unavailable.",
            "region_change_recommended": None,
            "recommended_change": None,
        },
        "camera_adjustment": {
            "needed": True,
            "suggested_position_xy": None,
            "suggested_look_at_xy": None,
            "suggested_reason": "Independent visual review was unavailable; choose a clearer camera from the minimap.",
        },
        "notes": "Do not accept or reject this wall from this render; request another view if the question still matters.",
    }


def _parse_reviewer_json(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return {"reviews": [], "raw_text": text, "error": "reviewer did not return valid JSON"}
    return payload if isinstance(payload, dict) else {"reviews": [], "raw_text": text, "error": "reviewer JSON was not an object"}


def _format_request_text(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for message in messages:
        role = str(message.get("role") or "unknown")
        content = _message_content_to_text(message.get("content"))
        if role == "assistant":
            tool_calls = message.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                parts.append(
                    "[assistant tool_calls]\n"
                    + json.dumps(_simplify_tool_calls(tool_calls), ensure_ascii=False)
                )
        if role == "tool":
            name = message.get("name") or "unknown_tool"
            tool_call_id = message.get("tool_call_id") or "unknown_call"
            if content:
                parts.append(f"[tool: {name} {tool_call_id}]\n{content}")
            continue
        if content:
            parts.append(f"[{role}]\n{content}")
    return "\n\n".join(parts)


def _message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    fragments: list[str] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        part_type = part.get("type")
        if part_type in {"input_text", "text"} and isinstance(part.get("text"), str):
            fragments.append(part["text"])
        elif part_type == "input_image":
            detail = part.get("detail")
            fragments.append(f"[image: detail={detail}]")
    return "\n".join(fragments)


def _drop_latest_batch_image_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [message for message in messages if message.get("_layout_agent_image_batch") != "latest"]


def _simplify_tool_calls(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_simplify_tool_call(tool_call) for tool_call in tool_calls]


def _simplify_tool_call(tool_call: dict[str, Any]) -> dict[str, Any]:
    function = tool_call.get("function") if isinstance(tool_call.get("function"), dict) else {}
    raw_arguments = function.get("arguments") or "{}"
    try:
        arguments: Any = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
    except json.JSONDecodeError:
        arguments = raw_arguments
    return {
        "id": tool_call.get("id"),
        "name": function.get("name") or tool_call.get("name"),
        "arguments": arguments,
    }


def _compact_tool_message(tool_message: dict[str, Any], tool_name: str | None = None) -> dict[str, Any]:
    try:
        payload = json.loads(str(tool_message.get("content") or "{}"))
    except json.JSONDecodeError:
        return {"text": str(tool_message.get("content") or "")}
    error = payload.get("error") if isinstance(payload, dict) else None
    result = payload.get("result") if isinstance(payload, dict) else None
    compact: dict[str, Any] = {}
    if error:
        compact["error"] = error
    else:
        compact["text"] = _compact_result_text(result, tool_name=tool_name)
    artifacts = [str(path) for path in _extract_artifact_paths(result)]
    if artifacts:
        compact["artifacts"] = artifacts
    return compact


def _agent_facing_tool_message(tool_message: dict[str, Any], tool_name: str | None = None) -> dict[str, Any]:
    compact = _compact_tool_message(tool_message, tool_name)
    payload: dict[str, Any] = {}
    if "error" in compact:
        payload["error"] = compact["error"]
    else:
        text = compact.get("text")
        try:
            payload["result"] = json.loads(text) if isinstance(text, str) else text
        except json.JSONDecodeError:
            payload["result"] = text
    return {
        "role": "tool",
        "tool_call_id": tool_message.get("tool_call_id"),
        "name": tool_message.get("name"),
        "content": json.dumps(payload, ensure_ascii=False),
    }


def _compact_usage(usage: Any) -> dict[str, Any] | None:
    if not isinstance(usage, dict):
        return None
    compact: dict[str, Any] = {}
    total_tokens = usage.get("total_tokens")
    cost = usage.get("cost")
    if isinstance(total_tokens, (int, float)):
        compact["total_tokens"] = int(total_tokens)
    if isinstance(cost, (int, float)):
        compact["cost"] = float(cost)
    return compact or None


def _extract_reasoning_text(extra_content: Any) -> str | None:
    if not isinstance(extra_content, dict):
        return None
    openrouter = extra_content.get("openrouter")
    if not isinstance(openrouter, dict):
        return None
    reasoning = openrouter.get("reasoning")
    return reasoning if isinstance(reasoning, str) and reasoning else None


def _compact_result_text(result: Any, *, tool_name: str | None = None) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        return json.dumps(_agent_relevant_tool_result(result, tool_name=tool_name), ensure_ascii=False)
    return json.dumps(_json_safe(result), ensure_ascii=False)


def _agent_relevant_tool_result(result: dict[str, Any], *, tool_name: str | None) -> dict[str, Any]:
    if tool_name == "inspect_mesh":
        return _pick(result, ["geometry_type", "vertex_count", "triangle_count", "bounds", "height_estimate", "coordinate_frame_note"])
    if tool_name == "render_topdown_view":
        return {
            "wall_overlays": _summarize_wall_overlays(result.get("wall_overlays")),
            "grid": result.get("grid"),
            "next_step": "This turn: call record_wall_evidence for every visible wall/protrusion/stub you can read from the grid. Do not wait until you are ready to accept. You may call it alongside other tools.",
        }
    if tool_name == "render_room_segmentation":
        segmentation = result.get("segmentation")
        return {
            "segmentation": (
                _pick(
                    segmentation,
                    [
                        "scene_id",
                        "coordinate_alignment",
                        "source",
                        "floor_rendered",
                        "wall_filtering",
                        "wall_color",
                        "wall_point_count",
                        "projected_wall_point_count",
                        "projected_object_point_count",
                        "objects",
                    ],
                )
                if isinstance(segmentation, dict)
                else segmentation
            ),
            "wall_overlays": _summarize_wall_overlays(result.get("wall_overlays")),
            "grid": result.get("grid"),
            "next_step": (
                "Use semantic walls and labeled objects as global hints, not structural proof. "
                "Compare disagreements with mesh candidates and room views. This turn: record any "
                "new or updated wall hypotheses with record_wall_evidence."
            ),
        }
    if tool_name == "check_object_bboxes":
        return {
            "object_bboxes": _remove_paths_and_heavy_fields(result.get("object_bboxes")),
            "wall_overlays": _summarize_wall_overlays(result.get("wall_overlays")),
            "grid": result.get("grid"),
            "next_step": (
                "Review any proposed wall that intersects an object bbox. Consider shifting or "
                "shortening it, or gather evidence that the object bbox is wrong or merely "
                "touches/occludes a real wall. Do not reject automatically. This turn: record the "
                "reviewed walls with record_wall_evidence."
            ),
        }
    if tool_name == "render_room_view":
        review = result.get("independent_review")
        return {
            "independent_review": review,
            "endpoints_need_change": (
                review.get("endpoints_need_change") if isinstance(review, dict) else None
            ),
            "endpoint_change_summary": (
                review.get("endpoint_change_summary") if isinstance(review, dict) else None
            ),
            "topology_change_recommended": (
                _nested_get(review, ["topology_analysis", "region_change_recommended"])
                if isinstance(review, dict)
                else None
            ),
            "topology_change_summary": (
                _nested_get(review, ["topology_analysis", "recommended_change"])
                if isinstance(review, dict)
                else None
            ),
            "camera_adjustment": (
                review.get("camera_adjustment") if isinstance(review, dict) else None
            ),
            "next_step": (
                "Use independent_review as the primary local visual assessment, including its explicit "
                "endpoints_need_change/endpoint_change_summary and topology_analysis. Review connected "
                "regions as paths rather than accepting each segment independently. Candidate lengths "
                "and endpoints are rough: keep and shorten a supported subsegment even when an "
                "overextended tail is wrong. For perimeter walls, treat `no` as rejection "
                "evidence only when can_rule_out_perimeter_wall is true and scan_issue/visible_issue do not indicate missing "
                "or unreliable geometry; otherwise keep the wall need_check and gather another view. "
                "If recommendation is needs_another_view, use camera_adjustment.suggested_position_xy "
                "and suggested_look_at_xy from the minimap instead of guessing a new pose. "
                "Recheck the global or regional top-down footprint when plan topology is clearer there. "
                "This turn: call record_wall_evidence for every wall this review confirms, trims, or still leaves need_check."
            ),
        }
    if tool_name == "render_region_topdown":
        return {
            "region": result.get("region"),
            "wall_overlays": _summarize_wall_overlays(result.get("wall_overlays")),
            "grid": result.get("grid"),
            "next_step": (
                "Read coordinates from the cropped grid. Use this local plan view to decide whether "
                "to keep, shift, shorten, or add walls in the region. This turn: record every local "
                "wall you can see, including protrusions and stubs, with record_wall_evidence."
            ),
        }
    if tool_name == "render_wall_density_map":
        return _pick(result, ["bounds", "bin_size", "grid_shape", "vertical_faces", "max_score", "total_score", "nonzero_cells", "z_filter", "grid"])
    if tool_name == "find_axis_aligned_wall_candidates":
        analysis = result.get("analysis") if isinstance(result.get("analysis"), dict) else result
        return {
            "vertical_faces": analysis.get("vertical_faces"),
            "parameters": _summarize_axis_candidate_parameters(analysis.get("parameters")),
            "xplanes_top": _remove_paths_and_heavy_fields(analysis.get("xplanes_top")),
            "yplanes_top": _remove_paths_and_heavy_fields(analysis.get("yplanes_top")),
            "next_step": "This turn: record selected distinct wall hypotheses with record_wall_evidence before relying on them. Write candidate/need_check now; you may call it alongside other tools.",
        }
    if tool_name == "find_diagonal_wall_candidates":
        analysis = result.get("analysis") if isinstance(result.get("analysis"), dict) else result
        return {
            "vertical_faces": analysis.get("vertical_faces"),
            "faces_after_known_wall_mask": analysis.get("faces_after_known_wall_mask"),
            "parameters": _remove_paths_and_heavy_fields(analysis.get("parameters")),
            "angle_peaks": _remove_paths_and_heavy_fields(analysis.get("angle_peaks")),
            "raw_candidate_count": analysis.get("raw_candidate_count"),
            "deduplicated_candidate_count": analysis.get("deduplicated_candidate_count"),
            "candidates": _remove_paths_and_heavy_fields(analysis.get("candidates")),
            "next_step": "Record selected diagonal candidates with record_wall_evidence before relying on them; you may call it alongside other tools.",
        }
    if tool_name == "score_wall_support":
        compacted = _pick(result, ["wall", "wall_length", "wall_height", "wall_area", "support_ratio", "note"])
        compacted["next_step"] = "This turn: call record_wall_evidence with the updated confidence/endpoints. You may call it alongside other tools."
        return compacted
    if tool_name == "find_potential_wall":
        return {
            "candidate_point": _remove_paths_and_heavy_fields(result.get("candidate_point")),
            "score": _nested_get(result, ["density_peak", "score"]),
            "dominant_normal_deg": result.get("dominant_normal_deg"),
            "normal_peak_strength": result.get("normal_peak_strength"),
            "wall_like_triangle_count": result.get("wall_like_triangle_count"),
            "approx_endpoints": result.get("approx_endpoints"),
            "approx_length": result.get("approx_length"),
            "endpoint_estimate_method": result.get("endpoint_estimate_method"),
            "ranked_candidates": _summarize_potential_wall_candidates(result.get("ranked_candidates")),
            "ignore_region_hint": _remove_paths_and_heavy_fields(result.get("ignore_region_hint")),
            "wall_coverage_distance": result.get("wall_coverage_distance"),
            "next_step": "This turn: choose useful ranked candidates and record them with record_wall_evidence, including dominant_normal_deg when present. Write candidate/need_check now; inspect plausible regions before rejection.",
        }
    if tool_name == "record_wall_evidence":
        return _pick(
            result,
            [
                "path",
                "turn",
                "wall_id",
                "created",
                "status",
                "confidence",
                "evidence_added",
                "evidence_count",
                "wall_count",
                "status_counts",
                "prior_check",
                "layout_audit",
            ],
        )
    return _remove_paths_and_heavy_fields(result)


def _pick(source: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    return {key: _remove_paths_and_heavy_fields(source[key]) for key in keys if key in source}


def _nested_get(source: dict[str, Any], keys: list[str]) -> Any:
    current: Any = source
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return _remove_paths_and_heavy_fields(current)


def _summarize_axis_candidate_parameters(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    summary = _pick(value, ["bin_size", "top_k"])
    z_filter = value.get("z_filter")
    if isinstance(z_filter, dict):
        summary["z_filter"] = _pick(z_filter, ["z_min", "z_max", "z_min_quantile", "z_max_quantile"])
    return summary


def _summarize_potential_wall_candidates(value: Any) -> Any:
    if not isinstance(value, list):
        return value
    summarized = []
    for item in value:
        if not isinstance(item, dict):
            summarized.append(item)
            continue
        summarized.append(
            {
                "rank": item.get("rank"),
                "candidate_point": _remove_paths_and_heavy_fields(item.get("candidate_point")),
                "score": item.get("score"),
                "dominant_normal_deg": item.get("dominant_normal_deg"),
                "normal_peak_strength": item.get("normal_peak_strength"),
                "wall_like_triangle_count": item.get("wall_like_triangle_count"),
                "approx_endpoints": item.get("approx_endpoints"),
                "approx_length": item.get("approx_length"),
                "endpoint_estimate_method": item.get("endpoint_estimate_method"),
                "ignore_region_hint": _remove_paths_and_heavy_fields(item.get("ignore_region_hint")),
            }
        )
    return summarized


def _summarize_wall_overlays(value: Any) -> Any:
    if not isinstance(value, list):
        return value
    return [
        _pick(
            item,
            ["id", "label", "left", "right", "z_min", "z_max", "length", "center", "color"],
        )
        if isinstance(item, dict)
        else item
        for item in value
    ]


def _summarize_minimap(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    return _pick(value, ["enabled", "image_size", "camera_position", "camera_heading_degrees"])


def _remove_paths_and_heavy_fields(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            if key in {"path", "mesh_path", "output_path", "json_path", "image", "metadata", "vertices", "footprint", "ceiling_filter"}:
                continue
            cleaned[key] = _remove_paths_and_heavy_fields(item)
        return cleaned
    if isinstance(value, list):
        return [_remove_paths_and_heavy_fields(item) for item in value]
    return value


def _artifact_paths_from_final_artifacts(final_artifacts: dict[str, Any] | None) -> list[str]:
    if not isinstance(final_artifacts, dict):
        return []
    paths: list[str] = []
    for key in ("walls_json", "topdown"):
        artifact = final_artifacts.get(key)
        if isinstance(artifact, dict) and artifact.get("status") == "success":
            path = artifact.get("path")
            if isinstance(path, str) and path:
                paths.append(path)
    return paths


def _format_final_artifact_text(final_artifacts: dict[str, Any] | None) -> str:
    if not isinstance(final_artifacts, dict):
        return "\nFinal artifacts skipped: no artifact result"
    if final_artifacts.get("status") == "skipped":
        return f"\nFinal artifacts skipped: {final_artifacts.get('error')}"
    if final_artifacts.get("status") == "error":
        return f"\nFinal artifacts failed: {final_artifacts.get('error')}"

    lines: list[str] = []
    walls_json = final_artifacts.get("walls_json")
    topdown = final_artifacts.get("topdown")
    if isinstance(walls_json, dict) and walls_json.get("status") == "success":
        lines.append(f"Final walls JSON: {walls_json.get('path')}")
    else:
        lines.append("Final walls JSON failed")
    if isinstance(topdown, dict) and topdown.get("status") == "success":
        lines.append(f"Final topdown: {topdown.get('path')}")
    elif isinstance(topdown, dict):
        lines.append(f"Final topdown failed: {topdown.get('error')}")
    else:
        lines.append("Final topdown skipped: mesh path is unavailable")
    return "\n" + "\n".join(lines)


def _extract_artifact_paths(output: Any) -> list[Path]:
    if not isinstance(output, dict):
        return []
    candidates: list[Any] = [
        output.get("output_path"),
        output.get("path"),
        output.get("json_path"),
    ]
    image = output.get("image")
    if isinstance(image, dict):
        candidates.extend([image.get("path"), image.get("output_path")])
    artifact = output.get("layout_artifact")
    if isinstance(artifact, dict):
        candidates.append(artifact.get("path"))

    paths: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        if not isinstance(candidate, str) or not candidate:
            continue
        path = Path(candidate).expanduser().resolve()
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        paths.append(path)
    return paths


def _convert_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        function = tool.get("function") if isinstance(tool.get("function"), dict) else None
        if not function:
            continue
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": function.get("name", ""),
                    "description": function.get("description", ""),
                    "parameters": function.get("parameters") or {"type": "object"},
                },
            }
        )
    return converted


def _convert_chat_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "user":
            converted.append({"role": "user", "content": _convert_message_content(message.get("content"))})
            continue
        if role == "assistant":
            assistant: dict[str, Any] = {"role": "assistant"}
            content = message.get("content")
            assistant["content"] = content if isinstance(content, str) else None
            tool_calls = message.get("tool_calls")
            if tool_calls:
                assistant["tool_calls"] = tool_calls
            converted.append(assistant)
            continue
        if role == "tool":
            converted.append(
                {
                    "role": "tool",
                    "tool_call_id": message.get("tool_call_id"),
                    "name": message.get("name"),
                    "content": message.get("content") or "",
                }
            )
    return converted


def _convert_message_content(content: Any) -> Any:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""

    parts: list[dict[str, Any]] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        part_type = part.get("type")
        if part_type in {"input_text", "text"}:
            text = part.get("text")
            if isinstance(text, str) and text:
                parts.append({"type": "text", "text": text})
            continue
        if part_type in {"input_image", "image_url"}:
            image = _convert_image_part(part)
            if image:
                parts.append(image)
    return parts or ""


def _convert_image_part(part: dict[str, Any]) -> dict[str, Any] | None:
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    if not isinstance(url, str) or not url:
        image_path = part.get("image_path")
        if isinstance(image_path, str) and image_path:
            url = _image_path_to_data_url(image_path)
    if not isinstance(url, str) or not url:
        return None

    image_url: dict[str, Any] = {"url": url}
    detail = part.get("detail")
    if not isinstance(detail, str):
        raw_image_url = part.get("image_url")
        if isinstance(raw_image_url, dict):
            detail = raw_image_url.get("detail")
    if isinstance(detail, str) and detail:
        image_url["detail"] = detail
    return {"type": "image_url", "image_url": image_url}


def _image_path_to_data_url(path: str) -> str:
    image_path = Path(path).expanduser().resolve()
    mime_type = mimetypes.guess_type(str(image_path))[0] or "image/png"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _resolve_available_tool_names(registered_names: list[str]) -> set[str]:
    registered = set(registered_names)
    unknown_configured = (ENABLED_AGENT_TOOLS or set()) | DISABLED_AGENT_TOOLS
    unknown_configured -= registered
    if unknown_configured:
        raise ValueError(f"Configured unknown tools: {sorted(unknown_configured)}")

    if ENABLED_AGENT_TOOLS is None:
        available = set(registered)
    else:
        available = set(ENABLED_AGENT_TOOLS)
    available -= DISABLED_AGENT_TOOLS
    return available


def _fallback_tool_schemas_for_preview() -> list[dict[str, Any]]:
    """Lightweight dry-run schemas when optional mesh/rendering deps are not installed."""

    names = [
        "inspect_mesh",
        "render_topdown_view",
        "render_region_topdown",
        "render_room_view",
        "find_axis_aligned_wall_candidates",
        "find_diagonal_wall_candidates",
        "render_wall_density_map",
        "score_wall_support",
        "find_potential_wall",
        "record_wall_evidence",
        "read_file",
    ]
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": f"Preview schema placeholder for {name}. Install runtime dependencies for full schemas.",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": True},
            },
        }
        for name in names
    ]


def _convert_response(response: Any) -> dict[str, Any]:
    choice = _first_choice(response)
    message = _get(choice, "message")
    if message is None:
        return {}
    content = _get(message, "content")
    return {
        "content": content if isinstance(content, str) else "",
        "tool_calls": _serialize_tool_calls(_get(message, "tool_calls")),
        "finish_reason": _get(choice, "finish_reason"),
        "usage": _serialize_json_value(_get(response, "usage")) or None,
        "extra_content": _extract_openrouter_extra(message),
    }


def _serialize_tool_calls(tool_calls: Any) -> list[dict[str, Any]]:
    if not tool_calls:
        return []
    serialized: list[dict[str, Any]] = []
    for tool_call in tool_calls:
        item = _serialize_json_value(tool_call)
        if not isinstance(item, dict):
            continue
        function = item.get("function") if isinstance(item.get("function"), dict) else {}
        serialized.append(
            {
                "id": item.get("id") or f"call_{uuid.uuid4().hex}",
                "type": item.get("type") or "function",
                "function": {
                    "name": str(function.get("name") or ""),
                    "arguments": str(function.get("arguments") or ""),
                },
            }
        )
    return serialized


def _extract_openrouter_extra(message: Any) -> dict[str, Any] | None:
    reasoning = _get(message, "reasoning")
    reasoning_details = _serialize_json_value(_get(message, "reasoning_details"))
    if reasoning or reasoning_details:
        return {"openrouter": {"reasoning": reasoning, "reasoning_details": reasoning_details}}
    return None


def _read_if_exists(path: Path) -> str:
    if not path.exists():
        return "(missing)"
    text = path.read_text(encoding="utf-8")
    return text if len(text) <= 16_000 else text[:16_000] + "\n...<truncated>"


def _openrouter_default_headers() -> dict[str, str]:
    headers: dict[str, str] = {}
    referer = os.environ.get("OPENROUTER_HTTP_REFERER")
    title = os.environ.get("OPENROUTER_APP_TITLE")
    if referer:
        headers["HTTP-Referer"] = referer
    if title:
        headers["X-Title"] = title
    return headers


def _redact_request_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return _json_safe(payload)


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    return _serialize_json_value(value)


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _safe_filename_stem(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in value.strip())
    cleaned = "_".join(part for part in cleaned.split("_") if part)
    return cleaned or "artifact"


def _reasoning_config_from_thinking_level(thinking_level: str) -> dict[str, Any]:
    level = thinking_level.strip().lower()
    if level in {"0", "false", "none", "off", "disabled"}:
        return {"enabled": False}
    if level in {"minimal", "low", "medium", "high"}:
        return {"enabled": True, "effort": level}
    return {"enabled": True}


async def _async_retry(
    func: Any,
    *,
    max_attempts: int,
    base_delay: float,
    max_delay: float,
) -> Any:
    last_exc: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return await func()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_attempts or not _should_retry_openrouter_exception(exc):
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            retry_after = _openrouter_retry_after_seconds(exc)
            if retry_after is not None:
                delay = max(delay, retry_after)
            await asyncio.sleep(delay + random.random() * min(1.0, delay))
    assert last_exc is not None
    raise last_exc


def _should_retry_openrouter_exception(exc: BaseException) -> bool:
    if isinstance(exc, json.JSONDecodeError):
        return True
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code in {408, 409, 425, 429, 500, 502, 503, 504}
    text = str(exc).lower()
    return any(token in text for token in ("timeout", "temporarily", "rate limit", "connection"))


def _openrouter_retry_after_seconds(exc: BaseException) -> float | None:
    retry_after = getattr(exc, "retry_after", None)
    value = _coerce_retry_after_seconds(retry_after)
    if value is not None:
        return value

    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        value = _coerce_retry_after_seconds(body.get("retry_after"))
        if value is not None:
            return value

    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        value = _coerce_retry_after_seconds(headers.get("retry-after"))
        if value is not None:
            return value
    return None


def _coerce_retry_after_seconds(value: Any) -> float | None:
    if isinstance(value, (int, float)) and value > 0:
        return float(value)
    if isinstance(value, str):
        try:
            parsed = float(value.strip())
        except ValueError:
            return None
        if parsed > 0:
            return parsed
    return None


def _serialize_json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        return [_serialize_json_value(item) for item in value]
    if isinstance(value, tuple):
        return [_serialize_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _serialize_json_value(item) for key, item in value.items()}
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return model_dump(mode="json", exclude_none=True)
    return copy.deepcopy(value) if _json_round_trips(value) else str(value)


def _json_round_trips(value: Any) -> bool:
    try:
        json.dumps(value)
        return True
    except TypeError:
        return False


def _first_choice(response: Any) -> Any:
    choices = _get(response, "choices")
    if isinstance(choices, list) and choices:
        return choices[0]
    return None


def _get(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError("expected one of: true/false, yes/no, 1/0, on/off")


def load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run the layout LLM agent through OpenRouter.")
    parser.add_argument("prompt", nargs="*", help="Optional task override. Defaults to the standard layout task.")
    parser.add_argument("--model", default=os.environ.get("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL))
    parser.add_argument("--prompt-path", default=None)
    parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    parser.add_argument("--thinking-level", default=os.environ.get("OPENROUTER_THINKING_LEVEL", "high"))
    parser.add_argument("--run-dir", default=None, help="Optional explicit run directory.")
    parser.add_argument("--mesh-path", default=os.environ.get("LAYOUT_AGENT_MESH_PATH", str(DEFAULT_MESH_PATH)))
    parser.add_argument(
        "--predictions-path",
        default=os.environ.get("LAYOUT_AGENT_PREDICTIONS_PATH", str(DEFAULT_PREDICTIONS_PATH)),
        help="Directory of per-scene OneFormer3D prediction pickles (scene_predictions/).",
    )
    parser.add_argument(
        "--use-images",
        "--use_images",
        type=_parse_bool,
        default=_parse_bool(os.environ.get("LAYOUT_AGENT_USE_IMAGES", "true")),
        help="Whether to send tool-generated images to the LLM. Default: true.",
    )
    parser.add_argument(
        "--final-layout-review",
        "--final_layout_review",
        action="store_true",
        help="After the agent finishes, send the final top-down render back for one confirmation turn. Default: disabled.",
    )
    parser.add_argument(
        "--mode",
        choices=("infer", "refine"),
        default="infer",
        help="infer starts from an empty wall memory. refine seeds a layout prior. Default: infer.",
    )
    parser.add_argument(
        "--prior-layout-path",
        default=None,
        help="Batch JSON keyed by scene_id with 4-corner walls. Required with --mode refine.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print request payload without calling OpenRouter.")
    args = parser.parse_args(argv)
    if args.mode == "refine" and not args.prior_layout_path:
        raise SystemExit("--mode refine requires --prior-layout-path")
    if args.prior_layout_path and args.mode != "refine":
        raise SystemExit("--prior-layout-path requires --mode refine")
    mesh_path = Path(args.mesh_path).expanduser()
    if not mesh_path.is_absolute():
        mesh_path = (Path.cwd() / mesh_path).resolve()
    else:
        mesh_path = mesh_path.resolve()
    if not mesh_path.is_file():
        raise SystemExit(f"--mesh-path does not exist or is not a file: {mesh_path}")

    prior_layout = None
    if args.mode == "refine":
        try:
            prior_layout = load_layout_prior(
                mesh_path=mesh_path,
                prior_layout_path=Path(args.prior_layout_path),
            )
        except LayoutPriorError as exc:
            raise SystemExit(str(exc)) from exc

    user_prompt = " ".join(args.prompt).strip()
    if not user_prompt:
        user_prompt = DEFAULT_REFINE_TASK_PROMPT if args.mode == "refine" else DEFAULT_TASK_PROMPT
    prompt_path = args.prompt_path
    if prompt_path is None and args.mode == "refine":
        prompt_path = DEFAULT_OPENROUTER_REFINE_PROMPT_NAME
    runner = LayoutAgentRunner(
        model=args.model,
        prompt_path=prompt_path,
        max_turns=args.max_turns,
        thinking_level=args.thinking_level,
        dry_run=args.dry_run,
        run_root=Path(args.run_dir) if args.run_dir else None,
        mesh_path=mesh_path,
        predictions_path=Path(args.predictions_path),
        use_images=args.use_images,
        final_layout_review=args.final_layout_review,
        prior_layout=prior_layout,
    )
    if args.dry_run:
        print(json.dumps(runner.build_request_preview(user_prompt), indent=2))
        return 0
    final_text = asyncio.run(runner.run(user_prompt))
    if final_text:
        print(f"\n[final]\n{final_text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

