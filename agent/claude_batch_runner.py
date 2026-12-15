#!/usr/bin/env python3
"""Run Claude Code layout-inference MCP skills for many ScanNet, S3DIS, or ARKit scenes from a txt list."""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from tqdm import tqdm

from claude_cli import ClaudeBinaryError, claude_env, load_dotenv, proxy_status_line, resolve_claude_bin
from tools.dataset_paths import (
    DATASETS,
    dataset_defaults,
    resolve_optional_path,
    unexpected_scene_ids,
)

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_BATCHES_DIR = REPO_ROOT / "runs_claude_batches"
RUNS_CLAUDE_DIR = REPO_ROOT / "runs_claude"
DEFAULT_MODEL = "claude-opus-5"
DEFAULT_EFFORT = "high"
DEFAULT_MAX_ATTEMPTS = 3
START_STAGGER_SEC = 4.0
# After a stop is requested the CLI gets this long to exit on its own before it is terminated,
# and the same again before it is killed, so Ctrl+C always gives the terminal back.
CHILD_STOP_GRACE_SEC = 10.0
WORKER_JOIN_TIMEOUT_SEC = 15.0
RATE_LIMIT_WINDOW_SEC = 5 * 60 * 60
RATE_LIMIT_RESET_SLACK_SEC = 60
RUN_ROOT_RE = re.compile(r"runs_claude/[0-9]{8}_[0-9]{6}")
RATE_LIMIT_RE = re.compile(
    r"rate[_\s-]?limit|too many requests|\b429\b|usage limit|session limit|exceeded.*limit",
    re.IGNORECASE,
)
RATE_LIMIT_ALLOWED_STATUSES = {"allowed", "allowed_warning", "ok", "ok_to_proceed"}
RATE_LIMIT_FIVE_HOUR_TYPES = {"five_hour", "five-hour", "fivehour", "5h"}
RATE_LIMIT_SEVEN_DAY_TYPES = {"seven_day", "seven-day", "sevenday", "7d", "weekly"}

NEW_SCENE_PROMPT = """\
/layout-inference-mcp
mesh_path: {mesh_path}
Infer the room layout for this scene.
"""

NEW_SCENE_REFINE_PROMPT = """\
/layout-inference-mcp-refine
mesh_path: {mesh_path}
prior_layout_path: {prior_layout_path}
Refine the approximate room layout for this scene.
"""

RESUME_SCENE_PROMPT = "go"


def load_scene_ids(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"scenes list not found: {path}")
    scene_ids: list[str] = []
    seen: set[str] = set()
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        scene_id = line.split()[0]
        if scene_id in seen:
            print(f"[warn] duplicate scene skipped ({path}:{line_number}): {scene_id}", file=sys.stderr)
            continue
        seen.add(scene_id)
        scene_ids.append(scene_id)
    if not scene_ids:
        raise ValueError(f"no scenes found in {path}")
    return scene_ids


def mesh_path_for_scene(root_mesh_dir: Path, scene_id: str) -> Path:
    return root_mesh_dir / f"{scene_id}_aligned.ply"


def check_scene_meshes(scene_ids: list[str], root_mesh_dir: Path) -> list[str]:
    missing: list[str] = []
    for scene_id in scene_ids:
        if not mesh_path_for_scene(root_mesh_dir, scene_id).is_file():
            missing.append(scene_id)
    found = len(scene_ids) - len(missing)
    print(f"mesh: {found}/{len(scene_ids)} found  (root: {root_mesh_dir})")
    if missing:
        print(f"  missing: {', '.join(missing)}")
    print(flush=True)
    return missing


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def prompt_mesh_path(root_mesh_dir: Path, scene_id: str) -> str:
    return prompt_repo_path(mesh_path_for_scene(root_mesh_dir, scene_id))


def prompt_repo_path(path: Path) -> str:
    resolved = path.expanduser().resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def check_scene_priors(scene_ids: list[str], prior_layout_path: Path) -> list[str]:
    # Validate per scene with the same loader the MCP runtime uses, so the pre-flight accepts
    # exactly the prior formats a run would accept.
    from tools.layout_prior import LayoutPriorError, load_prior_layout_quads

    try:
        payload = json.loads(prior_layout_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"prior_layout_path is not valid JSON: {prior_layout_path}") from exc
    if not isinstance(payload, dict):
        raise SystemExit(f"prior_layout_path must contain a JSON object keyed by scene_id: {prior_layout_path}")
    missing: list[str] = []
    for scene_id in scene_ids:
        try:
            load_prior_layout_quads(prior_layout_path, scene_id)
        except LayoutPriorError:
            missing.append(scene_id)
    found = len(scene_ids) - len(missing)
    print(f"prior: {found}/{len(scene_ids)} found  (file: {prior_layout_path})")
    if missing:
        print(f"  missing: {', '.join(missing)}")
    print(flush=True)
    return missing


def walk_json(value: Any) -> Any:
    yield value
    if isinstance(value, dict):
        for item in value.values():
            yield from walk_json(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk_json(item)
    elif isinstance(value, str):
        text = value.strip()
        if text.startswith("{") or text.startswith("["):
            try:
                yield from walk_json(json.loads(text))
            except json.JSONDecodeError:
                return


def extract_run_roots(value: Any) -> list[Path]:
    found: list[Path] = []
    seen: set[str] = set()
    for item in walk_json(value):
        candidates: list[str] = []
        if isinstance(item, dict) and item.get("run_root"):
            candidates.append(str(item["run_root"]))
        if isinstance(item, str):
            candidates.extend(match.group(0) for match in RUN_ROOT_RE.finditer(item))
        for raw in candidates:
            path = Path(raw).expanduser()
            if not path.is_absolute():
                path = REPO_ROOT / path
            path = path.resolve()
            key = str(path)
            if key in seen:
                continue
            seen.add(key)
            found.append(path)
    return found


def looks_like_rate_limit(*texts: str) -> bool:
    return any(bool(RATE_LIMIT_RE.search(text or "")) for text in texts)


def _as_unix_timestamp(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        timestamp = float(value)
        if timestamp > 1e12:
            timestamp /= 1000.0
        if timestamp > 1e9:
            return timestamp
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return _as_unix_timestamp(float(text))
        except ValueError:
            pass
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def iter_rate_limit_infos(value: Any):
    for item in walk_json(value):
        if not isinstance(item, dict):
            continue
        info = item.get("rate_limit_info")
        if isinstance(info, dict):
            yield info
        elif item.get("type") == "rate_limit_event" and "resetsAt" in item:
            yield item


def _five_hour_reset_from_windows(info: dict[str, Any]) -> float | None:
    windows = info.get("unifiedWindows") or info.get("unified_windows")
    if not isinstance(windows, dict):
        return None
    five_hour = windows.get("five_hour")
    if not isinstance(five_hour, dict):
        return None
    return _as_unix_timestamp(five_hour.get("resetsAt") or five_hour.get("resets_at"))


def parse_rate_limit_from_stream(
    stream_events: list[dict[str, Any]],
    result_event: dict[str, Any] | None,
) -> dict[str, Any]:
    rejected = False
    rejected_five_hour: list[float] = []
    rejected_other: list[float] = []
    five_hour_resets: list[float] = []
    for blob in (*stream_events, result_event):
        if blob is None:
            continue
        for info in iter_rate_limit_infos(blob):
            status = str(info.get("status") or "").strip().lower()
            limit_type = str(
                info.get("rateLimitType") or info.get("rate_limit_type") or ""
            ).strip().lower()
            resets_at = _as_unix_timestamp(info.get("resetsAt") or info.get("resets_at"))
            five_hour_reset = resets_at if limit_type in RATE_LIMIT_FIVE_HOUR_TYPES else None
            if five_hour_reset is None:
                five_hour_reset = _five_hour_reset_from_windows(info)
            if five_hour_reset is not None:
                five_hour_resets.append(five_hour_reset)
            if status and status not in RATE_LIMIT_ALLOWED_STATUSES:
                rejected = True
                if limit_type in RATE_LIMIT_SEVEN_DAY_TYPES:
                    if resets_at is not None:
                        rejected_other.append(resets_at)
                elif five_hour_reset is not None:
                    rejected_five_hour.append(five_hour_reset)
                elif resets_at is not None:
                    rejected_other.append(resets_at)
    resets_at: float | None
    if rejected_five_hour:
        resets_at = max(rejected_five_hour)
    elif rejected_other:
        resets_at = max(rejected_other)
    elif five_hour_resets:
        resets_at = max(five_hour_resets)
    else:
        resets_at = None
    return {"rejected": rejected, "resets_at": resets_at}


def rate_limit_wait_until(started_at: float, resets_at: float | None) -> tuple[float, str]:
    if resets_at is not None:
        return resets_at + RATE_LIMIT_RESET_SLACK_SEC, "resetsAt+1m"
    return started_at + RATE_LIMIT_WINDOW_SEC, "run_start+5h"


# ---------------------------------------------------------------------------
# Token accounting
#
# A scene costs tokens in two places: the main Claude Code session the batch drives, and the
# headless room-view reviewer the MCP server spawns per render_room_view call. The reviewers are
# separate CLI sessions, so their spend never shows up in the main session's result event and has
# to be added back here.
# ---------------------------------------------------------------------------

USAGE_TOKEN_KEYS = (
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)
TRANSCRIPTS_DIR = Path.home() / ".claude" / "projects"
REVIEWER_PROMPT_MARK = "Read each room-view image listed below"
# Reviewer transcripts are written while the run is live; allow for clock skew around its start.
TRANSCRIPT_SCAN_SLACK_SEC = 600.0


def empty_tokens() -> dict[str, int]:
    return {key: 0 for key in USAGE_TOKEN_KEYS}


def usage_tokens(usage: Any) -> dict[str, int]:
    tokens = empty_tokens()
    if isinstance(usage, dict):
        for key in USAGE_TOKEN_KEYS:
            value = usage.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                tokens[key] = value
    return tokens


def add_tokens(into: dict[str, int], other: dict[str, int]) -> dict[str, int]:
    return {key: into.get(key, 0) + other.get(key, 0) for key in USAGE_TOKEN_KEYS}


def token_total(tokens: dict[str, int]) -> int:
    return sum(int(tokens.get(key, 0)) for key in USAGE_TOKEN_KEYS)


def tokens_with_total(tokens: dict[str, int], cost: float | None) -> dict[str, Any]:
    return {
        **{key: int(tokens.get(key, 0)) for key in USAGE_TOKEN_KEYS},
        "total_tokens": token_total(tokens),
        "cost_usd": round(float(cost), 6) if cost is not None else None,
    }


def transcripts_dir(root: Path = REPO_ROOT) -> Path:
    """Claude Code keeps one transcript per session under a slug of the working directory."""

    return TRANSCRIPTS_DIR / re.sub(r"[^A-Za-z0-9]", "-", str(root.resolve()))


def transcript_tokens(path: Path) -> dict[str, int]:
    """Usage of one session transcript, counted once per API request."""

    tokens = empty_tokens()
    seen: set[str] = set()
    try:
        handle = path.open(encoding="utf-8", errors="replace")
    except OSError:
        return tokens
    with handle:
        for line in handle:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(entry, dict) or entry.get("type") != "assistant":
                continue
            # One request is streamed into several transcript entries that repeat its usage.
            request_id = str(entry.get("requestId") or entry.get("uuid") or "")
            if request_id in seen:
                continue
            seen.add(request_id)
            message = entry.get("message")
            usage = message.get("usage") if isinstance(message, dict) else None
            tokens = add_tokens(tokens, usage_tokens(usage))
    return tokens


def read_trajectory(run_root: Path | None) -> dict[str, Any]:
    if run_root is None:
        return {}
    path = run_root / "trajectory.json"
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def run_started_at(run_root: Path) -> float:
    config = run_root / "tools_config.json"
    try:
        return config.stat().st_mtime
    except OSError:
        try:
            return run_root.stat().st_mtime
        except OSError:
            return 0.0


def reviewer_usage_from_trajectory(run_root: Path) -> dict[str, Any]:
    """Reviewer spend as the MCP server logged it next to each verdict."""

    actions = read_trajectory(run_root).get("actions")
    tokens = empty_tokens()
    cost = 0.0
    sessions = 0
    responses = 0
    for action in actions if isinstance(actions, list) else []:
        if not isinstance(action, dict) or action.get("type") != "room_view_review_response":
            continue
        responses += 1
        entry = action.get("reviewer_usage")
        if not isinstance(entry, dict):
            continue
        sessions += 1
        tokens = add_tokens(tokens, usage_tokens(entry.get("usage")))
        entry_cost = entry.get("total_cost_usd")
        if isinstance(entry_cost, (int, float)) and not isinstance(entry_cost, bool):
            cost += float(entry_cost)
    return {"tokens": tokens, "cost_usd": cost, "sessions": sessions, "responses": responses}


def reviewer_usage_from_transcripts(run_root: Path) -> dict[str, Any]:
    """Fallback for runs whose reviewers did not log usage: match transcripts by the run path.

    The reviewer prompt names the absolute image path, so every reviewer session of this run
    carries the run directory in its first user message.
    """

    directory = transcripts_dir()
    if not directory.is_dir():
        return {"tokens": empty_tokens(), "cost_usd": 0.0, "sessions": 0}
    needle = str(run_root.resolve())
    not_before = run_started_at(run_root) - TRANSCRIPT_SCAN_SLACK_SEC
    tokens = empty_tokens()
    sessions = 0
    for path in directory.glob("*.jsonl"):
        try:
            if path.stat().st_mtime < not_before:
                continue
        except OSError:
            continue
        head = ""
        try:
            with path.open(encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(entry, dict) and entry.get("type") == "user":
                        content = (entry.get("message") or {}).get("content")
                        head = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
                        break
        except OSError:
            continue
        if REVIEWER_PROMPT_MARK not in head or needle not in head:
            continue
        sessions += 1
        tokens = add_tokens(tokens, transcript_tokens(path))
    return {"tokens": tokens, "cost_usd": 0.0, "sessions": sessions}


def reviewer_usage_for_run(run_root: Path | None) -> dict[str, Any]:
    if run_root is None or not run_root.is_dir():
        return {
            "tokens": empty_tokens(),
            "cost_usd": 0.0,
            "sessions": 0,
            "source": "none",
            "cost_complete": True,
        }
    logged = reviewer_usage_from_trajectory(run_root)
    if logged["responses"] and logged["sessions"] == logged["responses"]:
        return {**logged, "source": "trajectory", "cost_complete": True}
    # Older runs (and reviewer calls that failed before reporting) have no logged usage; the CLI
    # transcripts still hold the tokens, but never the cost.
    scanned = reviewer_usage_from_transcripts(run_root)
    if scanned["sessions"] >= max(logged["sessions"], 1):
        return {
            "tokens": scanned["tokens"],
            "cost_usd": logged["cost_usd"],
            "sessions": scanned["sessions"],
            "source": "transcripts" if not logged["sessions"] else "mixed",
            "cost_complete": scanned["sessions"] == logged["sessions"],
        }
    return {**logged, "source": "trajectory", "cost_complete": logged["sessions"] == logged["responses"]}


def write_usage_to_trajectory(run_root: Path | None, usage: dict[str, Any]) -> bool:
    """Merge the scene totals into the run's trajectory.json, leaving the rest of it untouched."""

    if run_root is None:
        return False
    path = run_root / "trajectory.json"
    payload = read_trajectory(run_root)
    if not payload:
        return False
    payload["total_tokens"] = usage["total_tokens"]
    payload["total_cost_usd"] = usage["total_cost_usd"]
    payload["token_usage"] = usage
    tmp = path.with_suffix(".json.usage.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        tmp.unlink(missing_ok=True)
        return False
    return True


def format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def iso_from_unix(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp).isoformat(timespec="seconds")


def layout_finished(run_root: Path | None) -> bool:
    if run_root is None or not run_root.is_dir():
        return False
    if not (run_root / "artifacts" / "final_walls.json").is_file():
        return False
    trajectory = run_root / "trajectory.json"
    if not trajectory.is_file():
        return True
    try:
        payload = json.loads(trajectory.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return True
    actions = payload.get("actions") if isinstance(payload, dict) else None
    if not isinstance(actions, list):
        return True
    return any(
        isinstance(action, dict)
        and action.get("type") == "run_finished"
        and action.get("reason") == "finish_layout"
        for action in actions
    )


def finish_was_blocked(run_root: Path | None, stream_events: list[dict[str, Any]]) -> bool:
    if run_root is not None:
        trajectory = run_root / "trajectory.json"
        if trajectory.is_file():
            try:
                payload = json.loads(trajectory.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                payload = {}
            actions = payload.get("actions") if isinstance(payload, dict) else None
            if isinstance(actions, list) and any(
                isinstance(action, dict) and action.get("type") == "final_layout_readiness_blocked_finish"
                for action in actions
            ):
                return True
    blob = json.dumps(stream_events, ensure_ascii=False)
    return "Finish is blocked because wall_candidates.json is not ready" in blob


def find_run_root_for_mesh(mesh_path: Path, not_before: float) -> Path | None:
    if not RUNS_CLAUDE_DIR.is_dir():
        return None
    matches: list[tuple[float, Path]] = []
    target = mesh_path.resolve()
    for child in RUNS_CLAUDE_DIR.iterdir():
        config_path = child / "tools_config.json"
        if not child.is_dir() or not config_path.is_file():
            continue
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        raw_mesh = str((config or {}).get("mesh_path") or "")
        if not raw_mesh:
            continue
        candidate = Path(raw_mesh).expanduser()
        if not candidate.is_absolute():
            candidate = REPO_ROOT / candidate
        if candidate.resolve() != target:
            continue
        # Use tools_config mtime only. Directory mtime moves with later artifact
        # writes and can attach a live UI run of the same scene.
        mtime = config_path.stat().st_mtime
        if mtime + 2 < not_before:
            continue
        matches.append((mtime, child.resolve()))
    if not matches:
        return None
    matches.sort(key=lambda item: item[0])
    return matches[-1][1]


class BatchStore:
    def __init__(self, batch_dir: Path) -> None:
        self.batch_dir = batch_dir
        self.state_path = batch_dir / "state.json"
        self.events_path = batch_dir / "events.jsonl"
        self.progress_path = batch_dir / "progress.txt"
        self.logs_dir = batch_dir / "logs"
        self._lock = threading.Lock()
        self.state: dict[str, Any] = {}

    def create(self, meta: dict[str, Any], scene_ids: list[str], meshes: dict[str, str]) -> None:
        self.batch_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        scenes = {
            scene_id: {
                "scene_id": scene_id,
                "status": "pending",
                "mesh_path": meshes[scene_id],
                "session_id": "",
                "run_root": "",
                "attempts": 0,
                "started_at": "",
                "finished_at": "",
                "last_error": "",
                "pid": None,
                "log_path": "",
                "usage": {},
                "usage_state": {},
            }
            for scene_id in scene_ids
        }
        self.state = {**meta, "scenes": scenes}
        self._write_state()
        self.write_progress()

    def load(self, state_path: Path) -> None:
        self.state_path = state_path
        self.batch_dir = state_path.parent
        self.events_path = self.batch_dir / "events.jsonl"
        self.progress_path = self.batch_dir / "progress.txt"
        self.logs_dir = self.batch_dir / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.state = json.loads(state_path.read_text(encoding="utf-8"))
        if not isinstance(self.state.get("scenes"), dict):
            raise ValueError(f"invalid state file: {state_path}")

    def _write_state(self) -> None:
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.state_path)

    def event(self, event: str, scene_id: str = "", **extra: Any) -> None:
        row = {"time": now_iso(), "event": event, "scene_id": scene_id, **extra}
        with self._lock:
            with self.events_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def update_scene(self, scene_id: str, **fields: Any) -> dict[str, Any]:
        with self._lock:
            scene = self.state["scenes"][scene_id]
            scene.update(fields)
            self._write_state()
            snapshot = dict(scene)
        self.write_progress()
        return snapshot

    def update_meta(self, **fields: Any) -> None:
        with self._lock:
            self.state.update(fields)
            self._write_state()
        self.write_progress()

    def scene(self, scene_id: str) -> dict[str, Any]:
        with self._lock:
            return dict(self.state["scenes"][scene_id])

    def write_progress(self) -> None:
        with self._lock:
            scenes = self.state.get("scenes") or {}
            counts: dict[str, int] = {}
            running: list[str] = []
            failed: list[str] = []
            for scene_id, scene in scenes.items():
                status = str(scene.get("status") or "pending")
                counts[status] = counts.get(status, 0) + 1
                if status == "running":
                    running.append(
                        f"  {scene_id}  attempt={scene.get('attempts')}  "
                        f"session={scene.get('session_id') or '-'}  "
                        f"run={scene.get('run_root') or '-'}  "
                        f"pid={scene.get('pid') or '-'}"
                    )
                elif status in {"crashed", "incomplete", "blocked"}:
                    failed.append(f"  {scene_id}  {status}  {scene.get('last_error') or ''}")
            lines = [
                f"batch: {self.state.get('batch_id', self.batch_dir.name)}",
                f"updated: {now_iso()}",
                f"scenes: {len(scenes)}  workers: {self.state.get('workers', '')}",
                "counts: "
                + "  ".join(
                    f"{name}={counts.get(name, 0)}"
                    for name in ("pending", "running", "success", "crashed", "incomplete", "blocked")
                ),
            ]
            until_raw = self.state.get("rate_limit_until") or ""
            until_ts = _as_unix_timestamp(until_raw)
            if until_ts is not None and until_ts > time.time():
                source = self.state.get("rate_limit_source") or ""
                suffix = f"  source={source}" if source else ""
                lines.append(
                    f"rate_limit_until: {iso_from_unix(until_ts)}  "
                    f"in {format_duration(until_ts - time.time())}{suffix}"
                )
            lines.extend(
                [
                    "",
                    "running:",
                    *(running or ["  none"]),
                    "",
                    "unfinished:",
                    *(failed or ["  none"]),
                    "",
                    f"state: {self.state_path}",
                    f"events: {self.events_path}",
                    "",
                ]
            )
            self.progress_path.write_text("\n".join(lines), encoding="utf-8")


class StartGate:
    def __init__(self, delay: float) -> None:
        self.delay = delay
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            sleep_for = max(0.0, self._next - now)
            self._next = max(self._next, now) + self.delay
        if sleep_for:
            time.sleep(sleep_for)


class ClaudeBatchRunner:
    def __init__(
        self,
        *,
        store: BatchStore,
        claude_bin: str,
        model: str,
        effort: str,
        max_attempts: int,
        stop_event: threading.Event,
        mode: str = "infer",
        prior_layout_path: Path | None = None,
    ) -> None:
        self.store = store
        self.claude_bin = claude_bin
        self.model = model
        self.effort = effort
        self.max_attempts = max_attempts
        self.stop_event = stop_event
        self.mode = mode
        self.prior_layout_path = prior_layout_path
        self.live_procs: dict[str, subprocess.Popen[str]] = {}
        self._procs_lock = threading.Lock()
        self._rate_limit_lock = threading.Lock()
        self.rate_limit_until = 0.0
        self.start_gate = StartGate(START_STAGGER_SEC)

    def _new_scene_prompt(self, mesh_path: Path, scene_id: str) -> str:
        mesh_arg = prompt_mesh_path(mesh_path.parent, scene_id)
        if self.mode != "refine":
            return NEW_SCENE_PROMPT.format(mesh_path=mesh_arg)
        if self.prior_layout_path is None:
            raise RuntimeError("refine mode requires prior_layout_path")
        return NEW_SCENE_REFINE_PROMPT.format(
            mesh_path=mesh_arg,
            prior_layout_path=prompt_repo_path(self.prior_layout_path),
        )

    def note_rate_limit(self, wait_until: float, source: str = "") -> None:
        with self._rate_limit_lock:
            if wait_until <= self.rate_limit_until:
                return
            self.rate_limit_until = wait_until
        self.store.update_meta(
            rate_limit_until=iso_from_unix(wait_until),
            rate_limit_source=source,
        )
        self.store.event(
            "rate_limit_wait",
            until=iso_from_unix(wait_until),
            source=source,
        )

    def wait_for_rate_limit(self, scene_id: str = "") -> None:
        with self._rate_limit_lock:
            deadline = self.rate_limit_until
        remaining = deadline - time.time()
        if remaining > 1:
            label = scene_id or "worker"
            tqdm.write(
                f"[rate-limit] holding {label} until {iso_from_unix(deadline)} "
                f"(in {format_duration(remaining)})"
            )
        while not self.stop_event.is_set():
            with self._rate_limit_lock:
                deadline = self.rate_limit_until
            remaining = deadline - time.time()
            if remaining <= 0:
                return
            time.sleep(min(1.0, remaining))

    def run_attempt(self, job: dict[str, Any]) -> dict[str, Any]:
        scene_id = str(job["scene_id"])
        attempt = int(job["attempt"])
        mesh_path = Path(str(job["mesh_path"]))
        previous = self.store.scene(scene_id)
        session_id = str(job.get("session_id") or previous.get("session_id") or "")
        run_root_raw = str(job.get("run_root") or previous.get("run_root") or "")
        run_root = Path(run_root_raw) if run_root_raw else None
        if run_root is not None and not run_root.is_dir():
            run_root = None
        resume_workspace = run_root is not None
        resume_chat = bool(session_id and resume_workspace)
        if not resume_workspace:
            session_id = str(uuid.uuid4())
            prompt = self._new_scene_prompt(mesh_path, scene_id)
        else:
            prompt = RESUME_SCENE_PROMPT
            if not session_id:
                session_id = str(uuid.uuid4())

        log_path = self.store.logs_dir / f"{scene_id}_attempt{attempt}.jsonl"
        stderr_path = self.store.logs_dir / f"{scene_id}_attempt{attempt}.stderr"
        argv = [
            self.claude_bin,
            "-p",
            prompt,
            "--permission-mode",
            "auto",
            "--model",
            self.model,
            "--effort",
            self.effort,
            "--output-format",
            "stream-json",
            "--verbose",
            "--name",
            scene_id,
            "--strict-mcp-config",
            "--mcp-config",
            str(REPO_ROOT / ".mcp.json"),
        ]
        if resume_chat:
            argv.extend(["--resume", session_id])
        else:
            argv.extend(["--session-id", session_id])

        self.store.update_scene(
            scene_id,
            status="running",
            session_id=session_id,
            run_root=str(run_root) if run_root else previous.get("run_root") or "",
            attempts=attempt,
            started_at=now_iso(),
            finished_at="",
            last_error="",
            log_path=str(log_path),
        )
        self.store.event(
            "attempt_start",
            scene_id,
            attempt=attempt,
            session_id=session_id,
            run_root=str(run_root) if run_root else "",
            resume_chat=resume_chat,
            resume_workspace=resume_workspace,
        )

        if self.stop_event.is_set():
            return self._finish_attempt(scene_id, "crashed", "interrupted before launch", session_id, run_root, log_path, "")

        self.start_gate.wait()
        started_mono = time.time()
        with log_path.open("w", encoding="utf-8") as log_f, stderr_path.open("w", encoding="utf-8") as err_f:
            try:
                proc = subprocess.Popen(
                    argv,
                    cwd=str(REPO_ROOT),
                    env=claude_env(run_root=run_root),
                    stdout=subprocess.PIPE,
                    stderr=err_f,
                    text=True,
                    bufsize=1,
                )
            except OSError as exc:
                return self._finish_attempt(scene_id, "crashed", str(exc), session_id, run_root, log_path, "")

            with self._procs_lock:
                self.live_procs[scene_id] = proc
            self.store.update_scene(scene_id, pid=proc.pid)
            stream_events: list[dict[str, Any]] = []
            result_event: dict[str, Any] | None = None
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    if self.stop_event.is_set() and proc.poll() is None:
                        proc.send_signal(signal.SIGINT)
                    log_f.write(line)
                    log_f.flush()
                    parsed = _parse_stream_line(line)
                    if parsed is None:
                        continue
                    stream_events.append(parsed)
                    if parsed.get("session_id") and not session_id:
                        session_id = str(parsed["session_id"])
                    if parsed.get("type") == "result":
                        result_event = parsed
                        if parsed.get("session_id"):
                            session_id = str(parsed["session_id"])
                    extracted = extract_run_roots(parsed)
                    if extracted:
                        run_root = extracted[-1]
                    elif run_root is None:
                        run_root = find_run_root_for_mesh(mesh_path, started_mono)
                    if session_id or run_root is not None:
                        self.store.update_scene(
                            scene_id,
                            session_id=session_id,
                            run_root=str(run_root) if run_root else "",
                            pid=proc.pid,
                        )
            finally:
                returncode = self._wait_for_child(proc)
                with self._procs_lock:
                    self.live_procs.pop(scene_id, None)

        stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace")[-4000:]
        if run_root is None:
            run_root = find_run_root_for_mesh(mesh_path, started_mono)
        result_text = ""
        if result_event is not None:
            result_text = str(result_event.get("result") or result_event.get("subtype") or "")
        stderr_tail = stderr_text.splitlines()[-1] if stderr_text.splitlines() else ""
        error_text = result_text or stderr_tail

        if layout_finished(run_root):
            status = "success"
            error_text = ""
        elif finish_was_blocked(run_root, stream_events):
            status = "blocked"
            error_text = error_text or "finish_layout blocked: wall_candidates.json not ready"
        elif returncode != 0 or (result_event or {}).get("is_error") or (result_event or {}).get("subtype") not in {None, "success"}:
            status = "crashed"
            if not error_text:
                error_text = f"claude exit {returncode}"
        else:
            status = "incomplete"
            error_text = error_text or "claude exited without finish_layout/final_walls.json"

        rate_info = parse_rate_limit_from_stream(stream_events, result_event)
        is_rate_limit = status != "success" and bool(
            looks_like_rate_limit(result_text, stderr_text, error_text) or rate_info["rejected"]
        )
        rate_limit_until = 0.0
        rate_limit_source = ""
        if is_rate_limit:
            error_text = f"rate_limit: {error_text}"
            rate_limit_until, rate_limit_source = rate_limit_wait_until(
                started_mono, rate_info.get("resets_at")
            )

        usage = self._record_usage(
            scene_id,
            attempt=attempt,
            session_id=session_id,
            run_root=run_root,
            log_path=log_path,
            result_event=result_event,
        )

        return self._finish_attempt(
            scene_id,
            status,
            error_text,
            session_id,
            run_root,
            log_path,
            stderr_text,
            rate_limit=is_rate_limit,
            rate_limit_until=rate_limit_until,
            rate_limit_source=rate_limit_source,
            usage=usage,
        )

    def _record_usage(
        self,
        scene_id: str,
        *,
        attempt: int,
        session_id: str,
        run_root: Path | None,
        log_path: Path,
        result_event: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Add this attempt to the scene totals, then publish them to trajectory.json and the log.

        The main session reports its own spend once per CLI invocation, so attempts add up; the
        room-view reviewers are counted per run directory, where their total is already cumulative.
        """

        attempt_tokens = usage_tokens((result_event or {}).get("usage"))
        raw_cost = (result_event or {}).get("total_cost_usd")
        attempt_cost = float(raw_cost) if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool) else 0.0

        scene = self.store.scene(scene_id)
        state = scene.get("usage_state") if isinstance(scene.get("usage_state"), dict) else {}
        main = add_tokens(usage_tokens(state.get("main")), attempt_tokens)
        main_cost = float(state.get("main_cost_usd") or 0.0) + attempt_cost
        sessions = [item for item in (state.get("sessions") or []) if isinstance(item, str)]
        if session_id and session_id not in sessions:
            sessions.append(session_id)
        reviewers_by_run = state.get("reviewers_by_run")
        reviewers_by_run = dict(reviewers_by_run) if isinstance(reviewers_by_run, dict) else {}
        if run_root is not None:
            reviewers_by_run[str(run_root)] = reviewer_usage_for_run(run_root)

        reviewer_tokens = empty_tokens()
        reviewer_cost = 0.0
        reviewer_sessions = 0
        reviewer_sources: list[str] = []
        cost_complete = True
        for entry in reviewers_by_run.values():
            if not isinstance(entry, dict):
                continue
            reviewer_tokens = add_tokens(reviewer_tokens, usage_tokens(entry.get("tokens")))
            reviewer_cost += float(entry.get("cost_usd") or 0.0)
            reviewer_sessions += int(entry.get("sessions") or 0)
            source = str(entry.get("source") or "")
            if source and source not in reviewer_sources:
                reviewer_sources.append(source)
            cost_complete = cost_complete and bool(entry.get("cost_complete", True))

        total_tokens = token_total(main) + token_total(reviewer_tokens)
        api_cost_unavailable = os.environ.get("WLA_OPENAI_BACKEND") == "1"
        cost_complete = cost_complete and not api_cost_unavailable
        total_cost = None if api_cost_unavailable else round(main_cost + reviewer_cost, 6)
        usage = {
            "scene_id": scene_id,
            "updated_at": now_iso(),
            "attempts": int(state.get("attempts_counted") or 0) + 1,
            "total_tokens": total_tokens,
            "total_cost_usd": total_cost,
            # Reviewer cost is only known for runs whose reviewers logged it; older runs fall back
            # to CLI transcripts, which hold tokens but no cost.
            "cost_complete": cost_complete,
            "main": tokens_with_total(main, None if api_cost_unavailable else main_cost),
            "reviewers": {
                **tokens_with_total(reviewer_tokens, None if api_cost_unavailable else reviewer_cost),
                "sessions": reviewer_sessions,
                "source": "+".join(reviewer_sources) if reviewer_sources else "none",
                "cost_complete": cost_complete,
            },
            "sessions": sessions,
            "run_roots": sorted(reviewers_by_run),
        }
        state = {
            "main": main,
            "main_cost_usd": round(main_cost, 6),
            "attempts_counted": usage["attempts"],
            "sessions": sessions,
            "reviewers_by_run": reviewers_by_run,
        }
        self.store.update_scene(scene_id, usage=usage, usage_state=state)

        write_usage_to_trajectory(run_root, usage)
        row = {
            "type": "token_usage",
            "scene_id": scene_id,
            "attempt": attempt,
            "session_id": session_id,
            "run_root": str(run_root) if run_root else "",
            "attempt_main": tokens_with_total(attempt_tokens, attempt_cost),
            "scene_usage": usage,
        }
        try:
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError as exc:
            tqdm.write(f"[warn] could not append token usage to {log_path}: {exc}")
        return usage

    def _finish_attempt(
        self,
        scene_id: str,
        status: str,
        error: str,
        session_id: str,
        run_root: Path | None,
        log_path: Path,
        stderr_text: str,
        *,
        rate_limit: bool | None = None,
        rate_limit_until: float = 0.0,
        rate_limit_source: str = "",
        usage: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        is_rate_limit = looks_like_rate_limit(error, stderr_text) if rate_limit is None else rate_limit
        snapshot = self.store.update_scene(
            scene_id,
            status=status,
            session_id=session_id,
            run_root=str(run_root) if run_root else "",
            finished_at=now_iso(),
            last_error=error,
            pid=None,
            log_path=str(log_path),
        )
        self.store.event(
            "attempt_end",
            scene_id,
            status=status,
            session_id=session_id,
            run_root=str(run_root) if run_root else "",
            error=error,
            total_tokens=(usage or {}).get("total_tokens"),
            total_cost_usd=(usage or {}).get("total_cost_usd"),
        )
        return {
            "scene_id": scene_id,
            "status": status,
            "session_id": session_id,
            "run_root": str(run_root) if run_root else "",
            "error": error,
            "log_path": str(log_path),
            "attempts": snapshot.get("attempts"),
            "rate_limit": is_rate_limit,
            "rate_limit_until": rate_limit_until,
            "rate_limit_source": rate_limit_source,
            "usage": usage or {},
        }

    def interrupt_children(self, *, escalate: bool = False) -> None:
        with self._procs_lock:
            procs = list(self.live_procs.items())
        for scene_id, proc in procs:
            if proc.poll() is not None:
                continue
            if escalate:
                print(f"[batch] killing {scene_id} pid={proc.pid}", flush=True)
                proc.kill()
            else:
                print(f"[batch] interrupting {scene_id} pid={proc.pid}", flush=True)
                proc.send_signal(signal.SIGINT)

    def stop_children(self, *, grace: float = CHILD_STOP_GRACE_SEC) -> None:
        """Ensure no CLI outlives a stop request; workers block on its stdout until it exits."""

        deadline = time.time() + grace
        while time.time() < deadline:
            with self._procs_lock:
                alive = [proc for proc in self.live_procs.values() if proc.poll() is None]
            if not alive:
                return
            time.sleep(0.2)
        self.interrupt_children(escalate=True)

    def _wait_for_child(self, proc: subprocess.Popen) -> int:
        """Reap the CLI, escalating to terminate/kill when it ignores the stop request."""

        if not self.stop_event.is_set():
            return proc.wait()
        try:
            return proc.wait(timeout=CHILD_STOP_GRACE_SEC)
        except subprocess.TimeoutExpired:
            proc.terminate()
        try:
            return proc.wait(timeout=CHILD_STOP_GRACE_SEC)
        except subprocess.TimeoutExpired:
            proc.kill()
        return proc.wait()


def _parse_stream_line(line: str) -> dict[str, Any] | None:
    text = line.strip()
    if not text.startswith("{"):
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def lookup_prior_scene(
    batches_dir: Path,
    scene_id: str,
    *,
    exclude_batch: str = "",
) -> dict[str, str]:
    """Find the latest unfinished session/run for a scene, if any.

    A successful latest run is not resumed: the caller should start a new run
    instead of sending ``go`` into an already finished chat.
    """
    empty = {"session_id": "", "run_root": "", "prior_status": ""}
    if not batches_dir.is_dir():
        return empty
    best: dict[str, str] | None = None
    best_mtime = -1.0
    for state_path in batches_dir.glob("*/state.json"):
        if exclude_batch and state_path.parent.name == exclude_batch:
            continue
        try:
            payload = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        scene = (payload.get("scenes") or {}).get(scene_id)
        if not isinstance(scene, dict):
            continue
        session_id = str(scene.get("session_id") or "")
        run_root = str(scene.get("run_root") or "")
        if not session_id and not run_root:
            continue
        mtime = state_path.stat().st_mtime
        if mtime >= best_mtime:
            best_mtime = mtime
            best = {
                "session_id": session_id,
                "run_root": run_root,
                "prior_status": str(scene.get("status") or ""),
            }
    if best is None:
        return empty
    run_path = Path(best["run_root"]) if best["run_root"] else None
    if best["prior_status"] == "success" or layout_finished(run_path):
        return {"session_id": "", "run_root": "", "prior_status": "success"}
    return best


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Claude Code layout-inference MCP skills for many scenes listed in a txt file.",
    )
    parser.add_argument(
        "scenes_path",
        type=Path,
        help=(
            "Txt file with one scene id per line (ScanNet sceneXXXX_XX, S3DIS Area_N_room_K, "
            "or ARKit scene_NNNNNNNN)."
        ),
    )
    parser.add_argument(
        "--dataset",
        choices=DATASETS,
        required=True,
        help="Selects default mesh and refine-prior paths.",
    )
    parser.add_argument(
        "--workers",
        "-j",
        type=int,
        default=1,
        help="Number of parallel Claude Code sessions. Default: 1.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Claude model alias or id. Default: {DEFAULT_MODEL}.")
    parser.add_argument("--effort", default=DEFAULT_EFFORT, help="Claude effort level. Default: high.")
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=DEFAULT_MAX_ATTEMPTS,
        help="Attempts per scene including the first. Default: 3.",
    )
    parser.add_argument(
        "--root-mesh-dir",
        default=None,
        help=(
            "Directory with {scene_id}_aligned.ply. Default: test_aligned_scenes, "
            "s3dis_aligned_scenes, or arkit_aligned_scenes."
        ),
    )
    parser.add_argument(
        "--resume-failed",
        action="store_true",
        help=(
            "Resume unfinished listed scenes with 'go'. "
            "If the latest prior run already succeeded, start a new run instead."
        ),
    )
    parser.add_argument(
        "--batches-dir",
        type=Path,
        default=DEFAULT_BATCHES_DIR,
        help="Directory for batch logs and state. Default: runs_claude_batches.",
    )
    parser.add_argument(
        "--mode",
        choices=("infer", "refine"),
        default="infer",
        help="infer uses /layout-inference-mcp. refine uses /layout-inference-mcp-refine. Default: infer.",
    )
    parser.add_argument(
        "--prior-layout-path",
        default=None,
        help=(
            "Batch JSON keyed by scene_id with 4-corner walls. "
            "With --mode refine, defaults to pred_scannet_synth_model_with_confidences.json, "
            "pred_s3dis_synth_model_with_confidences.json, or pred_arkit_synth_model.json."
        ),
    )
    parser.add_argument(
        "--claude-bin",
        default=None,
        help=(
            "Claude Code executable. Default: CLAUDE_BIN, then PATH, then ~/.local/bin/claude."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv(REPO_ROOT / ".env")
    args = build_parser().parse_args(argv)
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")
    if args.max_attempts < 1:
        raise SystemExit("--max-attempts must be >= 1")
    if args.scenes_path is None:
        raise SystemExit("scenes_path is required")
    if args.prior_layout_path and args.mode != "refine":
        raise SystemExit("--prior-layout-path requires --mode refine")

    try:
        claude_bin = resolve_claude_bin(args.claude_bin)
    except ClaudeBinaryError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"claude: {claude_bin}")
    print(f"proxy: {proxy_status_line()}")
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        print(
            "[warn] ANTHROPIC_API_KEY/ANTHROPIC_AUTH_TOKEN is set; "
            "child Claude processes will unset it so the Claude.ai subscription is used.",
            file=sys.stderr,
        )

    batches_dir = Path(args.batches_dir).expanduser()
    if not batches_dir.is_absolute():
        batches_dir = (Path.cwd() / batches_dir).resolve()
    defaults = dataset_defaults(args.dataset)
    root_mesh_dir = resolve_optional_path(args.root_mesh_dir, defaults["mesh_dir"])

    scene_ids = load_scene_ids(args.scenes_path)
    unexpected = unexpected_scene_ids(scene_ids, args.dataset)
    if unexpected:
        raise SystemExit(
            f"--dataset {args.dataset} but the scene list has other ids: {', '.join(unexpected)}"
        )
    missing_meshes = check_scene_meshes(scene_ids, root_mesh_dir)
    if missing_meshes:
        return 1
    prior_layout_path: Path | None = None
    if args.mode == "refine":
        from tools.layout_prior import LayoutPriorError, resolve_refine_prior_path

        try:
            prior_layout_path = resolve_refine_prior_path(
                scene_ids,
                explicit=args.prior_layout_path,
                repo_root=REPO_ROOT,
                dataset=args.dataset,
            )
        except LayoutPriorError as exc:
            raise SystemExit(str(exc)) from exc
        missing_priors = check_scene_priors(scene_ids, prior_layout_path)
        if missing_priors:
            return 1
    batch_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    store = BatchStore(batches_dir / batch_id)
    store.create(
        {
            "batch_id": batch_id,
            "scenes_path": str(Path(args.scenes_path).resolve()),
            "workers": args.workers,
            "model": args.model,
            "effort": args.effort,
            "max_attempts": args.max_attempts,
            "dataset": args.dataset,
            "root_mesh_dir": str(root_mesh_dir),
            "resume_failed": args.resume_failed,
            "mode": args.mode,
            "prior_layout_path": str(prior_layout_path) if prior_layout_path else "",
            "created_at": now_iso(),
        },
        scene_ids,
        {scene_id: str(mesh_path_for_scene(root_mesh_dir, scene_id)) for scene_id in scene_ids},
    )
    print(f"batch: {batch_id}")
    print(f"dataset: {args.dataset}")
    print(f"scenes: {len(scene_ids)}  workers: {args.workers}")
    print(f"root_mesh_dir: {root_mesh_dir}")
    print(f"model: {args.model}  effort: {args.effort}")
    print(f"mode: {args.mode}")
    if prior_layout_path is not None:
        print(f"prior_layout_path: {prior_layout_path}")
    print(f"state: {store.state_path}")
    print(f"progress: {store.progress_path}")

    jobs: queue.Queue[dict[str, Any] | None] = queue.Queue()
    for scene_id in scene_ids:
        prior = (
            lookup_prior_scene(batches_dir, scene_id, exclude_batch=batch_id)
            if args.resume_failed
            else {"session_id": "", "run_root": ""}
        )
        if args.resume_failed:
            store.update_scene(scene_id, session_id=prior["session_id"], run_root=prior["run_root"])
            if prior["session_id"] or prior["run_root"]:
                print(
                    f"[resume] {scene_id}  session={prior['session_id'] or '-'}  "
                    f"run={prior['run_root'] or '-'}"
                )
            elif prior.get("prior_status") == "success":
                print(f"[resume] {scene_id}  prior run succeeded; starting a new run")
            else:
                print(f"[resume] {scene_id}  no prior session; will start a new chat")
        jobs.put(
            {
                "scene_id": scene_id,
                "attempt": 1,
                "mesh_path": str(mesh_path_for_scene(root_mesh_dir, scene_id)),
                "session_id": prior["session_id"],
                "run_root": prior["run_root"],
            }
        )

    stop_event = threading.Event()
    runner = ClaudeBatchRunner(
        store=store,
        claude_bin=claude_bin,
        model=args.model,
        effort=args.effort,
        max_attempts=args.max_attempts,
        stop_event=stop_event,
        mode=args.mode,
        prior_layout_path=prior_layout_path,
    )

    interrupts = {"count": 0}

    def handle_signal(signum: int, _frame: Any) -> None:
        interrupts["count"] += 1
        if interrupts["count"] == 1:
            print(
                f"[batch] got signal {signum}; stopping our Claude processes only. "
                "Press Ctrl+C again to quit immediately.",
                flush=True,
            )
            stop_event.set()
            runner.interrupt_children()
            return
        print("[batch] second interrupt; killing Claude processes and exiting", flush=True)
        runner.interrupt_children(escalate=True)
        # Worker threads may be blocked inside the CLI's stdout stream, so leave without them.
        os._exit(130)

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    workers = min(args.workers, len(scene_ids))
    terminal_lock = threading.Lock()
    terminal_count = {"done": 0}

    def worker() -> None:
        while True:
            item = jobs.get()
            try:
                if item is None or stop_event.is_set():
                    return
                runner.wait_for_rate_limit(str(item.get("scene_id") or ""))
                if stop_event.is_set():
                    return
                result = runner.run_attempt(item)
                scene_id = str(result["scene_id"])
                status = str(result["status"])
                attempt = int(item["attempt"])
                retryable = status in {"crashed", "incomplete", "blocked"} and attempt < args.max_attempts
                if result.get("rate_limit") and result.get("rate_limit_until"):
                    wait_until = float(result["rate_limit_until"])
                    source = str(result.get("rate_limit_source") or "")
                    runner.note_rate_limit(wait_until, source)
                    remaining = wait_until - time.time()
                    tqdm.write(
                        f"[retry-wait] {scene_id} rate limit; next launch "
                        f"{iso_from_unix(wait_until)} (in {format_duration(remaining)}; source={source})"
                    )
                if stop_event.is_set():
                    return
                if retryable:
                    next_attempt = attempt + 1
                    tqdm.write(
                        f"[retry] {scene_id}  {status} -> attempt {next_attempt}/{args.max_attempts}  "
                        f"session={result.get('session_id') or '-'}  run={result.get('run_root') or '-'}"
                    )
                    store.event("requeue", scene_id, status=status, next_attempt=next_attempt)
                    jobs.put(
                        {
                            "scene_id": scene_id,
                            "attempt": next_attempt,
                            "mesh_path": item["mesh_path"],
                            "session_id": result.get("session_id") or "",
                            "run_root": result.get("run_root") or "",
                        }
                    )
                    return_to_progress = False
                else:
                    return_to_progress = True
                    mark = "ok" if status == "success" else status.upper()
                    usage = result.get("usage") or {}
                    cost = usage.get("total_cost_usd")
                    cost_display = "n/a" if cost is None else f"${cost:.2f}"
                    spent = (
                        f"  tokens={usage.get('total_tokens', 0):,}  cost={cost_display}"
                        if usage
                        else ""
                    )
                    tqdm.write(
                        f"[{mark}] {scene_id}{spent}  run={result.get('run_root') or '-'}  "
                        f"log={result.get('log_path')}"
                    )
                if return_to_progress:
                    with terminal_lock:
                        terminal_count["done"] += 1
                        progress.update(1)
            except Exception:
                scene_id = str((item or {}).get("scene_id") or "?")
                store.update_scene(scene_id, status="crashed", last_error=traceback.format_exc(), pid=None)
                tqdm.write(f"[CRASHED] {scene_id}  worker exception")
                with terminal_lock:
                    terminal_count["done"] += 1
                    progress.update(1)
            finally:
                jobs.task_done()

    print(f"workers: {workers}", flush=True)
    print(f"watch progress: {store.progress_path}", flush=True)
    threads = [threading.Thread(target=worker, name=f"claude-worker-{index}", daemon=True) for index in range(workers)]
    with tqdm(total=len(scene_ids), desc="scenes", unit="scene", dynamic_ncols=True) as progress:
        for thread in threads:
            thread.start()
        all_jobs_done = threading.Event()

        def wait_for_jobs() -> None:
            jobs.join()
            all_jobs_done.set()

        threading.Thread(target=wait_for_jobs, name="claude-join", daemon=True).start()
        # Workers abandon queued scenes on stop, so the queue never drains and jobs.join() would
        # block forever; poll instead so a single Ctrl+C returns the terminal.
        while not all_jobs_done.wait(timeout=0.2):
            if stop_event.is_set():
                runner.stop_children()
                break
        for _ in threads:
            jobs.put(None)
        for thread in threads:
            thread.join(timeout=WORKER_JOIN_TIMEOUT_SEC)

    scenes = store.state["scenes"]
    ordered = list(scenes)
    failed = [scene_id for scene_id in ordered if scenes[scene_id].get("status") != "success"]
    print()
    print(f"finished {len(ordered) - len(failed)}/{len(ordered)} scenes")
    print(f"state: {store.state_path}")
    print(f"progress: {store.progress_path}")
    if failed:
        print(f"unfinished ({len(failed)}): {', '.join(failed)}")
        if os.environ.get("WLA_OPENAI_BACKEND") == "1":
            print("Resume with the original run_agent.py command and --resume-failed.")
            return 1
        resume_cmd = (
            f"python {Path(__file__).name} --dataset {args.dataset} --resume-failed {args.scenes_path} -j {args.workers}"
        )
        if args.root_mesh_dir:
            resume_cmd += f" --root-mesh-dir {root_mesh_dir}"
        if args.mode == "refine" and prior_layout_path is not None:
            resume_cmd += f" --mode refine --prior-layout-path {prior_layout_path}"
        print(f"resume with: {resume_cmd}")
        return 1
    print("unfinished: none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
