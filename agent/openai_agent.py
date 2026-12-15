"""Run a WLA agent or room-view reviewer through the OpenAI Responses API."""

from __future__ import annotations

import argparse
import asyncio
import base64
from contextlib import AsyncExitStack
from datetime import timedelta
import json
import mimetypes
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from uuid import UUID, uuid4

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import APIStatusError, AsyncOpenAI

ROOT = Path(__file__).resolve().parent
INFER_SKILL = ROOT / ".claude/skills/layout-inference-mcp/SKILL.md"
SESSION_DIR = ROOT / "runs_openai_batches/.sessions"
READ = {
    "type": "function",
    "name": "Read",
    "description": "Read an image or text file from the active WLA workspace or its render artifacts.",
    "parameters": {
        "type": "object",
        "properties": {"file_path": {"type": "string"}},
        "required": ["file_path"],
        "additionalProperties": False,
    },
    "strict": True,
}


def emit(event):
    print(json.dumps(event, ensure_ascii=False), flush=True)


def prompt_path(prompt, label):
    match = re.search(rf"^{label}: (.+)$", prompt, re.M)
    return Path(match[1]).expanduser().resolve() if match else None


def attach_file(path):
    media = mimetypes.guess_type(path)[0]
    if media in {"image/png", "image/jpeg", "image/webp", "image/gif"}:
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        return [{"type": "input_image", "image_url": f"data:{media};base64,{data}", "detail": "high"}]
    if path.suffix.lower() in {".md", ".txt", ".json"}:
        return path.read_text(encoding="utf-8")
    raise ValueError("Read supports image, Markdown, text and JSON files")


class LayoutTools:
    """Expose the batch's MCP tools and the same separate image-reading step."""

    def __init__(self, namespace, client, original_prompt, disallowed, run_root=None):
        self.namespace = namespace
        self.client = client
        self.mesh = prompt_path(original_prompt, "mesh_path")
        self.prior = prompt_path(original_prompt, "prior_layout_path")
        self.expected_root = run_root or prompt_path(original_prompt, "run_root")
        self.run_root = None
        self.disallowed = disallowed
        self.tools = {}

    async def list_tools(self):
        listed = await self.client.list_tools()
        self.tools = {
            tool.name: {
                "type": "function", "name": tool.name, "description": tool.description or "",
                "parameters": tool.inputSchema, "strict": False,
            }
            for tool in listed.tools
            if tool.name not in self.disallowed and self.qualified_name(tool.name) not in self.disallowed
        }
        if "Read" not in self.disallowed:
            self.tools["Read"] = READ
        return list(self.tools.values())

    def qualified_name(self, name):
        return name if name == "Read" else f"mcp__{self.namespace}__{name}"

    async def call(self, name, arguments):
        if name not in self.tools:
            raise ValueError(f"Tool {name!r} is unavailable in this phase")
        if name == "create_layout_run":
            mesh = Path(arguments.get("mesh_path", "")).expanduser().resolve()
            prior = arguments.get("prior_layout_path")
            prior = Path(prior).expanduser().resolve() if prior else None
            if self.expected_root or mesh != self.mesh or prior != self.prior or arguments.get("predictions_path"):
                raise ValueError("Use the assigned mesh and prior to create one layout run")
            timestamp = arguments.get("timestamp")
            if timestamp and not re.fullmatch(r"\d{8}_\d{6}", timestamp):
                raise ValueError("Use a timestamp in YYYYMMDD_HHMMSS format")
        elif name == "resume_layout_run":
            if Path(arguments.get("run_root", "")).expanduser().resolve() != self.expected_root:
                raise ValueError("Resume the run assigned to this scene")
        elif self.run_root is None:
            raise ValueError("Create or resume the assigned layout run first")

        if name == "Read":
            path = Path(arguments.get("file_path", "")).expanduser().resolve()
            if not any(path.is_relative_to(self.run_root / folder) for folder in ("workspace", "artifacts")):
                raise ValueError("Read is limited to the active run's workspace and artifacts")
            if "render_room_view" in path.name:
                raise ValueError("Use the independent review returned by render_room_view")
            return attach_file(path), {}

        result = await self.client.call_tool(name, arguments)
        output = "\n".join(block.text for block in result.content if block.type == "text")
        try:
            payload = json.loads(output)
        except ValueError:
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        if name in {"create_layout_run", "resume_layout_run"} and not result.isError and payload.get("run_root"):
            self.run_root = Path(payload["run_root"]).resolve()
            self.expected_root = self.run_root
        return output, payload


class ReviewTools:
    """The reviewer sees only the images listed by the WLA room-view tool."""

    def __init__(self, prompt, image_dirs):
        roots = [Path(directory).resolve() for directory in image_dirs]
        self.paths = {Path(name).resolve() for name in re.findall(r"^Image: (.+)$", prompt, re.M)}
        if not self.paths or any(not any(p.is_relative_to(root) for root in roots) for p in self.paths):
            raise ValueError("Reviewer images must be in the supplied artifact directories")

    async def list_tools(self):
        return [READ]

    def qualified_name(self, name):
        return name

    async def call(self, name, arguments):
        path = Path(arguments.get("file_path", "")).expanduser().resolve()
        if name != "Read" or path not in self.paths:
            raise ValueError("Reviewer Read is limited to the listed images")
        return attach_file(path), {}


def save_session(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            json.dump(state, file, ensure_ascii=False)
            file.flush()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def usage_totals():
    return dict(input_tokens=0, output_tokens=0, cache_read_input_tokens=0, cache_creation_input_tokens=0)


async def model_loop(client, args, gateway, state, path, result):
    tools = await gateway.list_tools()
    stream = args.output_format == "stream-json"
    if stream:
        emit(dict(type="system", subtype="init", session_id=result["session_id"], model=args.model,
                  tools=[gateway.qualified_name(t["name"]) for t in tools], provider="openai"))

    messages = state["messages"]
    if isinstance(gateway, LayoutTools) and args.resume and gateway.expected_root:
        # A resumed conversation starts a fresh MCP process and must rebind its workspace.
        output, payload = await gateway.call("resume_layout_run", {"run_root": str(gateway.expected_root)})
        if not gateway.run_root:
            raise RuntimeError("Could not restore the saved MCP workspace")
        messages.append({"role": "user", "content": f"MCP workspace restored. Current tool state:\n{output}"})
        if stream:
            emit(dict(type="system", subtype="workspace_restored", run_root=payload["run_root"]))
    messages.append({"role": "user", "content": args.prompt})
    if path:
        save_session(path, state)

    instructions = args.system_prompt
    if not instructions and isinstance(gateway, LayoutTools) and gateway.namespace == "layout-agent-tools":
        instructions = INFER_SKILL.read_text(encoding="utf-8").split("---", 2)[2].strip()

    request = dict(model=args.model, tools=tools, store=False, include=["reasoning.encrypted_content"])
    if instructions:
        request["instructions"] = instructions
    if args.effort:
        request["reasoning"] = {"effort": args.effort}
    while True:
        response = await client.responses.create(input=messages, **request)
        result["num_turns"] = result.get("num_turns", 0) + 1
        if response.usage:
            details = response.usage.input_tokens_details
            cached = details.cached_tokens if details else 0
            result["usage"]["input_tokens"] += response.usage.input_tokens - cached
            result["usage"]["cache_read_input_tokens"] += cached
            result["usage"]["output_tokens"] += response.usage.output_tokens
        if response.status != "completed":
            details = response.incomplete_details
            raise RuntimeError(f"OpenAI response {response.status}: {details.reason if details else 'no detail'}")
        messages.extend(item.model_dump(mode="json", exclude_none=True) for item in response.output)
        calls = [item for item in response.output if item.type == "function_call"]
        if not calls:
            if path:
                save_session(path, state)
            return response.output_text

        for call in calls:
            name = gateway.qualified_name(call.name)
            try:
                arguments = json.loads(call.arguments)
                if not isinstance(arguments, dict):
                    raise ValueError("Tool arguments must be an object")
                if stream:
                    emit(dict(type="assistant", message={"content": [
                        {"type": "tool_use", "id": call.call_id, "name": name, "input": arguments}]}))
                output, payload = await gateway.call(call.name, arguments)
            except (OSError, ValueError, TypeError) as error:
                output, payload = json.dumps({"error": str(error)}), {}
            messages.append({"type": "function_call_output", "call_id": call.call_id, "output": output})
            if isinstance(gateway, LayoutTools) and gateway.run_root:
                state["run_root"] = str(gateway.run_root)
            if stream:
                content = output if isinstance(output, str) else "Image returned by Read"
                event = dict(type="user", message={"content": [
                    {"type": "tool_result", "tool_use_id": call.call_id, "content": content}]})
                if payload.get("run_root"):
                    event["run_root"] = payload["run_root"]
                emit(event)
            if call.name == "finish_layout" and (payload.get("walls_json") or {}).get("status") == "success":
                return "finish_layout completed successfully"
        if path:
            save_session(path, state)


async def run(args, result):
    async with AsyncExitStack() as stack:
        client = await stack.enter_async_context(AsyncOpenAI())
        path = None
        state = {"model": args.model, "prompt": args.prompt, "messages": []}
        if args.mcp_config:
            path = SESSION_DIR / f"{result['session_id']}.json"
            if args.resume:
                state = json.loads(path.read_text(encoding="utf-8"))
                if state["model"] != args.model:
                    raise ValueError("Resume the OpenAI session with its original model")
            config = json.loads(Path(args.mcp_config).read_text(encoding="utf-8"))["mcpServers"]
            (name, server), = config.items()
            parameters = StdioServerParameters(command=server["command"], args=server.get("args", []),
                                               env={**os.environ, **server.get("env", {})}, cwd=str(ROOT))
            streams = await stack.enter_async_context(stdio_client(parameters))
            mcp = await stack.enter_async_context(ClientSession(*streams, read_timeout_seconds=timedelta(minutes=10)))
            await mcp.initialize()
            assigned_run = os.environ.get("WLA_OPENAI_RUN_ROOT") or state.get("run_root")
            gateway = LayoutTools(name, mcp, state["prompt"], set((args.disallowedTools or "").split(",")),
                                  Path(assigned_run).resolve() if assigned_run else None)
        else:
            gateway = ReviewTools(args.prompt, args.add_dir)
        return await model_loop(client, args, gateway, state, path, result)


def error_detail(error):
    if isinstance(error, APIStatusError):
        label = "rate_limit" if error.status_code == 429 else "API error"
        return f"OpenAI {label}: HTTP {error.status_code} ({error.code or 'unknown'})"
    if isinstance(error, ExceptionGroup):
        return "; ".join(error_detail(child) for child in error.exceptions)
    # SDK exception messages can contain credentials or a request body.
    if isinstance(error, (RuntimeError, ValueError, OSError)):
        return str(error)
    return type(error).__name__


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", dest="prompt", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-format", choices=("json", "stream-json"), required=True)
    for name in ("mcp-config", "system-prompt", "resume", "session-id", "effort", "name",
                 "permission-mode", "allowedTools", "disallowedTools"):
        parser.add_argument("--" + name)
    parser.add_argument("--add-dir", action="append", default=[])
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--strict-mcp-config", action="store_true")
    args = parser.parse_args()
    session = str(UUID(args.resume or args.session_id)) if args.resume or args.session_id else str(uuid4())
    result = dict(type="result", subtype="success", is_error=False, session_id=session,
                  total_cost_usd=None, model=args.model, provider="openai", usage=usage_totals())
    try:
        result["result"] = asyncio.run(run(args, result))
    except (Exception, KeyboardInterrupt) as error:
        result.update(subtype="error_during_execution", is_error=True, result=error_detail(error))
    emit(result)
    return int(result["is_error"])


if __name__ == "__main__":
    raise SystemExit(main())
