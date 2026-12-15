"""Run both WLA entry points against an offline Responses API fixture."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
SCENE = "scene9990_00"
ENDPOINTS = [([0, 0], [3, 0]), ([3, 0], [3, 3]), ([3, 3], [0, 3]), ([0, 3], [0, 0])]


def fixture(root):
    mesh = root / f"{SCENE}_aligned.ply"
    vertices = [(x, y, z) for z in (0, 3) for x, y in ([0, 0], [3, 0], [3, 3], [0, 3])]
    faces = [(0, 1, 2), (0, 2, 3)]
    for i in range(4):
        next_vertex = (i + 1) % 4
        faces.extend([(i, next_vertex, next_vertex + 4), (i, next_vertex + 4, i + 4)])
    mesh.write_text(
        "ply\nformat ascii 1.0\nelement vertex 8\nproperty float x\nproperty float y\nproperty float z\n"
        f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n"
        + "".join(" ".join(map(str, v)) + "\n" for v in vertices)
        + "".join("3 " + " ".join(map(str, face)) + "\n" for face in faces)
    )
    scenes = root / "scenes.txt"
    scenes.write_text(SCENE + "\n")
    prior = root / "prior.json"
    prior.write_text(json.dumps({SCENE: {"walls": [[[*p, z] for z in (0, 3) for p in (a, b)]
                                                   for a, b in ENDPOINTS], "confidences": [0.99] * 4}}))
    return scenes, prior


def read_json(text):
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return {}


class MockResponses(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        try:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.path == "/v1/responses"
            response = self.reply(request)
            self.respond(200, response)
        except Exception as error:
            self.server.errors.append(repr(error))
            self.respond(400, {"error": {"message": "Invalid WLA test request", "code": "test_fixture_error"}})

    def respond(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def reply(self, request):
        assert request["store"] is False
        assert request["model"] == "gpt-6.1-sol"
        assert "reasoning.encrypted_content" in request["include"]
        history = request["input"]
        prompt = next(m["content"] for m in history if m.get("role") == "user")
        tool_names = {t["name"] for t in request["tools"]}
        calls = {m["call_id"]: m["name"] for m in history if m.get("type") == "function_call"}
        outputs = {calls[m["call_id"]]: m["output"] for m in history if m.get("type") == "function_call_output"}
        if calls:
            assert any(m.get("encrypted_content") == "mock-context" for m in history)

        if prompt.startswith("Read each room-view image"):
            assert tool_names == {"Read"}
            assert request["instructions"]
            self.server.review_seen = True
            if "Read" not in outputs:
                return self.response([self.call("Read", file_path=re.search(r"^Image: (.+)$", prompt, re.M)[1])])
            self.assert_image(outputs["Read"])
            rid = re.search(r"^Render id: (.+)$", prompt, re.M)[1]
            review = {"render_id": rid, "answer": "unclear", "confidence": 0.2, "recommendation": "needs_another_view"}
            return self.response([self.text(json.dumps({"reviews": [review]}))])

        assert request["reasoning"]["effort"] == "high"
        assigned_run = re.search(r"^run_root: (.+)$", prompt, re.M)
        if assigned_run:
            assert "create_layout_run" not in tool_names and "render_room_view" not in tool_names
            if "resume_layout_run" not in outputs:
                return self.response([self.call("resume_layout_run", run_root=assigned_run[1])])
            assert read_json(outputs["resume_layout_run"])["phase"] == "fix_prior"
            self.server.phase2_seen = True
            return self.response([self.call("finish_layout")])

        mesh = re.search(r"^mesh_path: (.+)$", prompt, re.M)[1]
        prior = re.search(r"^prior_layout_path: (.+)$", prompt, re.M)
        if "create_layout_run" not in outputs:
            arguments = {"mesh_path": mesh}
            if prior:
                arguments["prior_layout_path"] = prior[1]
            return self.response([self.call("create_layout_run", **arguments)])
        run = read_json(outputs["create_layout_run"])["run_root"]
        if prior:
            self.server.phase1_seen = True
            return self.response([self.call("finish_layout")])

        assert "You are LayoutAgent" in request["instructions"]
        if "render_topdown_view" not in outputs:
            return self.response([self.call("render_topdown_view", grid=True, remove_ceiling=False)])
        if "Read" not in outputs:
            render = read_json(outputs["render_topdown_view"])
            assert render.get("artifacts"), render
            path = next(p for p in render["artifacts"] if p.endswith(".png"))
            return self.response([self.call("Read", file_path=path)])
        self.assert_image(outputs["Read"])
        if "render_room_view" not in outputs:
            return self.response([self.call("render_room_view", question="Is the wall visible?",
                                           position=[1.5, 1.5], heading_degrees=45)])
        assert "independent_review" in read_json(outputs["render_room_view"])["result"]
        if not any(m.get("content") == "go" for m in history):
            return self.response([self.text("Pausing after the visual check.")])
        assert any("MCP workspace restored" in str(m.get("content", "")) and run in m["content"] for m in history)
        self.server.resume_seen = True
        if "record_wall_evidence" not in outputs:
            evidence = {"source": "render_topdown_view", "note": "Wall in the room fixture", "coordinates": {}}
            return self.response([
                self.call("record_wall_evidence", wall_id=f"wall_{i}", status="accepted", confidence=0.95,
                          confidence_note="Test fixture wall", evidence={**evidence, "coordinates": {"endpoints": [a, b]}},
                          best_estimate={"left": a, "right": b, "z_min": 0, "z_max": 3})
                for i, (a, b) in enumerate(ENDPOINTS)
            ])
        return self.response([self.call("finish_layout")])

    @staticmethod
    def assert_image(output):
        assert any(part["type"] == "input_image" and part["image_url"].startswith("data:image/png;base64,")
                   for part in output)

    @staticmethod
    def call(name, **arguments):
        return dict(type="function_call", call_id=f"call_{uuid4().hex}", name=name, arguments=json.dumps(arguments))

    @staticmethod
    def text(value):
        return dict(type="message", id=f"msg_{uuid4().hex}", role="assistant", status="completed",
                    content=[dict(type="output_text", text=value, annotations=[])])

    @staticmethod
    def response(output):
        reasoning = dict(type="reasoning", id=f"rs_{uuid4().hex}", summary=[], encrypted_content="mock-context")
        return dict(id=f"resp_{uuid4().hex}", object="response", created_at=1,
                    model="gpt-6.1-sol", status="completed", output=[reasoning, *output],
                    usage=dict(input_tokens=100, input_tokens_details={"cached_tokens": 20}, output_tokens=10,
                               output_tokens_details={"reasoning_tokens": 5}, total_tokens=110))


class OpenAIBackendTest(unittest.TestCase):
    def test_infer_resume_and_refine_handoff(self):
        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), MockResponses) as server:
            work = Path(tmp)
            agent = work / "agent"
            shutil.copytree(ROOT, agent, ignore=shutil.ignore_patterns(
                ".env", ".venv", "__pycache__", "data", "runs_claude*", "runs_openai_batches", "batches",
                "eval_results", "artifacts", "settings.local.json"))
            scenes, prior = fixture(work)
            server.errors = []
            server.review_seen = server.phase1_seen = server.phase2_seen = server.resume_seen = False
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            env = {**os.environ, "OPENAI_API_KEY": "offline-test-placeholder",
                   "OPENAI_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
                   "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}
            try:
                for mode in ("infer", "refine"):
                    cmd = [sys.executable, "run_agent.py", mode, "scannet", "--backend", "openai",
                           "--ply-dir", str(work), "--scenes", str(scenes)]
                    if mode == "refine":
                        cmd.extend(["--prior", str(prior)])
                    result = subprocess.run(cmd, cwd=agent, env=env, capture_output=True, text=True, timeout=200)
                    state_file, = (agent / "runs_openai_batches" / mode).glob("*/state.json")
                    row = json.loads(state_file.read_text())["scenes"][SCENE]
                    self.assertEqual((result.returncode, row["status"]), (0, "success"),
                                     (row, server.errors, result.stdout, result.stderr))
                    run_root = Path(row["run_root"])
                    self.assertEqual(json.loads((run_root / "artifacts/final_walls.json").read_text())["wall_count"], 4)
                    if mode == "refine":
                        self.assertEqual(json.loads((run_root / "run_state.json").read_text())["phase"], "done")
                self.assertTrue(server.review_seen and server.resume_seen and server.phase1_seen and server.phase2_seen)
                self.assertEqual(server.errors, [])
            finally:
                server.shutdown()
                worker.join()


if __name__ == "__main__":
    unittest.main()
