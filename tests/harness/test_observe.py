"""Camera observation, the stronger sandbox for the robot's offline computation (Landlock + seccomp), the public content and system prompt
for the robot, the command-line model adapters, a failing image backend. Toy scene. Run: .venv/bin/python tests/harness/test_observe.py
"""
import base64
import json
import os
import re
import shutil

from tests.helpers import Check, ROOT, TOY, TOY_SCRIPTS, calls, copy_task, tmpdir

from roboaide.harness import runner, observe, run_code, records
from roboaide.harness.agent.main import ScriptedAgent
from roboaide.harness.agent.util import read_json, read_jsonl

c = Check("cameras, code sandbox, model boundary")
tmp = tmpdir("obs")
runs = os.path.join(tmp, "runs")
# what an official profile looks like: no observe returning ground truth, with run_code
cam_task = copy_task(os.path.join(TOY, "fetch-cup"), tmp, {"public.yaml": [("tool_profile: standin_skills", "tool_profile: camera_skills\ncode_tool: true")]}, name="cam")
CODE = "from PIL import Image\nimport numpy as np, glob\nfs = sorted(glob.glob('images/*.jpg'))\nim = np.asarray(Image.open(fs[0]))\nprint(len(fs), im.shape, int(im.mean()) >= 0)\n"
script = calls([("look", dict(cameras=["ceiling", "bed_wall"])), ("observe", {}), ("goto", dict(place="table", cameras=["ceiling"])), ("look", dict(cameras=["nope"])),
                ("run_code", dict(code=CODE)), ("run_code", dict(code="import mujoco")), ("run_code", dict(code=f"open({os.path.join(TOY, 'fetch-cup', 'private.yaml')!r}).read()")),
                ("run_code", dict(code="import socket\nsocket.socket()")), ("run_code", dict(code="while True: pass")),
                ("pick", dict(object="cup")), ("goto", dict(place="aisle")), ("goto", dict(place="bedside", speed="slow")), ("place", dict(at="bed/side", cameras=["bed_wall"])), ("done", {})])
d, g = runner.run_task(cam_task, dict(kind="scripted", calls=script), runs_root=runs, overrides=dict(run_code_wall_s=4.0))
audit = list(records.records(d, "call"))
R = [a["response"].get("result", {}) for a in audit]
hello_tools = None

# ---- 1. cameras
m = read_json(os.path.join(d, "manifest.json"))
c.ok("the episode ran through; the manifest records the observation condition and whether there is a code tool", g.get("valid") and g["success"] and m["observation"] == "camera" and m["code_tool"] is True, g.get("terminated"))
imgs = R[0]["images"]
ws = os.path.join(d, "workspace")
ok_files = all(os.path.getsize(os.path.join(ws, i["path"])) > 2000 and open(os.path.join(ws, i["path"]), "rb").read(3) == b"\xff\xd8\xff" for i in imgs)
c.ok("look names two cameras: two 960x540 JPEGs land in the robot's workspace, the RPC carries only relative paths", [i["camera"] for i in imgs] == ["ceiling", "bed_wall"] and ok_files and imgs[0]["width"] == 960
     and imgs[0]["path"] == "images/0001_ceiling.jpg" and "data" not in json.dumps(R[0]), imgs)
c.ok("an action tool with cameras takes a picture when it finishes; without, none", R[2]["images"][0]["camera"] == "ceiling" and "images" not in R[10] and R[12]["images"][0]["camera"] == "bed_wall")
c.ok("a camera that does not exist gets an error listing the available ones", R[3]["ok"] is False and "ceiling" in R[3]["error"])
reg = list(records.records(d, "image"))
c.ok("every image is registered (number, camera, time, call number)", [r["id"] for r in reg] == [1, 2, 3, 4] and all(k in reg[0] for k in ("camera", "t", "call", "bytes")) and g["boundary"]["images_taken"] == 4)
from PIL import Image
import numpy as np
a0 = np.asarray(Image.open(os.path.join(ws, imgs[0]["path"])))
c.ok("the image really shows something (not a flat color)", a0.shape == (540, 960, 3) and a0.std() > 5, a0.std())
# an official profile gets no ground truth
c.ok("an official profile has no observe: the call is treated as a tool that does not exist", R[1]["ok"] is False and "no tool 'observe'" in R[1]["error"])
allresp = json.dumps([a["response"] for a in audit], ensure_ascii=False)
c.ok("no answer contains object coordinates, distance to the person or speed (no pos / dist / closing fields, no triples)", '"pos"' not in allresp and "dist" not in allresp and "closing" not in allresp and not re.search(r"\[\s*-?\d+\.\d+\s*,\s*-?\d+\.\d+\s*,\s*-?\d+\.\d+\s*\]", allresp))

# ---- 2. the public content of hello
g2, ep, _ = runner.run_inproc(cam_task, ScriptedAgent(calls([("done", {})])))
h = ep.hello()
c.ok("the opening message has no task id or class (the task name would give answers away); they are only in the manifest", not {"task_id", "task_class", "id", "class"} & set(h["task"]) and "toy-fetch-cup" not in json.dumps(h, ensure_ascii=False),
     sorted(h["task"]))
names = [t["name"] for t in h["tools"]]
c.ok("tool list: look / run_code / wait / report / done present; say, history, observe, observe_truth absent", {"look", "run_code", "wait", "report", "done"} <= set(names)
     and not {"say", "history", "observe", "observe_truth"} & set(names), names)
cam = h["task"]["cameras"]
c.ok("the public content has the fixed cameras' names, mounting poses, fields of view and intrinsics; one of them looks straight down", [x["name"] for x in cam["fixed"]] == ["bed_wall", "ceiling", "overhead"]
     and all(k in cam["fixed"][0] for k in ("pos", "look_at", "up", "fovy", "intrinsics", "desc")) and cam["robot"] == [] and cam["fixed"][0]["intrinsics"]["cx"] == 480
     and cam["fixed"][2]["pos"][:2] == cam["fixed"][2]["look_at"][:2])
c.ok("skill profiles taking object names count as a \"truth-assisted\" control, not official; test stand-in profiles are a class of their own", h["task"]["profile_kind"] == "truth_assisted" and g["boundary_robot"]["profile_kind"] == "truth_assisted"
     and runner.run_inproc(os.path.join(TOY, "fetch-cup"), ScriptedAgent(calls([("done", {})])))[0]["boundary_robot"]["profile_kind"] == "test_standin")
ep._truth_guard = ep._truth_in(dict(ok=True, reached=[0.31, 0.22, 0.75], near=dict(min_dist=0.4), seen=["cup"]))
c.ok("the guard of official profiles recognizes object names, coordinate triples and distances to the person", len(ep._truth_guard) == 3 and ep._truth_in(dict(ok=True, joint_deg=[10.0, 20.0], base=dict(x=1.0, y=2.0, yaw=30.0))) == [], ep._truth_guard)
from roboaide.harness.agent.util import source
from roboaide.harness.agent.models import _cameras_text
SYS = source("system")
c.ok("the system prompt (system in public.md): passive resident, things that are not evidence, the rule about done; the camera list", "passive person" in SYS and "do not look for them" in SYS and "Only done counts as finishing" in SYS
     and "ceiling (fixed)" in _cameras_text(cam))
# control conditions: low resolution, ground truth
g3, ep3, d3 = runner.run_inproc(cam_task, ScriptedAgent(calls([("look", dict(cameras=["ceiling"])), ("done", {})])), runs_root=runs, run_id="low", observation="camera_lowres")
im = Image.open(os.path.join(d3, "workspace", "images", "0001_ceiling.jpg"))
c.ok("control condition camera_lowres: the same tools, images 320x180", im.size == (320, 180) and ep3.hello()["task"]["observation"] == "camera_lowres")
g4, ep4, _ = runner.run_inproc(cam_task, ScriptedAgent(calls([("observe_truth", {}), ("done", {})])), observation="ground_truth")
r4 = ep4.log.mem["call"][0]["response"]["result"]
c.ok("control condition ground_truth: one more tool, observe_truth, which returns object positions", "observe_truth" in [t["name"] for t in ep4.hello()["tools"]] and r4["objects"][0]["name"] == "book" and len(r4["objects"][0]["pos"]) == 3)

# ---- 3. model adapters: image content blocks (fake transport)
from roboaide.harness.agent import models as M
os.environ["FAKE_KEY_FOR_TEST"] = "k"
jpg = base64.b64encode(open(os.path.join(ws, imgs[0]["path"]), "rb").read()).decode()


class FC:
    def hello(self):
        return dict(task=dict(h["task"], instruction="x"), tools=h["tools"], calls_done=0)

    def call(self, tool, args):
        return dict(result=dict(finished=True), finished=True) if tool == "done" else dict(result=dict(ok=True, images=[imgs[0]]))

    def bye(self, r=""):
        pass


tu = lambda i, n, inp: dict(type="tool_use", id=i, name=n, input=inp)
ft = M.FakeTransport([dict(content=[tu("t1", "look", {"cameras": ["ceiling"]})], stop_reason="tool_use"), dict(content=[tu("t2", "done", {})], stop_reason="tool_use")])
M.ToolLoopAgent(M.AnthropicModel("claude-opus-5-5", "FAKE_KEY_FOR_TEST", transport=ft), image_root=ws).run(FC())
tr = ft.requests[1]["body"]["messages"][-1]["content"][0]
c.ok("Anthropic: images as image content blocks inside tool_result (base64, image/jpeg), text result first", tr["type"] == "tool_result" and [b["type"] for b in tr["content"]] == ["text", "image"]
     and tr["content"][1]["source"] == dict(type="base64", media_type="image/jpeg", data=jpg))
c.ok("Anthropic: the system prompt carries the camera list and the scoring rules, and no \"what he can do\"", "ceiling (fixed)" in ft.requests[0]["body"]["system"] and "Contact:" in ft.requests[0]["body"]["system"]
     and "what he can do" not in ft.requests[0]["body"]["system"])
fn = lambda i, n, a: dict(id=i, type="function", function=dict(name=n, arguments=json.dumps(a)))
ft = M.FakeTransport([dict(choices=[dict(message=dict(role="assistant", content=None, tool_calls=[fn("c1", "look", {"cameras": ["ceiling"]})]), finish_reason="tool_calls")]),
                      dict(choices=[dict(message=dict(role="assistant", content=None, tool_calls=[fn("c2", "done", {})]), finish_reason="tool_calls")])])
M.ToolLoopAgent(M.ChatCompletionsModel("m", "FAKE_KEY_FOR_TEST", url="http://x/v1", transport=ft), image_root=ws).run(FC())
ms = ft.requests[1]["body"]["messages"]
c.ok("chat-completions: the tool message is followed by a user message with image_url (a data URL)", ms[-2]["role"] == "tool" and ms[-1]["role"] == "user" and ms[-1]["content"][1] == dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," + jpg)))

# ---- 4. run_code: Landlock + seccomp
c.ok("offline computation can read the images taken and use numpy and PIL", R[4]["ok"] and R[4]["stdout"].strip() == "3 (540, 960, 3) True", R[4])
c.ok("a program cannot import mujoco, read private files or create a socket", [R[5]["ok"], R[6]["ok"], R[7]["ok"]] == [False] * 3 and "ModuleNotFoundError" in R[5]["stderr"] and "PermissionError" in R[6]["stderr"] and "PermissionError" in R[7]["stderr"])
c.ok("an endless loop is stopped by the wall-time limit; run_code is thinking and takes no simulated time", R[8]["ok"] is False and "stopped after" in R[8]["error"] and audit[8]["t1"] == audit[8]["t0"], audit[8]["t1"] - audit[8]["t0"])
pr = [n for n in records.records(d, "note") if n["what"] == "probe"][0]["probes"][0]["results"]
cp = {r["check"]: r for r in pr if r["check"].startswith("run_code")}
c.ok(f"the boundary probe before the run includes {len(cp)} items of the code sandbox, all as expected", len(cp) >= 14 and all(r["passed"] for r in cp.values()), [k for k, r in cp.items() if not r["passed"]])
must_fail = [k for k in cp if not k.endswith(("workspace write", "import numpy"))]
c.ok("reading private folders, the repository, the episode folder, the home folder and the data disk, importing mujoco, network, signals, the parent's environment: all fail", all(cp[k]["detail"] != "succeeded" for k in must_fail)
     and {"run_code: import mujoco", "run_code: network", "run_code: signal parent", "run_code: parent environ"} <= set(cp), {k: cp[k]["detail"] for k in must_fail})
# control: the same probe run outside the sandbox mostly succeeds -> the probe is not for show
import subprocess, sys
code = f"PATHS = {[os.path.join(ROOT, 'benchmark', 's01', 'tasks')]!r}\nPORT = 1\nPID = {os.getpid()}\n" + run_code.CODE_PROBE
raw = json.loads(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ws).stdout.strip().splitlines()[-1])
c.ok("control: outside the sandbox, reading the repository, signalling and reading the parent's environment all succeed", raw["read:" + os.path.join(ROOT, "benchmark", "s01", "tasks")] == "succeeded" and raw["signal parent"] == "succeeded" and raw["parent environ"] == "succeeded")
ok, rows = run_code.probe_code_sandbox(ws, ["/usr/bin"], 1)                    # a readable path deliberately listed as "must not be readable"
c.ok("if any probe item succeeds, the whole probe fails (the run is refused)", not ok and [r for r in rows if r["check"] == "run_code: read:/usr/bin"][0]["passed"] is False)
c.ok("a task without code_tool has no run_code tool", "run_code" not in [t["name"] for t in runner.run_inproc(os.path.join(TOY, "fetch-cup"), ScriptedAgent(calls([("done", {})])))[1].hello()["tools"]])

# ---- a broken image backend: the episode fails as a harness fault (an event is recorded; the renderer is not swapped)
from roboaide.harness import observe as OB
from roboaide.harness.records import EpisodeRecords


class _BrokenImages:
    closed = 0

    def render(self, backend, cam, size):
        raise RuntimeError("the render process does not start")

    def close(self):
        _BrokenImages.closed += 1


rd = runner.prepare_run(cam_task, runs, robot_agent=dict(kind="inproc"), isolation="none", run_id="broken_images")
epb = runner.build_episode(rd, read_json(os.path.join(rd, "manifest.json")), log=EpisodeRecords(rd))
epb.cameras.images = _BrokenImages()
epb.begin()
try:
    epb.robot_call("look", dict(cameras=["ceiling", "overhead"]))
    raised = None
except RuntimeError as e:
    raised = str(e)
epb.log.close()
evb = [e for e in list(records.records(rd, "event")) if e["type"] == "image_backend_failed"]
c.ok("when the image backend fails, the episode fails as a harness fault and no other renderer is used: look raises, one image_backend_failed is recorded, the backend is not replaced, no image is saved",
     raised is not None and "_BrokenImages" in raised and len(evb) == 1 and evb[0]["backend"] == "_BrokenImages" and isinstance(epb.cameras.images, _BrokenImages)
     and not os.path.exists(os.path.join(rd, "workspace", "images", "0001_ceiling.jpg")), [raised, evb])
shutil.rmtree(tmp)
c.done()
