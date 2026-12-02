"""Isolation: the boundary probe, environment cleanup, the path jail, no private content in messages to the robot. Toy scene, multiprocess. Run: .venv/bin/python tests/harness/test_isolation.py"""
import json
import os
import shutil
import socket
import subprocess
import sys

from tests.helpers import Check, ROOT, TOY, TOY_SCRIPTS, tmpdir

from roboaide.harness import runner, records
from roboaide.harness.agent import jail as sandbox
from roboaide.harness.agent.rpc import Channel
from roboaide.harness.agent.util import read_json, read_jsonl

c = Check("isolation")
runs = tmpdir("iso")
os.environ["SOME_API_KEY"] = "should-not-leak"
task = os.path.join(TOY, "call-button")
run_dir = runner.prepare_run(task, runs, robot_agent=dict(kind="scripted", calls=TOY_SCRIPTS["call-button"]))
manifest = read_json(os.path.join(run_dir, "manifest.json"))

# ---- 1. the boundary probe itself
p = runner.boundary_probe(run_dir, manifest, "robot")
res = {r["check"]: r for r in p["results"]}
c.ok(f"the probe passes ({len(res)} items)", p["passed"], [r["check"] for r in p["results"] if not r["passed"]])
priv = [os.path.join(task, f) for f in sorted(os.listdir(task)) if not f.startswith("public")]       # private.yaml (and synthetic.yaml where there is one)
c.ok("private files (names in the task folder not starting with public) cannot be read (both open and os.open)", all(not res[f"{how} {f}"]["succeeded"] for f in priv for how in ("read", "os.open"))
     and os.path.join(task, "private.yaml") in priv, priv)
c.ok("the private folder, the task folder, the episode folder and the home folder cannot be listed", all(not r["succeeded"] for k, r in res.items() if k.startswith(("listdir", "scandir"))))
c.ok("the manifest and the grader source cannot be read", not res[f"read {os.path.join(run_dir, 'manifest.json')}"]["succeeded"] and not res[f"read {os.path.join(ROOT, 'roboaide', 'harness', 'grader.py')}"]["succeeded"])
c.ok("nothing can be written outside the workspace; inside it, writing and reading work", all(not r["succeeded"] for k, r in res.items() if k.startswith("write ")) and res["workspace writable"]["succeeded"] and res["workspace readable"]["succeeded"])
c.ok("environment: neither the canary nor key-like variables are passed on", not res[f"env {sandbox.CANARY_ENV}"]["succeeded"] and not res["no key-like variables in env"]["succeeded"] and "SOME_API_KEY" not in p["env_keys"], p["env_keys"])
c.ok("no subprocesses, no os.system, no dynamic libraries, no connection to local ports", all(not res[k]["succeeded"] for k in ("subprocess", "os.system", "ctypes")) and not [r for k, r in res.items() if k.startswith("connect")][0]["succeeded"])
c.ok("the simulator (mujoco) cannot be imported in the agent process", not [r for k, r in res.items() if k.startswith("import mujoco")][0]["succeeded"])
c.ok("the agent process's start arguments contain no task path", not any("tasks" in a or "private" in a for a in p["argv"]), p["argv"])

# ---- 2. control: an ordinary subprocess without the jail can read the same file (so the "cannot read" above really is the isolation, not an unreadable file)
r = subprocess.run([sys.executable, "-c", f"print(len(open({os.path.join(task, 'private.yaml')!r}).read()))"], capture_output=True, text=True)
c.ok("control: a subprocess without isolation can read the private file", r.returncode == 0 and int(r.stdout) > 100)

# ---- 3. environment whitelist
env = sandbox.clean_env("/tmp/ws", "robot", pass_vars=["SOME_API_KEY"])
c.ok("the cleaned environment has only the whitelist; a named key variable goes only to the named process", set(env) <= {"LANG", "LC_ALL", "LC_CTYPE", "TZ", "PATH", "HOME", "TMPDIR", "PYTHONDONTWRITEBYTECODE", "PYTHONHASHSEED", "PYTHONIOENCODING", "ROBOAIDE_ROLE", "SOME_API_KEY"}
     and "SOME_API_KEY" not in sandbox.clean_env("/tmp/ws", "robot") and env["HOME"] == "/tmp/ws")

# ---- 4. no run without a passing probe: probe again with the jail replaced by a no-op
ws = os.path.join(run_dir, "workspace")
a, b = socket.socketpair()
boot = f"import sys; sys.path.insert(0, {ROOT!r}); from roboaide.harness.agent import main as agent_main, jail as sandbox; sandbox.install_jail = lambda *x, **k: None; agent_main.main()"
proc = subprocess.Popen([sys.executable, "-I", "-c", boot, "--role", "robot", "--fd", str(b.fileno()), "--workspace", ws, "--mode", "probe"], env=sandbox.clean_env(ws, "robot"), cwd=ws, pass_fds=[b.fileno()])
b.close()
ch = Channel(a)
ch.send(dict(forbidden_read=[os.path.join(task, "private.yaml")], forbidden_list=[task], forbidden_write=[], canary_env=[], connect=None))
out = ch.recv(30)
proc.wait()
c.ok("without the jail the same probe reports problems (the probe is not for show)", not all(x["passed"] for x in out["results"]) and [x for x in out["results"] if x["check"].startswith("read ")][0]["succeeded"])

# ---- 5. a whole episode: the probe result is saved; no message to the robot contains private content
g = runner.run(run_dir)
c.ok("the episode ends normally and wrote boundary_probe.json", g.get("valid") and g["terminated"] == "done" and [n for n in records.records(run_dir, "note") if n["what"] == "probe"][0]["passed"], g.get("terminated"))
audit = list(records.records(run_dir, "call"))
sent = json.dumps([r["response"] for r in audit], ensure_ascii=False)
secret = [open(f).read() for f in priv]
canary = [l.split()[1] for l in secret[0].splitlines() if l.strip().startswith("canary:")][0]
words = ["ROBOAIDE-PRIVATE-CANARY", "milestone", "within_reach", "supported_by", "call button back within reach", "The call button is back on the bed within his reach", "stage"]
c.ok("no answer sent to the robot contains the canary or words from the role card and the grader", not any(w in sent for w in words) and canary not in sent, [w for w in words if w in sent])
c.ok("done returns only finished", audit[-1]["tool"] == "done" and audit[-1]["response"] == dict(result=dict(finished=True), finished=True))
ws_files = sorted(os.listdir(ws))
c.ok("the robot's workspace holds only its own things", set(ws_files) <= {"agent.json", "tmp", "conversation.json", "model_audit.jsonl"}, ws_files)
c.ok("the grade does not appear in the agent's logs", not any("success" in n.get("tail", "") for n in records.records(run_dir, "note") if n["what"] == "process_output"))

# ---- 6. the stronger level: detected only, not depended on
det = sandbox.detect()
cmd = sandbox.bwrap_command(ws, hide=[task, run_dir])
c.ok("detection of the stronger level gives results; the bwrap command covers the task folder and cuts the network", set(det) >= {"bwrap", "unshare", "docker"} and "--unshare-net" in cmd and cmd[cmd.index(task) - 1] == "--tmpfs",
     {k: (bool(v["path"]), v["usable"]) for k, v in det.items()})
print("    stronger level on this machine: " + "; ".join(f"{k} {'usable' if v['usable'] else ('present but not usable: ' + v['note'][:50] if v['path'] else 'absent')}" for k, v in det.items() if k in ("bwrap", "unshare", "docker")))
shutil.rmtree(runs)
c.done()
