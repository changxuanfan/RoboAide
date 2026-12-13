"""Model tools (Claude Code, Codex) driving the robot through the MCP tool server: a whole episode, the model tool dying and being
continued, the simulation process dying under a running model tool, the model's thinking time using up the budget.
The model tool is a stand-in (tests/unit/harness/fake_model_tool.py); nothing here talks to a model. Toy scene.
Run: .venv/bin/python tests/unit/harness/test_model_tools.py"""
import json
import os
import shutil
import stat
import sys

from roboaide.harness import records, runner
from roboaide.harness.agent import model_tools
from tests.helpers import ROOT, TOY, TOY_SCRIPTS, Check, tmpdir

c = Check("model tools")
import glob

# the neutral working folders of this test's episodes (another test run on the machine has its own folders and tool servers)
ours = set()
_neutral_dir = runner.neutral_dir


def _recorded(run_dir):
    d = _neutral_dir(run_dir)
    ours.add(os.path.realpath(d))
    return d


runner.neutral_dir = _recorded
runs = tmpdir("model_tools")
CHAIN, script = os.path.join(TOY, "morning-chain"), TOY_SCRIPTS["morning-chain"]
FAKE = os.path.join(ROOT, "tests", "unit", "harness", "fake_model_tool.py")
calls = lambda d: [r for r in records.records(d, "call") if r["tool"] != "<external>"]
notes = lambda d, what: [n for n in records.records(d, "note") if n["what"] == what]
hashes = lambda d: [r["state_hash"] for r in calls(d)]


def fake(name, kind, the_script=None, **env):
    """An executable that stands for the model tool, with its script and behaviour baked in. Returns (path, state file)."""
    d = os.path.join(runs, "bin_" + name)
    os.makedirs(d)
    json.dump(the_script if the_script is not None else script, open(os.path.join(d, "script.json"), "w"))
    env = dict(FAKE_KIND=kind, FAKE_SCRIPT=os.path.join(d, "script.json"), FAKE_STATE=os.path.join(d, "state.json"), **{k: str(v) for k, v in env.items()})
    p = os.path.join(d, "tool")
    with open(p, "w") as f:
        f.write("#!/bin/sh\n" + "".join(f"export {k}='{v}'\n" for k, v in env.items()) + f"exec '{sys.executable}' '{FAKE}' \"$@\"\n")
    os.chmod(p, os.stat(p).st_mode | stat.S_IXUSR)
    return p, env["FAKE_STATE"]


def episode(name, kind, the_script=None, budget=None, sim_dies_after=0, task=CHAIN, overrides=None, **env):
    binary, state = fake(name, kind, the_script, **env)
    home = os.path.join(runs, "home_" + name)
    d = runner.prepare_run(task, runs, robot_agent=dict(kind=kind, model="stand-in"), run_id=name, budget=budget, overrides=overrides)
    if sim_dies_after:
        os.environ["ROBOAIDE_TEST_DIE_AFTER_CALL"] = str(sim_dies_after)
    try:
        g = runner.run_model_tool(d, resume_wait_s=(0,), binary=binary, home=home)
    finally:
        os.environ.pop("ROBOAIDE_TEST_DIE_AFTER_CALL", None)
    stdin = [json.loads(l) for l in open(state + ".stdin")]
    return d, g, json.load(open(state)), stdin


# ---- the argument lists: built-in tools off, only the robot's server, nothing asked of a person
cc = model_tools.ClaudeCode(dict(model="m", effort="high")).command("SYSTEM", "/s", "/w", "/c", session_id="11111111-1111-4111-8111-111111111111")
c.ok("Claude Code: no built-in tools, only our MCP server, its tools pre-approved, nothing else can be approved, our system prompt",
     cc[cc.index("--tools") + 1] == "" and "--strict-mcp-config" in cc and "--restricted" in cc and cc[cc.index("--allowedTools") + 1] == "mcp__robot__*"
     and cc[cc.index("--permission-mode") + 1] == "dontAsk" and cc[cc.index("--system-prompt") + 1] == "SYSTEM" and "--resume" not in cc)
cr = model_tools.ClaudeCode(dict(model="m")).command("SYSTEM", "/s", "/w", "/c", session_id="abc", resume=True)
c.ok("Claude Code, continuing: --resume with the session id, the tool flags again, no second system prompt",
     cr[cr.index("--resume") + 1] == "abc" and "--system-prompt" not in cr and "--mcp-config" in cr and "--tools" in cr)
cx = model_tools.Codex(dict(model="m", effort="high")).command("SYSTEM", "/s", "/w", "/c")
off = [cx[i + 1] for i, a in enumerate(cx) if a == "--disable"]
c.ok("Codex: shell, patching, image viewing, sub-agents and the other built-ins disabled; web search off; our server required and approved",
     {"shell_tool", "unified_exec", "view_image", "multi_agent"} <= set(off) and 'web_search="disabled"' in cx and "mcp_servers.robot.required=true" in cx
     and 'approval_policy="never"' in cx and cx[:2] == ["codex", "exec"] and cx[-1] == "-", off)
cdir = os.path.join(runs, "catalog")
os.makedirs(cdir, exist_ok=True)
with open(os.path.join(cdir, "codex"), "w") as f:
    f.write(f"#!/bin/sh\nexport FAKE_KIND=codex\nexec '{sys.executable}' '{FAKE}' \"$@\"\n")
os.chmod(os.path.join(cdir, "codex"), 0o755)
cxt = model_tools.Codex(dict(model="m"))
cxt.prepare(os.path.join(cdir, "codex"), cdir)
catalog = json.load(open(cxt.catalog))["models"]
c.ok("Codex: the run uses a copy of the tool's own model catalog in which no model asks for sub-agents; nothing else in it is changed",
     f"model_catalog_json={json.dumps(cxt.catalog)}" in cxt.command("SYSTEM", "/s", "/w", "/c") and catalog
     and all(m["multi_agent_version"] is None and m["tool_mode"] == "code_mode_only" for m in catalog), catalog)
env = model_tools.ClaudeCode(dict(model="m")).environment()
c.ok("an API key in the environment is not handed to the tool unless the model entry names it", "ANTHROPIC_API_KEY" not in env and "OPENAI_API_KEY" not in env
     and env["CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT"] == "0")

# ---- a whole episode with each tool
ref_dir, ref = runner.run_task(CHAIN, dict(kind="scripted", calls=script), runs_root=runs, run_id="reference")
for kind in ("claude_code", "codex"):
    d, g, state, stdin = episode("plain_" + kind, kind)
    sess = os.listdir(os.path.join(d, "model_session")) if os.path.isdir(os.path.join(d, "model_session")) else []
    mt = notes(d, "model_tool")
    c.ok(f"{kind}: the episode runs to done through the MCP tool server; grade and state hashes equal the scripted reference",
         g.get("success") and runner._grade_diff(ref, g) == [] and hashes(d) == hashes(ref_dir), (g.get("terminated"), runner._grade_diff(ref, g)[:2]))
    c.ok(f"{kind}: the tool's session file is copied into model_session/, the log has the session id and the usage",
         len(sess) == 1 and len(notes(d, "model_session")) == 1 and mt and mt[0]["usage"]["requests"] >= 1 and mt[0]["usage"]["cached_input"] > 0, (sess, mt))
    if kind == "claude_code":
        own = "".join(open(f).read() for f in model_tools.ClaudeCode({}, os.path.join(runs, "home_plain_" + kind)).session_files(notes(d, "segment")[0]["cwd"], notes(d, "model_session")[0]["id"]))
        kept = open(os.path.join(d, "model_session", sess[0])).read() if sess else ""
        home_dir = os.path.expanduser("~")
        c.ok("claude_code: the copy of the session file kept with the episode names neither the account the tool is logged in with nor this machine's folders; the rest is unchanged",
             "stand-in.account@example.org" in own and home_dir in own and kept and "example.org" not in kept and "0f0f0f0f" not in kept and home_dir not in kept
             and "<account>" in kept and kept.count("\n") == own.count("\n") and len(kept) < len(own), (len(own), kept[:300]))
    c.ok(f"{kind}: the log says which version of the tool ran", [n.get("tool_version") for n in notes(d, "segment")] == ["stand-in 0.0"], notes(d, "segment"))
    if kind == "claude_code":
        c.ok("claude_code: the token counts are the totals of the tool's final report, not the sums of its stream (whose output counts are early)",
             mt and mt[0]["usage"]["output"] == 1000 * mt[0]["usage"]["requests"], mt)
    c.ok(f"{kind}: the first message carries the instruction and the budget; the folder seals", "24 hours" in stdin[0] and records.check_sealed(d, records.seal(d)), stdin[0][:80])
first_line = json.loads(open(os.path.join(ref_dir, "..", "plain_claude_code", "model_session", os.listdir(os.path.join(runs, "plain_claude_code", "model_session"))[0])).readline())
c.ok("the model tool saw every tool of the episode through tools/list", "done" in first_line["tools"] and "look" in first_line["tools"], first_line)

# ---- images reach the model tool as image content
d, g, state, stdin = episode("images", "claude_code", the_script=[dict(tool="look", args=dict(cameras=["ceiling"])), dict(tool="done")], task=os.path.join(TOY, "fetch-cup"))
rows = [json.loads(l) for l in open(os.path.join(d, "model_session", os.listdir(os.path.join(d, "model_session"))[0]))]
rows = [r for r in rows if r.get("type") != "context"]
c.ok("a look returns its image to the model tool as an image block next to the text", rows[1]["content"] == ["text", "image"] and len(list(records.records(d, "image"))) == 1, rows[1]["content"])

argv_seen = " ".join(open(f).read() for f in glob.glob(os.path.join(runs, "bin_plain_claude_code", "state.json.argv")))
c.ok("nothing the model tool is started with names the task: argument list, working folder, socket and workspace paths", argv_seen and "morning" not in argv_seen
     and "plain_claude_code" not in argv_seen and "/gr-" in argv_seen, argv_seen[-200:])

# ---- the model tool dies after three calls: it is continued by its own session
d, g, state, stdin = episode("tool_dies", "claude_code", FAKE_DIE_AFTER=3)
c.ok("model tool died after 3 calls: continued with --resume, told what the last finished call returned, same result as uninterrupted",
     g.get("success") and state["runs"] == 2 and len(stdin) == 2 and "interrupted" in stdin[1] and script[2]["tool"] in stdin[1]
     and runner._grade_diff(ref, g) == [] and hashes(d) == hashes(ref_dir) and notes(d, "model_tool")[0]["resumes"] == 1, (g.get("terminated"), state, stdin[1][:160]))
c.ok("the pause of the model tool is in the log and one session id covers both runs", len(notes(d, "model_paused")) == 1 and len(notes(d, "model_session")) == 1)

# ---- the simulation process dies with a call finished but not delivered: it comes back, the call is not done twice
d, g, state, stdin = episode("sim_dies", "codex", sim_dies_after=5)
idx = [r["call"] for r in calls(d)]
c.ok("simulation died after call 5, before the result went out: resumed from the checkpoint, the waiting call answered once, same result",
     g.get("success") and state["runs"] == 1 and idx == sorted(set(idx)) and runner._grade_diff(ref, g) == [] and hashes(d) == hashes(ref_dir)
     and len(notes(d, "resume")) == 1 and len(notes(d, "crash")) == 1, (g.get("terminated"), state, idx))

d, g, state, stdin = episode("sim_dies_far", "codex", sim_dies_after=5, overrides=dict(checkpoint_every_s=1e6))
idx, rs = [r["call"] for r in calls(d)], notes(d, "resume")
c.ok("the same with the last checkpoint far back: the five finished calls are done again from the log, the waiting call is still answered once, same result",
     g.get("success") and state["runs"] == 1 and idx == sorted(set(idx)) and runner._grade_diff(ref, g) == [] and hashes(d) == hashes(ref_dir)
     and len(rs) == 1 and rs[0]["checkpoint_calls"] == 0 and rs[0]["done_again"] == 5 and "state_hash_mismatches" not in rs[0], (g.get("terminated"), state, idx, rs))

# ---- the model stops without calling done
d, g, state, stdin = episode("no_done", "claude_code", the_script=script[:-1])
c.ok("the model ends its turn without done: agent_stopped, not a success", g.get("valid") and g["terminated"] == "agent_stopped" and not g["success"], g.get("terminated"))

# ---- thinking uses up the budget
d, g, state, stdin = episode("thinks", "claude_code", the_script=[dict(tool="no_such_tool")] * 8, budget=dict(time_s=1.5), FAKE_THINK_S=0.5)
c.ok("the model's own time uses up a 1.5 s budget: the episode ends with budget_time while the model is still thinking",
     g.get("terminated") == "budget_time" and g["efficiency"]["sim_time_s"] == 0.0 and 1.4 <= g["efficiency"]["model_time_s"] < 3.0, (g.get("terminated"), g.get("efficiency")))
# ---- a batch: episodes in parallel, each sealed into one file and indexed; starting it again continues it
from roboaide.harness import batch, config

raw = dict(name="b1", select=dict(tasks=["morning-chain", "fetch-cup"], models=["a", "b"], episodes=1),
           models=dict(a=dict(harness="claude_code", model="stand-in"), b=dict(harness="codex", model="stand-in")),
           machine=dict(parallel=2, runs_dir=os.path.join(runs, "batches"), cache_dir=os.path.join(runs, "cache"), resume_wait_s=[0], max_resumes=1),
           dev=dict(robot="standin"))
cfg = config.validate(raw, ["morning-chain", "fetch-cup"], ["g1"])
cup_script = TOY_SCRIPTS["fetch-cup"]


class PerTask:
    """the stand-in needs the script of the task it is started for: one executable per task, chosen by the episode's folder name"""


def binaries(broken=False):
    out = {}
    for kind in ("claude_code", "codex"):
        d = os.path.join(runs, f"bin_batch_{kind}_{'x' if broken else 'ok'}")
        os.makedirs(d)
        for task, sc in (("morning-chain", script), ("fetch-cup", cup_script)):
            json.dump(sc, open(os.path.join(d, task + ".json"), "w"))
        p = os.path.join(d, "tool")
        with open(p, "w") as f:                               # the task is recognised from the tool list is not possible: use the MCP socket's episode via a marker file
            f.write("#!/bin/sh\n" + f"export FAKE_KIND='{kind}'\n"
                    + 'task=$(cat "$PWD/task")\n' + f"export FAKE_SCRIPT='{d}/'\"$task\".json\n" + 'export FAKE_STATE="$PWD/state.json"\n'
                    + ("exit 7\n" if broken else "") + f"exec '{sys.executable}' '{FAKE}' \"$@\"\n")
        os.chmod(p, os.stat(p).st_mode | stat.S_IXUSR)
        out[kind] = p
    return out


# the stand-in learns its task from a marker in its working folder (the real tools learn it from the first message)
_neutral = runner.neutral_dir


def neutral_with_marker(run_dir):
    d = _neutral(run_dir)
    with open(os.path.join(d, "task"), "w") as f:
        f.write(os.path.basename(run_dir).split("__")[0])
    return d


runner.neutral_dir = neutral_with_marker
said = []
out = batch.run(cfg, TOY, binaries=binaries(broken=True), say=said.append)
folder = out["folder"]
c.ok("a model tool that cannot start: no episode is sealed, each stays in its folder to be resumed, the batch itself goes on to the end",
     out["sealed"] == 0 and len(out["open"]) == 4 and not os.path.exists(os.path.join(folder, "index.jsonl")) and len([n for n in os.listdir(folder) if n.endswith("__00")]) == 4, out)
out = batch.run(cfg, TOY, binaries=binaries(), say=said.append)
rows = [json.loads(l) for l in open(os.path.join(folder, "index.jsonl"))]
names = sorted(os.listdir(folder))
c.ok("started again: the four interrupted episodes are resumed and finish; the folder holds batch.json, index.jsonl and one file per episode",
     out["sealed"] == 4 and not out["open"] and names == sorted(["batch.json", "index.jsonl"] + [r["file"] for r in rows]) and len(rows) == 4, names)
c.ok("the index has one line per episode: what it was, how it ended, the sealed file with size and hash", all(r["success"] and r["terminated"] == "done" and len(r["sha256"]) == 64
     and r["robot"] == "standin" and r["bytes"] == os.path.getsize(os.path.join(folder, r["file"])) for r in rows) and {r["model"] for r in rows} == {"a", "b"}, rows[0])
frozen = config.load_frozen(folder)
c.ok("batch.json: the frozen configuration, marked not formal (a development setting was used), one segment per start", frozen["formal"] is False and len(frozen["segments"]) == 2
     and records.read_json_member(os.path.join(folder, rows[0]["file"]), "manifest.json")["formal"] is False)
again = batch.run(cfg, TOY, binaries=binaries.__call__() if False else {"claude_code": "/nonexistent", "codex": "/nonexistent"}, say=said.append)
c.ok("a finished batch started once more does nothing", again["sealed"] == 4 and not again["open"] and len(open(os.path.join(folder, "index.jsonl")).readlines()) == 4)
# ---- the connection check before a batch: one short request per model, without the robot's server
binary, state = fake("probe_claude", "claude_code")
probe_tools = {"claude_code": binary}
r = model_tools.probe(dict(kind="claude_code", model="stand-in", effort="high"), binary)
seen = json.loads(open(state + ".probe").readline())
c.ok("probe, Claude Code: an answer, the model the tool says it used, the tokens; started with our flags and no robot server, in an empty folder that is gone afterwards",
     r["ok"] and r["model"] == "stand-in" and r["usage"]["cache_write"] == 4000 and r["error"] is None and "--restricted" in seen["argv"]
     and json.loads(seen["argv"][seen["argv"].index("--mcp-config") + 1]) == {"mcpServers": {}} and "ready" in seen["stdin"] and not os.path.exists(seen["cwd"]), (r, seen["argv"][:6]))
binary, state = fake("probe_codex", "codex")
probe_tools["codex"] = binary
r = model_tools.probe(dict(kind="codex", model="stand-in"), binary)
seen = json.loads(open(state + ".probe").readline())
c.ok("probe, Codex: an answer and the tokens; no robot server in its configuration, the user's configuration ignored",
     r["ok"] and r["usage"]["input"] == 4000 and not any("mcp_servers" in a for a in seen["argv"]) and "--ignore-user-config" in seen["argv"] and seen["stdin"].startswith("Reply"), r)
binary, state = fake("probe_fails", "claude_code", FAKE_PROBE_FAIL="The selected model no-such-model does not exist or you do not have access to it.")
r = model_tools.probe(dict(kind="claude_code", model="no-such-model"), binary)
c.ok("probe: a model the login does not offer is reported with the tool's own words", not r["ok"] and "no-such-model" in r["error"], r)
r = model_tools.probe(dict(kind="codex", model="stand-in"), "/nonexistent/codex")
c.ok("probe: a tool that cannot be started is a failed probe, not an exception", not r["ok"] and r["error"], r)
probed = batch.probe_models(cfg, binaries=probe_tools)
c.ok("probe_models: one result per model of the selection", [k for k, _ in probed] == list(cfg["select"]["models"]) and all(p["ok"] for _, p in probed), probed)

runner.neutral_dir = _neutral_dir
import subprocess
import time


def our_servers():
    """Tool server processes working in one of this test's neutral folders (a server's working directory is its episode's)."""
    out = []
    for pid in subprocess.run(["pgrep", "-f", "agent import tool_serve[r]"], capture_output=True, text=True).stdout.split():
        try:
            cwd = os.readlink(f"/proc/{pid}/cwd")
        except OSError:                                    # exited meanwhile
            continue
        if cwd.removesuffix(" (deleted)") in ours:
            out.append(pid)
    return sorted(out)


# a server exits on its own once its model tool is gone, later on a loaded machine: wait until the processes have actually exited
# and the folders are gone (a generous limit, only so that a server that never exits fails the check instead of hanging the run)
limit = time.monotonic() + 600
while True:
    left, new_dirs = our_servers(), {d for d in ours if os.path.exists(d)}
    if not left and not new_dirs or time.monotonic() > limit:
        break
    time.sleep(0.5)
c.ok("no tool server process outlives its model tool, and the neutral working folders are removed", not left and not new_dirs, (left, sorted(new_dirs)))
shutil.rmtree(runs)
c.done()
