"""Determinism, the files of an episode, replay, sealing, resuming from a checkpoint, reproducible randomisation. Toy scene.
Run: .venv/bin/python tests/unit/harness/test_replay.py"""
import os
import shutil

from roboaide.harness import records, runner
from roboaide.harness.agent.util import read_json, sha_file, write_json
from roboaide.harness.task import Task
from tests.helpers import TOY, TOY_SCRIPTS, Check, tmpdir

c = Check("replay and resume")
runs = tmpdir("replay")
CHAIN, script = os.path.join(TOY, "morning-chain"), TOY_SCRIPTS["morning-chain"]
agent = dict(kind="scripted", calls=script)
calls = lambda d: list(records.records(d, "call"))
notes = lambda d, what: [n for n in records.records(d, "note") if n["what"] == what]
hashes = lambda d: [r["state_hash"] for r in calls(d)]

# ---- 1. the same manifest run twice: the state hash after every call and the grade are identical
d1, g1 = runner.run_task(CHAIN, agent, runs_root=runs, run_id="a")
d2, g2 = runner.run_task(CHAIN, agent, runs_root=runs, run_id="b")
c.ok("two independent runs: the state hash after every call is the same", hashes(d1) == hashes(d2) and len(hashes(d1)) == len(script))
c.ok("two independent runs: the grade is the same", g1["success"] and runner._grade_diff(g1, g2) == [], runner._grade_diff(g1, g2)[:3])
m = read_json(os.path.join(d1, "manifest.json"))
c.ok("the manifest describes the run: task and code hashes, seed, tool profile, model settings, constants, isolation, prompt hash",
     all(k in m for k in ("task", "scene", "code", "randomization", "agents", "tool_profile", "budget", "config", "isolation", "host", "records")) and len(m["task"]["hashes"]["task"]) == 64
     and m["code"]["n_files"] > 20 and "seed" in m["randomization"] and m["agents"]["robot"]["system_prompt_sha"] and m["config"]["constants"]["settle_s"] == 0.4)
files = set(os.listdir(d1))
c.ok("a finished episode folder holds exactly: manifest, log, motion, result, workspace", files == {"manifest.json", "log.jsonl", "motion.bin", "result.json", "workspace"}, sorted(files))
a0 = calls(d1)[0]
c.ok("a call record has the request, the response, simulated and wall time, the budget left", all(k in a0 for k in ("tool", "args", "response", "t0", "t1", "wall_s", "calls", "state_hash")) and "budget" in a0["response"])
res = records.read_result(d1)
c.ok("result.json: state, grade, and the size and hash of the other record files", res["state"] == "finished" and res["grade"] == g1
     and res["files"]["log.jsonl"]["bytes"] == os.path.getsize(os.path.join(d1, "log.jsonl")) and len(res["files"]["motion.bin"]["sha256"]) == 64, sorted(res))
c.ok("the log notes the start (what was randomised, the model fingerprint, the asset digest) and the boundary probe", len(notes(d1, "start")) == 1
     and notes(d1, "start")[0]["model_fingerprint"] and notes(d1, "start")[0]["assets_digest"] == runner.assets_digest()
     and notes(d1, "probe")[0]["passed"], [n["what"] for n in records.records(d1, "note")])

# ---- 2. replay
rep = runner.replay(d1)
c.ok("replay from the log: same grade, every state hash matches", rep["match"] and not rep["state_hash_mismatches"] and rep["calls"] == len(script) - 1, rep["grade_diffs"][:3])
from roboaide.harness import predicates
from roboaide.harness.grader import Grader

gr = Grader(Task(CHAIN).grader_spec)
gr.trace = predicates.Trace.from_json(notes(d1, "grading_history")[0]["trace"])
ok = all(predicates.truth(predicates.evaluate(st["success"], gr.trace, s0["t_start"] is not None and gr.trace.t.index(next(t for t in gr.trace.t if t >= s0["t_start"] - 1e-6)) or 0)[0], gr.trace) == s0["success"]
         for st, s0 in zip(gr.stages, g1["stages"]))
c.ok("the stages can be graded again from the log's grading history alone, without the simulation", ok)


def rewrite_log(folder, change):
    recs = list(records.read_log(folder))
    change(recs)
    os.unlink(os.path.join(folder, "log.jsonl"))
    log = records.Log(os.path.join(folder, "log.jsonl"))
    for r in recs:
        log.append(r)
    log.close()


d3 = os.path.join(runs, "tampered")
shutil.copytree(d1, d3)
sixth = [r for r in records.read_log(d3) if r["k"] == "call"][5]["call"]
rewrite_log(d3, lambda recs: [r for r in recs if r["k"] == "call"][5].update(args=dict(place="window")))
rep = runner.replay(d3)
c.ok("a log with one changed call argument: the replay reports the mismatch at that call", not rep["match"] and rep["state_hash_mismatches"] and rep["state_hash_mismatches"][0]["call"] == sixth,
     (rep["match"], len(rep["state_hash_mismatches"])))
d4 = os.path.join(runs, "stale")
shutil.copytree(d1, d4)
mm = read_json(os.path.join(d4, "manifest.json"))
mm["task"]["hashes"]["task"] = "0" * 64
write_json(os.path.join(d4, "manifest.json"), mm)
c.raises("a task file that no longer matches the manifest's hash: replay refuses", lambda: runner.replay(d4), RuntimeError, ["do not match the hash"])
d5 = os.path.join(runs, "other_pack")
shutil.copytree(d1, d5)
rewrite_log(d5, lambda recs: next(r for r in recs if r["k"] == "note" and r["what"] == "start").update(assets_digest="0" * 20))
rep = runner.replay(d5)
c.ok("an episode run on another asset pack (its digest in the start note differs): the replay reports a scene change",
     rep["scene_changed"] and rep["assets_digest"]["logged"] == "0" * 20 and rep["assets_digest"]["replayed"] == runner.assets_digest(), rep["assets_digest"])

# ---- 3. motion and what the room shows
header, frames = records.read_motion(d1)
frames = list(frames)
fr = runner.load_frame(d1, t=20.0)
c.ok("motion: the compact tier, about ten frames per simulated second, a frame can be fetched by time", header["tier"] == "compact" and header["layout"].startswith("qpos:")
     and len(frames) > g1["efficiency"]["sim_time_s"] * 8 and fr["vector"].shape[0] == header["n"] and abs(fr["t"] - 20.0) < 0.11, (len(frames), header))
c.ok("the log records what the room shows whenever it changes", len(list(records.records(d1, "visual"))) >= 1)

# ---- 4. sealing: one file, and everything still reads from it
d1c = os.path.join(runs, "sealed")
shutil.copytree(d1, d1c)
tar = records.seal(d1c)
ok = records.check_sealed(d1c, tar)
shutil.rmtree(d1c)
c.ok("a sealed episode is one file; log, motion and result read straight from it and it replays", ok and os.path.isfile(tar) and records.read_result(tar)["grade"] == g1
     and len(list(records.records(tar, "call"))) == len(script) and records.read_motion(tar)[0] == header and runner.replay(tar)["match"])


# ---- 5. resume: the simulation process is killed after the 7th call
def interrupted(run_id, die_after, overrides=None):
    d = runner.prepare_run(CHAIN, runs, robot_agent=agent, run_id=run_id, overrides=overrides)
    os.environ["ROBOAIDE_TEST_DIE_AFTER_CALL"] = str(die_after)
    try:
        g = runner.run(d)
    finally:
        del os.environ["ROBOAIDE_TEST_DIE_AFTER_CALL"]
    return d, g


d5, g5 = interrupted("killed", 7)
c.ok("killed simulation process: no result, the episode is 'interrupted', the log notes the crash", g5.get("valid") is False and runner.state(d5) == "interrupted"
     and not os.path.exists(os.path.join(d5, "result.json")) and notes(d5, "crash")[0]["returncode"] == 9 and {"checkpoint.bin", "checkpoint.prev.bin"} <= set(os.listdir(d5)), sorted(os.listdir(d5)))
msha = sha_file(os.path.join(d5, "manifest.json"))
n_before = len(calls(d5))
g6 = runner.resume(d5)
rs = notes(d5, "resume")
c.ok("resume: the newest checkpoint (after call 7) is loaded, nothing is done again, the agent finishes the task", g6.get("success") and len(rs) == 1 and rs[0]["checkpoint"] == "newest"
     and rs[0]["calls"] == 7 and rs[0]["done_again"] == 0 and n_before == 7, rs)
c.ok("resume leaves the manifest alone", sha_file(os.path.join(d5, "manifest.json")) == msha)
c.ok("the resumed episode equals the uninterrupted one: grade and the state hash after every call", runner._grade_diff(g1, g6) == [] and hashes(d5) == hashes(d1), runner._grade_diff(g1, g6)[:3])
idx = [r["call"] for r in calls(d5)]
evs = [e["type"] for e in records.records(d5, "event")]
c.ok("after the resume the log has no repeated and no missing call; the crash note survived", idx == sorted(set(idx)) and len(idx) == len(script) and evs.count("stage_start") == 3
     and len(notes(d5, "crash")) == 1 and len(notes(d5, "probe")) == 2)
m1, m5 = [list(records.read_motion(d)[1]) for d in (d1, d5)]
c.ok("the motion record of the resumed episode equals the uninterrupted one", len(m1) == len(m5) and all(a[0] == b[0] and (a[1] == b[1]).all() for a, b in zip(m1, m5)), (len(m1), len(m5)))
c.ok("a resumed episode replays", runner.replay(d5)["match"])
c.raises("a finished episode cannot be resumed", lambda: runner.resume(d5), RuntimeError, ["finished"])

d7, _ = interrupted("killed_damaged", 9)
with open(os.path.join(d7, "checkpoint.bin"), "r+b") as f:        # a torn newest checkpoint
    f.truncate(os.path.getsize(os.path.join(d7, "checkpoint.bin")) // 2)
g7 = runner.resume(d7)
rs = notes(d7, "resume")
idx = [r["call"] for r in calls(d7)]
c.ok("damaged newest checkpoint: the one before is used, the calls finished after it are done again and recorded once, the result is the same",
     rs[0]["checkpoint"] == "previous" and rs[0]["calls"] == 9 and rs[0]["done_again"] >= 1 and rs[0]["checkpoint_calls"] + rs[0]["done_again"] == 9
     and "state_hash_mismatches" not in rs[0] and idx == sorted(set(idx)) and runner._grade_diff(g1, g7) == [] and hashes(d7) == hashes(d1), rs)

d8, _ = interrupted("killed_no_checkpoint", 9)
for n in ("checkpoint.bin", "checkpoint.prev.bin"):
    os.unlink(os.path.join(d8, n))
g8 = runner.resume(d8)
# checkpoints far apart: only the one of the opening exists, every finished call is done again from the log
rare = dict(checkpoint_every_s=1e6)
d9, g9 = runner.run_task(CHAIN, agent, runs_root=runs, run_id="rare", overrides=rare)
d10, _ = interrupted("rare_killed", 7, overrides=rare)
left = sorted(n for n in os.listdir(d10) if n.startswith("checkpoint"))
size10 = os.path.getsize(os.path.join(d10, "log.jsonl"))
g10 = runner.resume(d10)
rs = notes(d10, "resume")
idx = [r["call"] for r in calls(d10)]
m9, m10 = [list(records.read_motion(d)[1]) for d in (d9, d10)]
c.ok("checkpoints far apart, killed after call 7: resumed from the opening's checkpoint, the seven finished calls are done again and not recorded twice",
     left == ["checkpoint.bin"] and len(rs) == 1 and rs[0]["checkpoint_calls"] == 0 and rs[0]["done_again"] == 7 and rs[0]["calls"] == 7 and "state_hash_mismatches" not in rs[0]
     and idx == sorted(set(idx)) and len(idx) == len(script), (left, rs, idx))
c.ok("... and the episode equals the uninterrupted one: grade, the state hash after every call, the motion record; it replays", g10.get("success") and runner._grade_diff(g9, g10) == []
     and hashes(d10) == hashes(d9) and len(m9) == len(m10) and all(a[0] == b[0] and (a[1] == b[1]).all() for a, b in zip(m9, m10)) and runner.replay(d10)["match"],
     (runner._grade_diff(g9, g10)[:3], len(m9), len(m10)))
c.ok("a call record says where the motion record stood and carries the call's key", all("motion_bytes" in r and "key" in r for r in calls(d10)) and size10 > 0)

c.ok("no checkpoint at all: the episode starts over, the result is the same", not notes(d8, "resume") and len(notes(d8, "start")) == 1 and runner._grade_diff(g1, g8) == [] and hashes(d8) == hashes(d1))

# ---- 6. a call that arrives twice with the same key is done once
from roboaide.harness.agent.main import ScriptedAgent


class TwiceAgent:
    def run(self, client):
        client.hello()
        first = client.ep.robot_call(script[0]["tool"], script[0].get("args", {}), key="k1")
        n, t = client.ep.s["calls"], client.ep.b.t
        again = client.ep.robot_call(script[0]["tool"], script[0].get("args", {}), key="k1")
        self.out = (first == again, client.ep.s["calls"] == n, client.ep.b.t == t)
        client.bye("")


tw = TwiceAgent()
runner.run_inproc(CHAIN, tw)
c.ok("a call sent again with the key of the last finished call returns that call's response and is not executed again", all(tw.out), tw.out)

# ---- 7. randomisation: seeded, recorded, reproducible; episodes differ
FETCH = os.path.join(TOY, "fetch-cup")
t = Task(FETCH)
r0, r0b, r1, r2 = runner.realize(t, 0), runner.realize(t, 0), runner.realize(t, 1), runner.realize(t, 2)
c.ok("the same episode number draws the same randomisation, other numbers differ", r0 == r0b and len({r["seed"] for r in (r0, r1, r2)}) == 3 and r0["jitter"]["seed"] != r1["jitter"]["seed"])
c.ok("persona variants are drawn from the set the task gives", {r["persona"] for r in (runner.realize(t, k) for k in range(12))} == {"P3", "P3+hemiplegia"})
ga, _, da = runner.run_inproc(FETCH, ScriptedAgent(TOY_SCRIPTS["fetch-cup"]), episode=1, runs_root=runs, run_id="ep1")
off = notes(da, "start")[0]["randomization"]["jitter"]["offsets"]
c.ok("the jitter moves only objects the task does not use, within the constants; the actual values are in the log's start note",
     set(off) == {"book", "call_button"} and all(abs(v[0]) <= 0.01 and abs(v[1]) <= 0.01 and abs(v[2]) <= 8 for v in off.values()), off)
c.ok("another episode number (another jitter): the task is still done", ga["success"], ga["terminated"])
shutil.rmtree(runs)
c.done()
