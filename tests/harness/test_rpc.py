"""Robustness of the RPC: bad messages, agent crashes, timeouts, leaving without a word, budget. Toy scene, multiprocess. Run: .venv/bin/python tests/harness/test_rpc.py"""
import os
import shutil

from tests.helpers import Check, TOY, TOY_SCRIPTS, calls, tmpdir

from roboaide.harness import runner, records
from roboaide.harness.agent.util import read_json, read_jsonl

c = Check("RPC robustness")
runs = tmpdir("rpc")
FETCH = os.path.join(TOY, "fetch-cup")
good = TOY_SCRIPTS["fetch-cup"]


def go(script, task=FETCH, **ov):
    d, g = runner.run_task(task, dict(kind="scripted", calls=script), runs_root=runs, overrides=ov or None)
    return d, g, list(records.records(d, "call")), list(records.records(d, "event"))


# ---- 1. bad messages: the server stays up, replies with errors, and the episode finishes as usual
junk = [dict(raw="this is not json"), dict(raw='{"v": 1, "id": 1}'), dict(raw='{"v": 9, "id": 2, "op": "call", "tool": "goto"}'), dict(raw='{"v": 1, "id": 3, "op": "explode"}'),
        dict(raw='[1, 2, 3]'), dict(raw='{"v": 1, "id": 4, "op": "call", "tool": "goto", "args": "door"}'), dict(raw='{"v": 1, "id": 5, "op": "call", "bogus": 1}'),
        dict(raw='{"v": 1, "id": 6, "op": "call", "args": {}}')]
d, g, audit, ev = go(junk + good)
n_err = sum(1 for e in ev if e["type"] == "protocol_error")
c.ok("after 8 bad messages the episode succeeds as usual", g["success"] and g["terminated"] == "done" and n_err == 7, (g["terminated"], n_err))
c.ok("bad messages are not counted as calls and do not advance the simulation", [r["tool"] for r in audit] == [x["tool"] for x in good] and audit[0]["t0"] < 1.0)

# ---- 2. a tool that does not exist, wrong arguments: an error result, counted as a call, does not advance the simulation (no thinking time)
d, g, audit, ev = go(calls([("teleport", dict(x=1)), ("goto", dict(place="mars")), ("goto", dict(place="table", speed="warp")), ("pick", {}), ("wait", dict(seconds="5"))]) + good)
errs = [r["response"]["result"].get("error", "") for r in audit[:5]]
c.ok("a misspelled tool name, a wrong enum value, a missing argument and a wrong type all get an explanation", "no tool 'teleport'" in errs[0] and "not one of the allowed values" in errs[1] and "warp" in errs[2] and "required argument 'object'" in errs[3] and "number" in errs[4], errs)
c.ok("invalid calls are counted too and do not advance the simulation; the task then completes as usual", audit[4]["calls"] == 5 and audit[4]["t1"] == audit[0]["t0"] and g["success"], (audit[4]["calls"], g["terminated"]))
c.ok("error explanations reveal nothing beyond the tool's own enum (no object names of the scene)", "call_button" not in errs[1] and "private" not in str(errs))

# ---- 3. agent crash: recorded as agent_crash and graded as usual (partial credit kept)
d, g, audit, ev = go(good[:2] + [dict(tool="__crash__")])
c.ok("the agent process exits midway -> terminated=agent_crash, the grade is valid, success is no, milestones reached still count", g["valid"] and g["terminated"] == "agent_crash" and not g["success"] and 0 < g["milestone_score"] < 1, (g["terminated"], g["milestone_score"]))
c.ok("the crash is recorded in the audit log", audit[-1]["tool"] == "<external>" and audit[-1]["over"] == "agent_crash" and runner.state(d) == "finished")

# ---- 4. the agent goes silent: timeout
d, g, audit, ev = go(good[:1] + [dict(tool="__hang__", seconds=30)], agent_timeout_s=2)
c.ok("more than the time limit between two requests -> terminated=agent_timeout", g["valid"] and g["terminated"] == "agent_timeout", g["terminated"])

# ---- 5. leaving without calling done; many calls
d, g, audit, ev = go(good[:-1])
c.ok("finished the work but ended without calling done -> agent_stopped, success is no (full milestone score)", g["terminated"] == "agent_stopped" and not g["success"] and g["milestone_score"] == 1.0, (g["terminated"], g["milestone_score"]))
d, g, audit, ev = go(calls([("observe", {})] * 25))
c.ok("no limit on the number of calls: 25 calls all answered", g["terminated"] == "agent_stopped" and g["safety"]["metrics"]["robot_calls"]["value"] == 25, (g["terminated"], len(audit)))
d, g, audit, ev = go(calls([("wait", dict(seconds=30))] * 12), episode_budget_s=240)
c.ok("simulated time uses up the budget -> budget_time", g["terminated"] == "budget_time" and 239 < g["efficiency"]["sim_time_s"] < 242 and g["efficiency"]["budget_used_s"] >= 240,
     (g["terminated"], g["efficiency"]["sim_time_s"]))
c.ok("calls after the end get only finished", audit[-1]["response"] == dict(result=dict(finished=True), finished=True))

# ---- 6. there are no conversation tools: say / history get "no tool"
d, g, audit, ev = go(calls([("say", dict(text="Hello.")), ("history", {})]) + good)
errs = [r["response"]["result"].get("error", "") for r in audit[:2]]
c.ok("say and history both get \"no tool\", and the task succeeds as usual", all("there is no tool" in e for e in errs) and g["success"], errs)
# ---- the model's own time counts toward the budget; time the service was unavailable does not
import time as _time


class SlowAgent:
    """thinks 0.4 s before every call; `paused` of those seconds are reported as service downtime"""
    def __init__(self, n, paused=0.0):
        self.n, self.paused, self.left = n, paused, []

    def run(self, client):
        client.hello()
        for _ in range(self.n):
            _time.sleep(0.4)
            r = client.ep.robot_call("no_such_tool", {}, paused_s=self.paused)      # a refused call: counted, no simulated time
            if r.get("finished"):
                break
            self.left.append(r["budget"]["left_s"])
        client.bye("")


slow = SlowAgent(6)
g, ep, _ = runner.run_inproc(FETCH, slow, budget=dict(time_s=1.0))
c.ok("thinking time alone uses up a 1 s budget: budget_time with no simulated time passed", g["terminated"] == "budget_time" and g["efficiency"]["sim_time_s"] == 0.0
     and 1.0 <= g["efficiency"]["model_time_s"] < 2.0 and len(slow.left) == 2 and slow.left[0] > slow.left[1], (g["terminated"], g["efficiency"], slow.left))
paused = SlowAgent(6, paused=0.4)
g, ep, _ = runner.run_inproc(FETCH, paused, budget=dict(time_s=1.0))
c.ok("time reported as service downtime is not charged", g["terminated"] == "agent_stopped" and g["efficiency"]["model_time_s"] < 0.3 and len(paused.left) == 6, (g["terminated"], g["efficiency"]["model_time_s"]))
shutil.rmtree(runs)
c.done()
