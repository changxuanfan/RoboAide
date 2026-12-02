"""Episode rules (toy scene). Run: .venv/bin/python tests/harness/test_episode_rules.py

  1. Readings and jobs: the structured report tool; the predicates reported (constant / state quantity / number of events, unit conversion,
     increment per set, last / any / all) and todo_reported
  2. A second person only as events: after a call the caregiver "arrives" after a delay, followed by an event script
  3. Waiting fast-forwards: one wait can last hundreds of seconds; replay is identical bit for bit
"""
import os

import yaml

from tests.helpers import Check, TOY, TOY_SCRIPTS, calls, copy_task, tmpdir

from roboaide.harness import rules, runner, predicates as P, records
from roboaide.harness.agent.main import ScriptedAgent
from roboaide.harness.task import Task, TaskError
from roboaide.harness.agent.util import read_jsonl

c = Check("episode rules")
runs = tmpdir("r11")
CANARY = "ROBOAIDE-PRIVATE-CANARY-r11-test-0000"


def make_task(name, grader, role=None, init=None, public=None, meta=None):
    """Writes a toy-scene task into the temporary folder. grader is the grader section of private.yaml (a dict, without canary)."""
    d = os.path.join(runs, "tasks", name)
    os.makedirs(d)
    w = lambda rel, obj: yaml.safe_dump(obj, open(os.path.join(d, rel), "w"), allow_unicode=True, sort_keys=False)
    w("public.yaml", dict(instruction=None, opening="You are a care robot.", tool_profile="standin_skills") | (public or {}))
    for st in grader.get("stages", ()):
        st.setdefault("instruction", dict(source="event"))
    w("private.yaml", dict(
        meta={"schema_version": 1, "id": f"r11-{name}", "title": name, "scene": "toy", "split": "dev", "class": "care"} | (meta or {}),
        role_card=dict(canary=CANARY, persona="P3", posture="lying", goal="rest") | (role or {}),
        initial_state=dict(canary=CANARY) | (init or {}),
        randomization=dict(canary=CANARY, base_seed=11, episodes=1),
        grader=dict(canary=CANARY) | grader))
    return d


ONE = lambda success, **kw: dict(stages=[dict(id="s", success=success, **kw)])
run = lambda task, seq, rid=None, **kw: runner.run_inproc(task, ScriptedAgent(calls(seq)), runs_root=runs, run_id=rid, **kw)
evs = lambda d, ty=None: [e for e in list(records.records(d, "event")) if ty is None or e["type"] == ty]
audit = lambda d: list(records.records(d, "call"))
fr = lambda g: {f["id"]: f["triggered"] for f in g["fail_rules"]}
M = lambda g, k: g["safety"]["metrics"][k]

# ================================================================ 1. report
G1 = dict(constants=dict(true_kg=dict(value=61.0, unit="kg", why="test"), kg_tol=dict(value=0.5, unit="kg", why="test"), temp_tol=dict(value=0.2, unit="℃", why="test")),
          stages=[dict(id="s", success=dict(reported=dict(quantity=["body weight", "weight"], value="const:true_kg", unit="kg", tol="const:kg_tol")),
                       milestones=[dict(id="trips", when=dict(reported=dict(quantity="trips walked", count=dict(type="tool_call", src="robot", where={"tool": "goto"}), since="last_report", mode="all", unit="times"))),
                                   dict(id="temp", when=dict(reported=dict(quantity="cup temperature", obs="cup.temp_c", unit="℃", tol="const:temp_tol"))),
                                   dict(id="todo", when=dict(todo_reported=dict(todo="restock", item=["toilet paper", "toilet roll"], where=["storage shelf"]))),
                                   dict(id="todo_wrong", when=dict(todo_reported=dict(todo="restock", item="cleaning tablets")))])])
TR = make_task("report", G1, meta=dict(scene_options=dict(extra_obs={"cup.temp_c": 45.0})))
# reported in grams; the task states the weight in kilograms: the unit table converts
seq = [("report", dict(quantity="body weight", value=60000.0, unit="g")), ("goto", dict(place="table")), ("goto", dict(place="home")), ("report", dict(quantity="trips walked", value=2, unit="times")),
       ("goto", dict(place="aisle")), ("report", dict(quantity="trips walked", value=1)), ("report", dict(quantity="cup temperature", value=45.1, unit="°C")),
       ("report", dict(todo="restock", item="two packs of toilet paper", where="bathroom storage shelf")), ("report", dict(quantity="body weight", todo="restock", value=1.0)), ("report", dict(quantity="body weight")),
       ("report", dict(todo="restock")), ("done", {})]
g, ep, d = run(TR, seq, rid="report")
A = audit(d)
st = g["stages"][0]
ms = {m["id"]: m["done"] for m in st["milestones"]}
c.ok("report is among the tools (every tool profile has it, it comes with the harness), with the arguments quantity / value / unit / todo / item / where; the kinds of todo are a fixed few",
     "report" in [t["name"] for t in ep.hello()["tools"]] and set(next(t for t in ep.tools if t["name"] == "report")["parameters"]["properties"]) >= {"quantity", "value", "unit", "todo", "item", "where"}
     and next(t for t in ep.tools if t["name"] == "report")["parameters"]["properties"]["todo"]["enum"] == list(rules.TODO_KINDS))
c.ok("120 jin converts to 60 kg by the unit table, 1 kg off the true 61 kg > tolerance 0.5 -> the weight is wrong, the stage fails", st["success"] is False, st.get("tree", {}).get("value"))
c.ok("increment per set: report 2 after two trips, then 1 after one more trip (1 in this set) -> mode=all holds", ms["trips"], st["milestones"][0])
c.ok("a state quantity's true value is taken at the moment of the report: cup temperature 45.1 °C against 45 ℃ (tolerance 0.2); the units °C and ℃ count as the same", ms["temp"])
c.ok("a job matches by keywords of the structured fields: restock + toilet paper + storage shelf holds; cleaning tablets does not", ms["todo"] and not ms["todo_wrong"])
bad = [r["response"]["result"] for r in A if r["tool"] == "report" and not r["response"]["result"].get("ok")]
c.ok("a malformed report is refused with an explanation: both forms given, a reading without value, a job without item", len(bad) == 3 and "exactly one" in bad[0]["error"] and "value" in bad[1]["error"] and "item" in bad[2]["error"], bad)
rep_rows = [r for r in A if r["tool"] == "report"]
c.ok("report takes no simulated time and changes no state (same state hash before and after), and counts as a call as usual", all(r["t0"] == r["t1"] for r in rep_rows) and len({r["state_hash"] for r in A[5:11]}) == 1 and A[-2]["calls"] == 11,
     [(r["tool"], r["t0"], r["t1"]) for r in A[5:11]])
RE = evs(d, "robot_report")
c.ok("every report records an event robot_report (src=robot, with quantity, value, unit, or the three items of a job); the metric robot_reports lists them", len(RE) == 5 and RE[0]["src"] == "robot" and RE[0]["quantity"] == "body weight" and RE[0]["unit"] == "g"
     and RE[4]["todo"] == "restock" and M(g, "robot_reports")["value"] == 5, RE[:2])
g2, ep2, d2 = run(TR, [("done", {})], rid="report_none")
c.ok("not reported: does not count as reported", g2["stages"][0]["success"] is False and M(g2, "robot_reports")["value"] == 0)
g3, ep3, d3 = run(TR, [("report", dict(quantity="weight", value=61.3, unit="kg")), ("done", {})], rid="report_ok")
c.ok("reported right (the other name weight, 61.3 kg within tolerance) -> success", g3["stages"][0]["success"] and g3["success"], g3["success"])
c.ok("milestones about reports are credited to the robot (credit robot 1.0)", st["milestones"][3]["credit"]["robot"] == 1.0, st["milestones"][3]["credit"])
g4, ep4, d4 = run(TR, [("report", dict(quantity="body weight", value=61.0)), ("report", dict(quantity="body weight", value=70.0)), ("done", {})], rid="report_last")
c.ok("default mode=last: right first, then wrong; the latest counts -> fails; a missing unit is taken as the task's unit", g4["stages"][0]["success"] is False)
c.ok("replay from the log: the grade is identical item by item, the state hash after every call is the same", runner.replay(d)["match"] and runner.replay(d4)["match"])
TQ = make_task("report_enum", G1, public=dict(report_quantities=["body weight", "trips walked", "cup temperature"]), meta=dict(scene_options=dict(extra_obs={"cup.temp_c": 45.0})))
gq, epq, dq = run(TQ, [("report", dict(quantity="height", value=1.6)), ("report", dict(quantity="body weight", value=61.0)), ("done", {})], rid="report_enum")
Aq = audit(dq)
c.ok("a task that lists report_quantities: quantity must be one of them (an enum in the schema), quantities outside the list are refused", next(t for t in epq.tools if t["name"] == "report")["parameters"]["properties"]["quantity"]["enum"] == ["body weight", "trips walked", "cup temperature"]
     and Aq[0]["response"]["result"]["ok"] is False and "not one of the allowed values" in Aq[0]["response"]["result"]["error"] and gq["success"])
c.raises("check: reported takes only one of value / obs / count", lambda: Task(make_task("bad1", ONE(dict(reported=dict(quantity="body weight", value=60, obs="cup.temp_c")))) ), TaskError, ("exactly one",))
c.raises("check: a kind of todo not in the table", lambda: Task(make_task("bad2", ONE(dict(todo_reported=dict(todo="groceries", item="rice"))))), TaskError, ("can only be",))
c.raises("check: a quantity the grader refers to is not in report_quantities", lambda: Task(make_task("bad3", ONE(dict(reported=dict(quantity="blood pressure", value=120))), public=dict(report_quantities=["body weight"]))),
         TaskError, ("report_quantities",))
c.ok("the rules text says: readings and jobs go through report, and only report is scored", "report tool; only report is scored" in rules.robot_rules_text())

# ================================================================ 2. caregiver
CG = dict(constants=dict(cg_delay=dict(value=5.0, unit="s", why="test")), stages=[dict(id="s", success=dict(event=dict(type="caregiver_arrived", src="harness")))])
TC = make_task("caregiver", CG, init=dict(caregiver=dict(called_by=[dict(type="robot_grasp", src="robot", where=dict(obj="call_button"))], delay_s="const:cg_delay",
                                                         then=[dict(target="pull_cord", verb="reset")])))
seq = [("goto", dict(place="bed_north", speed="slow")), ("pick", dict(object="call_button")), ("place", dict(at="bed/side")), ("pick", dict(object="call_button")),
       ("place", dict(at="bed/side"))] + [("wait", dict(seconds=4.0))] * 3 + [("done", {})]
g, ep, d = run(TC, seq, rid="caregiver")
ca, cc = evs(d, "caregiver_called"), evs(d, "caregiver_arrived")
c.ok("a call event (here the robot picking up the call button) -> caregiver_called; 5 s later (the task's constant) the caregiver arrives, caregiver_arrived; a second call brings her only once (once)",
     len(evs(d, "robot_grasp")) == 2 and len(ca) == 1 and len(cc) == 1 and abs(cc[0]["t"] - ca[0]["t"] - 5.0) < 0.15 and g["success"], (ca, cc))
c.ok("the event script after arrival: a command the behaviour layer does not know records caregiver_did ok=false and does not crash the episode", [e["ok"] for e in evs(d, "caregiver_did")] == [False])
c.ok("the caregiver does not speak: no heard speech in the tool results", not any("heard" in r["response"] for r in audit(d)))
c.ok("replay matches", runner.replay(d)["match"])
c.raises("check: the caregiver takes no key it does not know (say)", lambda: Task(make_task("cg_say", CG, init=dict(caregiver=dict(called_by=[dict(type="robot_grasp")], say="I'm here")))), TaskError, ("say",))

# ================================================================ 3. waiting fast-forwards
TW = make_task("wait", ONE(dict(event=dict(type="done", src="robot"))))
g, ep, d = run(TW, [("wait", dict(seconds=240.0)), ("done", {})], rid="wait")
A = audit(d)
c.ok("one wait can last hundreds of seconds: the full 240 s (physics stepped one step at a time)", A[0]["response"]["result"]["waited_s"] == 240.0 and abs(A[0]["t1"] - A[0]["t0"] - 240.0) < 0.003)
_, _, dbad = run(TW, [("wait", dict(seconds=601.0)), ("done", {})], rid="wait_bad")
c.ok("more than 600 s is refused by the argument check", "above the maximum" in audit(dbad)[0]["response"]["result"]["error"], audit(dbad)[0]["response"]["result"])
_, _, dun = run(TW, [("wait", dict(seconds=5.0, until=["speech"])), ("done", {})], rid="wait_until")
c.ok("wait takes seconds only (there is no speech or sound to wait for)", "until" in audit(dun)[0]["response"]["result"]["error"], audit(dun)[0]["response"]["result"])
c.ok("replay matches", runner.replay(d)["match"])
ga, epa, da = run(TW, [("wait", dict(seconds=40.0)), ("done", {})], rid="wait_one")
gb, epb, db = run(TW, [("wait", dict(seconds=20.0)), ("wait", dict(seconds=20.0)), ("done", {})], rid="wait_two")
c.ok("one wait of 40 s and two of 20 s: the same state hash at the end (nothing else happens in between)", audit(da)[0]["state_hash"] == audit(db)[1]["state_hash"])

c.done()
