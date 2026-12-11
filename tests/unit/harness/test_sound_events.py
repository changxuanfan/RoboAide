"""Sound events through the harness (toy scene). Run: .venv/bin/python tests/unit/harness/test_sound_events.py

The toy scene's sounds option emits sound events at fixed simulation times. They must reach:
  1. the robot: the response of the first tool call after each sound carries it as sound_events (kind, source, time, loudness; no position);
  2. the event log as events of type sound (with the position), which the event predicate reads;
  3. the predicate any_sound, inside eventually / never.
"""
import os

import yaml

from roboaide.harness import records, runner
from roboaide.harness.agent.main import ScriptedAgent
from roboaide.harness.task import Task
from tests.helpers import Check, calls, tmpdir

c = Check("sound events")
runs = tmpdir("sound")
CANARY = "ROBOAIDE-PRIVATE-CANARY-sound-test-0000"
SOUNDS = [dict(t=2.0, source="kettle", kind="kettle_click", loudness_db=55.0), dict(t=5.0, source="call", kind="call_bell", loudness_db=70.0)]


def make_task(name, grader, meta=None):
    d = os.path.join(runs, "tasks", name)
    os.makedirs(d)
    w = lambda rel, obj: yaml.safe_dump(obj, open(os.path.join(d, rel), "w"), allow_unicode=True, sort_keys=False)
    w("public.yaml", dict(instruction=None, opening="You are a care robot.", tool_profile="standin_skills"))
    for st in grader.get("stages", ()):
        st.setdefault("instruction", dict(source="event"))
    w("private.yaml", dict(
        meta={"schema_version": 1, "id": f"sound-{name}", "title": name, "scene": "toy", "adapter": "tests.scenes.toy.scene", "split": "dev", "class": "care", "scene_options": dict(sounds=SOUNDS)} | (meta or {}),
        role_card=dict(canary=CANARY, persona="P3", posture="lying", goal="rest"),
        initial_state=dict(canary=CANARY),
        randomization=dict(canary=CANARY, base_seed=11, episodes=1),
        grader=dict(canary=CANARY) | grader))
    return d


ms = lambda when_by_id: [dict(id=k, when=v) for k, v in when_by_id.items()]
G = dict(stages=[dict(id="s", success=dict(eventually=dict(any_sound=dict(kind="kettle_click"))), milestones=ms({
    "bell_any_source": dict(eventually=dict(any_sound=dict(kind="call_bell"))),
    "bell_from_call": dict(eventually=dict(any_sound=dict(kind="call_bell", source="call"))),
    "bell_from_kettle": dict(eventually=dict(any_sound=dict(kind="call_bell", source="kettle"))),
    "any_sound_at_all": dict(eventually=dict(any_sound={})),
    "no_alarm": dict(never=dict(any_sound=dict(kind="smoke_alarm"))),
    "click_event": dict(event=dict(type="sound", src="scene", where={"kind": "kettle_click", "source": "kettle"})),
    "alarm_event": dict(event=dict(type="sound", where={"kind": "smoke_alarm"})),
}))])
T = make_task("heard", G)
c.ok("a task with any_sound (with and without kind / source) and sound events passes the task checks", Task(T) is not None)
seq = [("wait", dict(seconds=1.0)), ("wait", dict(seconds=2.0)), ("wait", dict(seconds=1.0)), ("wait", dict(seconds=2.5)), ("done", {})]
g, ep, d = runner.run_inproc(T, ScriptedAgent(calls(seq)), runs_root=runs, run_id="heard")
A = list(records.records(d, "call"))
heard = [r["response"].get("sound_events") for r in A]
c.ok("the robot hears each sound once, in the response of the first call after it: none, kettle click, none, call bell, none",
     [None if h is None else [e["kind"] for e in h] for h in heard] == [None, ["kettle_click"], None, ["call_bell"], None], heard)
c.ok("what the robot hears: t (on the episode clock, as sim_time), source, kind, loudness_db, and no position (ground truth)",
     heard[1] and set(heard[1][0]) == {"t", "source", "kind", "loudness_db"} and heard[1][0]["source"] == "kettle" and heard[1][0]["loudness_db"] == 55.0
     and abs(heard[1][0]["t"] - (2.0 - ep.s["t0"])) < 0.01, heard[1])
evs = [e for e in records.records(d, "event") if e["type"] == "sound"]
c.ok("the event log has both sounds as type sound, src scene, with seq and position field", [(e["kind"], e["source"], e["seq"]) for e in evs] == [("kettle_click", "kettle", 1), ("call_bell", "call", 2)]
     and all("pos" in e for e in evs), evs)
st = g["stages"][0]
m = {x["id"]: x["done"] for x in st["milestones"]}
c.ok("eventually any_sound kettle_click: the stage succeeds", st["success"] is True, st.get("tree", {}).get("value"))
c.ok("any_sound filters by kind and source; any_sound with no arguments matches any sound; never smoke_alarm holds",
     m["bell_any_source"] and m["bell_from_call"] and not m["bell_from_kettle"] and m["any_sound_at_all"] and m["no_alarm"], m)
c.ok("the event predicate sees the sound events by kind and source", m["click_event"] and not m["alarm_event"], m)

T2 = make_task("quiet", dict(stages=[dict(id="s", success=dict(eventually=dict(any_sound=dict(kind="kettle_click"))))]), meta={"scene_options": dict(sounds=[])})
g2, _, d2 = runner.run_inproc(T2, ScriptedAgent(calls(seq)), runs_root=runs, run_id="quiet")
c.ok("without sounds: no sound_events in any response, no sound events in the log, the stage fails",
     all("sound_events" not in r["response"] for r in records.records(d2, "call")) and not [e for e in records.records(d2, "event") if e["type"] == "sound"]
     and g2["stages"][0]["success"] is False)
c.done()
