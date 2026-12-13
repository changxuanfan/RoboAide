"""The same S01 episode (tiago_dual drives forward and turns) run in two fresh processes at the same time: the compiled model, the
asset pack's digest and the state hash after every call are the same, and so is the final state. (Replay against the log:
tests/unit/harness/test_replay.py.)
A failure where the asset digests differ means the pack changed between the two runs (an edit in progress), not nondeterminism.
Run: .venv/bin/python -m pytest tests/scenes/s01/test_determinism.py"""
import json
import os
import subprocess
import sys
import tempfile

import pytest

from roboaide import paths

TASK = os.path.join(paths.BENCHMARK, "s01", "tasks", "fetch-cup-right-hand")
ROBOT = "tiago_dual"
CALLS = [("robot", dict(op="state", data={})),
         ("robot", dict(op="base_velocity", data=dict(vx=0.15, vy=0.0, wz=0.0, duration=1.0))),
         ("robot", dict(op="base_velocity", data=dict(vx=0.0, vy=0.0, wz=0.4, duration=1.0))),
         ("wait", dict(seconds=0.5)),
         ("robot", dict(op="state", data={})),
         ("done", {})]


class _Agent:
    def run(self, client):
        client.hello()
        for tool, args in CALLS:
            client.call(tool, args)


def _child(out):
    from roboaide.harness import records, runner
    grade, ep, run_dir = runner.run_inproc(TASK, _Agent(), runs_root=os.path.dirname(out), run_id=os.path.basename(out) + ".run",
                                           scene_options=dict(robot=ROBOT, images="mujoco"))
    start = next(n for n in records.records(run_dir, "note") if n["what"] == "start")
    res = dict(fingerprint=start["model_fingerprint"], assets=start["assets_digest"], final=ep.b.state_hash(), steps=ep.s["steps"],
               calls=[r["state_hash"] for r in records.records(run_dir, "call")])
    with open(out, "w") as f:
        json.dump(res, f)


@pytest.mark.skipif(not os.path.isdir(paths.OBJECTS), reason="asset pack not fetched")
def test_two_processes_give_the_same_hashes():
    tmp = tempfile.mkdtemp(prefix="roboaide_determinism_")
    outs = [os.path.join(tmp, n + ".json") for n in ("a", "b")]
    procs = [subprocess.Popen([sys.executable, "-m", "tests.scenes.s01.test_determinism", "child", o], cwd=paths.ROOT,
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True) for o in outs]
    errs = [p.communicate()[1] for p in procs]
    assert all(p.returncode == 0 for p in procs), [e[-2000:] for e in errs]
    a, b = (json.load(open(o)) for o in outs)
    assert a["assets"] == b["assets"], f"the asset pack changed between the two runs ({a['assets']} vs {b['assets']}): run again on a pack nobody edits"
    assert a["fingerprint"] == b["fingerprint"], (a["fingerprint"], b["fingerprint"])
    assert a["steps"] == b["steps"] > 0
    first = next((i for i, (x, y) in enumerate(zip(a["calls"], b["calls"])) if x != y), None)
    assert first is None and len(a["calls"]) == len(b["calls"]), f"state hashes differ from call {first} on: {a['calls']} vs {b['calls']}"
    assert a["final"] == b["final"]


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "child":
    _child(sys.argv[2])
