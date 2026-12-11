"""A real resume in the full room S01, for each of the four robots: an episode whose simulation process is killed after its sixth
tool call must equal the uninterrupted episode exactly when it is resumed -- the state hash after every call, the grade, the motion
record. Checkpoints are five simulated seconds apart, so the newest one is two or three calls old and the calls after it are done
again from the log. Separate processes, as in a batch. Slow (three room builds per robot).
Run: .venv/bin/python tests/unit/robots/test_resume_in_room.py [robot ...]"""
import os
import shutil
import sys

from roboaide.harness import records, runner
from roboaide.robots.interface import NAMES
from tests.helpers import S01, Check, tmpdir

c = Check("resume in the full room")
runs = tmpdir("resume_room")
TASK = os.path.join(S01, "fetch-cup-right-hand")
move = lambda **data: dict(tool="robot", args=dict(op="base_velocity", data=data))
SCRIPT = [move(vx=0.2, vy=0.0, wz=0.0, duration=1.5), dict(tool="wait", args=dict(seconds=1.0)), move(vx=0.0, vy=0.0, wz=0.4, duration=1.0),
          dict(tool="wait", args=dict(seconds=1.0)), move(vx=0.15, vy=0.0, wz=0.0, duration=1.0), dict(tool="wait", args=dict(seconds=0.5)), move(vx=-0.15, vy=0.0, wz=0.0, duration=1.0), dict(tool="wait", args=dict(seconds=0.5)), dict(tool="done")]
hashes = lambda d: [r["state_hash"] for r in records.records(d, "call")]
notes = lambda d, what: [n for n in records.records(d, "note") if n["what"] == what]

for name in (sys.argv[1:] or NAMES):
    opts = dict(robot=name, images="mujoco")
    agent = dict(kind="scripted", calls=SCRIPT)
    d1, g1 = runner.run_task(TASK, agent, runs_root=runs, run_id=name + "_whole", scene_options=opts)
    c.ok(f"{name}: the uninterrupted episode runs to done", g1.get("valid") and g1.get("terminated") == "done", g1.get("terminated"))
    d2 = runner.prepare_run(TASK, runs, robot_agent=agent, run_id=name + "_killed", scene_options=opts)
    os.environ["ROBOAIDE_TEST_DIE_AFTER_CALL"] = "6"
    try:
        g2 = runner.run(d2)
    finally:
        del os.environ["ROBOAIDE_TEST_DIE_AFTER_CALL"]
    c.ok(f"{name}: killed after the sixth call, the episode is left interrupted with its checkpoints", g2.get("valid") is False and runner.state(d2) == "interrupted"
         and os.path.exists(os.path.join(d2, "checkpoint.bin")), g2)
    kb = os.path.getsize(os.path.join(d2, "checkpoint.bin")) / 1024 if os.path.exists(os.path.join(d2, "checkpoint.bin")) else 0
    g3 = runner.resume(d2)
    rs = notes(d2, "resume")
    c.ok(f"{name}: resumed from a checkpoint taken during the episode ({kb:.0f} KB), the calls finished after it done again with the recorded state hashes, runs to done",
         g3.get("terminated") == "done" and len(rs) == 1 and rs[0]["checkpoint_calls"] >= 1 and rs[0]["done_again"] >= 1 and rs[0]["checkpoint_calls"] + rs[0]["done_again"] == 6
         and rs[0]["calls"] == 6 and "state_hash_mismatches" not in rs[0], (g3.get("terminated"), rs))
    diff = runner._grade_diff(g1, g3)
    c.ok(f"{name}: the resumed episode equals the uninterrupted one: the state hash after every call and the grade", hashes(d2) == hashes(d1) and len(hashes(d1)) == len(SCRIPT) and diff == [],
         ([a == b for a, b in zip(hashes(d1), hashes(d2))], diff[:3]))
    m1, m2 = [list(records.read_motion(d)[1]) for d in (d1, d2)]
    c.ok(f"{name}: the motion records are equal frame by frame", len(m1) == len(m2) and all(a[0] == b[0] and (a[1] == b[1]).all() for a, b in zip(m1, m2)), (len(m1), len(m2)))
shutil.rmtree(runs)
c.done()
