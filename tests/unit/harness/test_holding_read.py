"""The attribution ledger reads only what the robot holds (LineupLayer._holding()) where it used to take the robot layer's whole state()
for its "holding" field at every settlement; it still takes the whole state() at the first settlement after start or restore (that
call fills lazily computed tables, e.g. the G1 hand's opening table, in the pose of that moment, as before). The rest is the same only
if state() then changes nothing that anyone reads afterwards. For each line-up robot, along the task run path (s03 tap-left-running,
the base driven and turned, the gripper closed and opened), at ledger settlements: everything reachable from the robot layer
(its own fields, the interface, the driver and controllers, the backend and what hangs off it; the MuJoCo state array by array) is
fingerprinted after _holding() (what the ledger now calls) and again after a state() call on top of it (what it called before). The
only difference allowed is the layer's _st_cache, the end-effector poses cached per
simulation time, which nothing but state() itself reads (checked in the source). _holding() equals state()["holding"] each time.
Run: .venv/bin/python tests/unit/harness/test_holding_read.py [tiago_dual stretch3 rby1a g1]
"""
import glob
import hashlib
import os
import sys
import types

import mujoco
import numpy as np

from roboaide.harness import attribution
from roboaide.harness.runner import run_inproc
from tests.helpers import ROOT, Check

TASK = os.path.join(ROOT, "benchmark", "s03", "tasks", "tap-left-running")
ALLOWED = {"L._st_cache"}
EVERY = 7                                   # check at every 7th settlement
_SKIP = (types.FunctionType, types.BuiltinFunctionType, types.MethodType, types.ModuleType, type, mujoco.MjModel, mujoco.MjData)


def fingerprint(root):
    """{path: value or digest} for everything reachable from root through attributes and containers (first path found per object)."""
    out, seen, stack = {}, set(), [("L", root)]
    while stack:
        path, o = stack.pop()
        if o is None or isinstance(o, (bool, int, float, complex, str, bytes)):
            out[path] = repr(o)
            continue
        if id(o) in seen or isinstance(o, _SKIP):
            continue
        seen.add(id(o))
        if isinstance(o, np.ndarray):
            out[path] = (o.dtype.str, o.shape, repr(o.tolist()) if o.dtype == object else hashlib.sha1(np.ascontiguousarray(o).tobytes()).hexdigest())
        elif isinstance(o, dict):
            out[path] = ("dict", len(o))
            stack.extend((f"{path}[{k!r}]", v) for k, v in o.items())
        elif isinstance(o, (list, tuple)) or type(o).__name__ == "deque":
            out[path] = (type(o).__name__, len(o))
            stack.extend((f"{path}[{i}]", v) for i, v in enumerate(o))
        elif isinstance(o, (set, frozenset)):
            out[path] = ("set", sorted(map(repr, o)))
        else:
            attrs = dict(getattr(o, "__dict__", {}))
            for sl in getattr(type(o), "__slots__", ()):
                if hasattr(o, sl):
                    attrs[sl] = getattr(o, sl)
            out[path] = type(o).__name__
            stack.extend((f"{path}.{k}", v) for k, v in attrs.items())
    return out


def mj_arrays(d):
    return {k: getattr(d, k).tobytes() for k in dir(d) if not k.startswith("_") and isinstance(getattr(d, k, None), np.ndarray)}


class Agent:
    def __init__(self, robot):
        self.robot = robot

    def run(self, client):
        client.hello()
        vx = 0.3 if self.robot == "g1" else 0.15
        for tool, args in [("robot", dict(op="base_velocity", data=dict(vx=vx, vy=0.0, wz=0.0, duration=1.0))), ("wait", dict(seconds=1.0)),
                           ("robot", dict(op="base_velocity", data=dict(vx=0.0, vy=0.0, wz=0.4, duration=1.0))), ("wait", dict(seconds=1.0)),
                           ("robot", dict(op="gripper", data=dict(side="right", opening_m=0.0, force_n=20.0))), ("wait", dict(seconds=1.0)),
                           ("robot", dict(op="gripper", data=dict(side="right", opening_m=0.05, force_n=20.0))), ("wait", dict(seconds=1.0))]:
            client.call(tool, args)
        client.bye("script_end")
        return "script_end"


c = Check("attribution reads holding without the whole robot state")
src = [p for p in glob.glob(os.path.join(ROOT, "roboaide", "**", "*.py"), recursive=True) + glob.glob(os.path.join(ROOT, "benchmark", "**", "*.py"), recursive=True)
       if "_st_cache" in open(p).read()]
body = open(os.path.join(ROOT, "roboaide", "robots", "tool_layer.py")).read()
c.ok("_st_cache is used only in tool_layer.py, set in __init__ and read by _ee_world, which only state() calls",
     [os.path.relpath(p, ROOT) for p in src] == [os.path.join("roboaide", "robots", "tool_layer.py")] and body.count("_st_cache") == 4
     and body.count("_ee_world()") == 1 and "ee = self._ee_world()" in body, body.count("_st_cache"))

orig = attribution.Attribution.tick
for robot in sys.argv[1:] or ["tiago_dual", "stretch3", "rby1a", "g1"]:
    R = dict(n=0, checks=0, diffs=[], mj=[], held=0, raised=0)

    def tick(self, t, R=R):
        R["n"] += 1
        R["whole_first"] = R.get("whole_first", self._whole if R["n"] == 1 else None)
        L = self.b.robot
        if R["n"] % EVERY == 0 and hasattr(L, "_holding"):
            R["checks"] += 1
            held = L._holding()                 # what the ledger now does (it fills the per-time pad-contact cache _touch_t/_touch)
            f0, m0 = fingerprint(L), mj_arrays(self.b.data)
            try:
                st = L.state()
            except Exception:
                R["raised"] += 1
                st = None
            f1, m1 = fingerprint(L), mj_arrays(self.b.data)
            R["diffs"] += [k for k in sorted(set(f0) | set(f1)) if f0.get(k) != f1.get(k) and k.split("[")[0] not in ALLOWED]
            R["mj"] += [k for k in m0 if m0[k] != m1[k]]
            R["held"] += int(st is not None and st["holding"] == held)
        return orig(self, t)

    attribution.Attribution.tick = tick
    try:
        run_inproc(TASK, Agent(robot), scene_options=dict(robot=robot, images="mujoco"), budget=dict(time_s=600))
    finally:
        attribution.Attribution.tick = orig
    c.ok(f"{robot}: {R['checks']} state() calls at settlements change nothing reachable from the robot layer but _st_cache",
         R["checks"] >= 50 and not R["diffs"], R["diffs"][:6])
    c.ok(f"{robot}: the first settlement takes the whole state()", R.get("whole_first") is True)
    c.ok(f"{robot}: and no MuJoCo state array", not R["mj"], R["mj"][:6])
    c.ok(f"{robot}: state() never raised; _holding() == state()['holding'] every time", R["raised"] == 0 and R["held"] == R["checks"], (R["raised"], R["held"]))
c.done()
