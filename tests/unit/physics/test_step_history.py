"""The per-room history physics/step.py keeps outside the engine state (the friction-cap averages, _CAP_STATE, and the record of the
on-demand switch of predicted contacts, _SPEC_DATA): an entry is dropped when its MjData is collected, and a new MjData that gets
the id of a collected one starts with no history (spec_stats zero, nothing captured).
Run: .venv/bin/python tests/unit/physics/test_step_history.py"""
import gc
import os
import sys

import mujoco

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from roboaide.physics import step

FAIL = 0


def check(name, ok, detail=""):
    global FAIL
    FAIL += 0 if ok else 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}  [{detail}]")


XML = '''<mujoco><option timestep="0.001" integrator="discrete"><flag speculative="enable"/></option><worldbody><geom type="plane" size="2 2 .1"/>
<body pos="0 0 0.05"><freejoint/><geom type="box" size="0.05 0.05 0.05"/></body></worldbody></mujoco>'''
m = mujoco.MjModel.from_xml_string(XML)


def stepped(n=50):
    d = mujoco.MjData(m)
    d.qvel[0] = 0.5                                            # sliding: the cap keeps per-tree history
    step.step_capped(m, d, n)
    return d


d = stepped()
k = id(d)
check("a stepped room has cap and predicted-contact history", k in step._CAP_STATE and k in step._SPEC_DATA and step.spec_stats(d)["steps"] == 50,
      step.spec_stats(d))
saved = step.capture_state(d)
del d
gc.collect()
check("collected: both entries are gone at once (no other room had to register)", k not in step._CAP_STATE and k not in step._SPEC_DATA,
      (k in step._CAP_STATE, k in step._SPEC_DATA))

for _ in range(200):                                           # a new MjData at the id of a collected one must not see its history
    d = stepped()
    k = id(d)
    del d
    gc.collect()
    d2 = mujoco.MjData(m)
    if id(d2) == k:
        break
    del d2
else:
    d2 = None
if d2 is not None:
    step._SPEC_DATA[k] = dict(ref=lambda: None, t=0.0, q=None, steps=7, on_steps=7)     # a stale entry left at that id
    check("a new MjData at a reused id: no history read (spec_stats zero, nothing captured)",
          step.spec_stats(d2) == dict(steps=0, on_steps=0) and not step.capture_state(d2)["spec"], step.spec_stats(d2))
    del step._SPEC_DATA[k]
else:
    step._SPEC_DATA[-1] = dict(ref=lambda: None, t=0.0, q=None, steps=7, on_steps=7)
    print("(no id reuse in 200 tries: the stale-entry check runs through _history directly)")
    d2 = mujoco.MjData(m)
    check("a stale entry is never returned for another MjData", step._history(step._SPEC_DATA, d2) is None)
    del step._SPEC_DATA[-1]
d3 = mujoco.MjData(m)
step.restore_state(d3, saved)
check("restore_state gives the history back to another room", step.spec_stats(d3)["steps"] == 50, step.spec_stats(d3))
k3 = id(d3)
del d3
gc.collect()
check("a restored room's history is dropped when it is collected", k3 not in step._SPEC_DATA and k3 not in step._CAP_STATE)
sys.exit(1 if FAIL else 0)
