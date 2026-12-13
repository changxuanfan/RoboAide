"""The contact records of roboaide/physics/contacts.py in the cases the per-step rule does not cover by itself.
  1. A cloth (2-D flex) asleep on a bar: MuJoCo 4.1 reports its contacts by element (vert -1, elem >= 0). They map to the element's
     vertex body and tree, so they are recorded when it falls asleep: the same rows and load as with sleep off, its weight on the bar.
  2. Readers that index per-geom arrays by the table's geom column skip a flex side (geom -1 would read the last geom): the cloth on a
     robot geom is not the robot touching the resident, though the last geom is a resident shape.
  3. The record of an MjData goes away with it (the registry does not keep it alive).
  4. A state write and a forward pass at the same simulation time (a teleport, mj_resetData, setting up at t = 0) make a new table;
     the time alone does not tell (a kept table would hold rows that are gone, and force() would read a contact index out of range).
  5. Several steps without an update (speed.step(m, d, n)): a body that fell asleep during them still has its contacts.
    .venv/bin/python tests/unit/physics/test_contact_records.py
"""
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from roboaide.physics import contacts

FAIL = 0


def check(name, ok, detail=""):
    global FAIL
    FAIL += 0 if ok else 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}  [{detail}]")


CLOTH = """<mujoco><option timestep="0.001"><flag sleep="{sleep}"/></option><worldbody>
<geom name="bar" type="box" size="0.5 0.5 0.05"/>
<flexcomp name="cloth" type="grid" count="4 4 1" spacing="0.05 0.05 0.05" pos="0 0 0.08" dim="2" radius="0.005" mass="0.1">
<contact condim="3" solref="0.01 1"/><edge equality="true" damping="1"/></flexcomp>
<body name="box" pos="0.3 0.3 0.1"><freejoint/><geom type="box" size="0.03 0.03 0.03"/></body></worldbody></mujoco>"""


def cloth_rows(sleep, steps=6000):
    m = mujoco.MjModel.from_xml_string(CLOTH.format(sleep=sleep))
    d = mujoco.MjData(m)
    for _ in range(steps):
        mujoco.mj_step(m, d)
        contacts.update(m, d)
    T = contacts.table(m, d)
    rows = np.flatnonzero((T.flex[:, 0] == 0) | (T.flex[:, 1] == 0))
    keys = sorted(map(tuple, np.concatenate([T.geom[rows], T.elem[rows]], 1).tolist()))
    load = sum(T.normal(i) for i in rows)
    flex_trees = np.unique(m.body_treeid[m.flex_vertbodyid])
    return dict(m=m, d=d, T=T, rows=rows, keys=keys, load=load, asleep=not np.array(d.tree_awake)[flex_trees].any(),
                weight=0.1 * abs(m.opt.gravity[2]))


on, off = cloth_rows("enable"), cloth_rows("disable")
check("the cloth is asleep (sleep on) and its contacts are no longer in data.contact", on["asleep"] and on["d"].ncon == 0, f"ncon {on['d'].ncon}")
check("asleep: its element contacts are kept, each with a body and a tree", len(on["rows"]) > 0 and (on["T"].body[on["rows"]] >= 0).sum() == len(on["rows"]) * 2
      and (on["T"].tree[on["rows"]].max(1) >= 0).all(), f"{len(on['rows'])} rows")
check("asleep: the same contact pairs (bar, element) as with sleep off", on["keys"] == off["keys"], f"{len(on['keys'])} vs {len(off['keys'])}")
check("asleep: the load on the bar is the cloth's weight, as with sleep off (within 1 %)",
      abs(on["load"] - on["weight"]) < 0.01 * on["weight"] and abs(on["load"] - off["load"]) < 0.01 * off["load"],
      f"asleep {on['load']:.4f} N, sleep off {off['load']:.4f} N, weight {on['weight']:.4f} N")


# ---- 2. a flex side in the robot-touches-resident scan
from types import SimpleNamespace

from roboaide.harness.backend import MujocoBackend

m = mujoco.MjModel.from_xml_string("""<mujoco><option timestep="0.001"/><worldbody><geom type="box" size="0.5 0.5 0.05"/>
<flexcomp name="cloth" type="grid" count="4 4 1" spacing="0.05 0.05 0.05" pos="0 0 0.08" dim="2" radius="0.005" mass="0.1">
<contact condim="3" solref="0.01 1"/><edge equality="true" damping="1"/></flexcomp>
<geom type="box" pos="5 5 0.03" size="0.03 0.03 0.03"/></worldbody></mujoco>""")      # geom 0: the bar (robot), geom 1 (the last): apart
d = mujoco.MjData(m)
for _ in range(1000):
    mujoco.mj_step(m, d)
assert m.ngeom == 2 and d.ncon > 0 and (np.asarray(d.contact.geom[:d.ncon]) < 0).any()
fake = SimpleNamespace(model=m, data=d, t=float(d.time), force_window=0.1, _force_hist=[], _force_since={},
                       _cap=np.array([False, True]), _cap_part={1: "arm"}, _rob=np.array([True, False]),
                       members=[SimpleNamespace(name="member")], _mcap=np.array([-1, 0]), _mcap_part={1: "arm"},
                       _mforce_hist={"member": []}, _mforce_since={"member": {}})
MujocoBackend._scan_contacts(fake)
check("the cloth on a robot geom (bar) is not read as the robot touching the resident's last-geom shape", fake._force_hist == [], fake._force_hist[:3])
try:
    MujocoBackend._scan_member_contacts(fake)
    hist = fake._mforce_hist["member"]
    check("nor as the robot touching a household member's last-geom shape", hist == [], hist[:3])
except Exception as e:
    check("nor as the robot touching a household member's last-geom shape", False, f"{type(e).__name__}: {e}")

# ---- 3. the registry does not keep an MjData alive
import gc
import weakref

d3 = mujoco.MjData(m)
mujoco.mj_step(m, d3)
contacts.update(m, d3)
contacts.table(m, d3).force(0)
key, ref = id(d3), weakref.ref(d3)
del d3
gc.collect()
check("a deleted MjData is freed and its record leaves the registry", ref() is None and key not in contacts.Contacts._all,
      f"alive {ref() is not None}, registered {key in contacts.Contacts._all}")

# ---- 4. same time, new contacts
BOX = """<mujoco><option timestep="0.001"><flag sleep="{sleep}"/></option><worldbody><geom type="plane" size="1 1 .1"/>
<body name="box" pos="0 0 0.03"><freejoint/><geom type="box" size="0.03 0.03 0.03"/></body></worldbody></mujoco>"""


def same_as_live(T, d):
    n = int(d.ncon)
    live = T.live >= 0
    return int(live.sum()) == n and np.array_equal(T.dist[live], d.contact.dist[:n])


for sleep in ("disable", "enable"):
    m = mujoco.MjModel.from_xml_string(BOX.format(sleep=sleep))
    d = mujoco.MjData(m)
    for _ in range(300):
        mujoco.mj_step(m, d)
        contacts.update(m, d)
    n0 = contacts.table(m, d).n
    d.qpos[2] = 0.5                                  # teleport up, same time
    mujoco.mj_forward(m, d)
    T = contacts.table(m, d)
    check(f"sleep {sleep}: teleport + forward at the same time: the table has no rows of the old pose", n0 > 0 and T.n == 0 and same_as_live(T, d),
          f"before {n0}, after {T.n}, ncon {d.ncon}")
    mujoco.mj_resetData(m, d)                        # time 0
    mujoco.mj_forward(m, d)
    T0 = contacts.table(m, d)
    d.qpos[2] = 0.029                                # set up at t = 0: put it on the floor, forward again
    mujoco.mj_forward(m, d)
    T = contacts.table(m, d)
    ok = same_as_live(T, d) and d.ncon > 0 and T.n == d.ncon
    try:
        f = [T.normal(i) for i in range(T.n)]
    except Exception as e:
        ok, f = False, repr(e)
    check(f"sleep {sleep}: mj_resetData, then a pose written and forward at t = 0: the table is the live one", ok,
          f"first {T0.n}, then {T.n}, ncon {d.ncon}, forces {f}")

# ---- 5. a catch-up after several steps
from roboaide.physics import speed

for n in (1, 2, 50):
    m = mujoco.MjModel.from_xml_string(BOX.format(sleep="enable"))
    d = mujoco.MjData(m)
    k = 0
    while d.tree_awake[0] and k < 5000:                # step with updates until one step before it falls asleep
        dd = mujoco.MjData(m)
        mujoco.mj_copyData(dd, m, d)
        mujoco.mj_step(m, dd)
        if not dd.tree_awake[0]:
            break
        mujoco.mj_step(m, d)
        contacts.update(m, d)
        k += 1
    speed.step(m, d, n)                                # it falls asleep in the first of these n steps, no update in between
    T = contacts.table(m, d)
    load = sum(T.normal(i) for i in range(T.n))
    w = float(m.body_mass[1] * abs(m.opt.gravity[2]))
    check(f"asleep during {n} step(s) without an update: its 4 contacts and its weight are kept", not d.tree_awake[0] and T.n == 4 and abs(load - w) < 0.02 * w,
          f"awake {int(d.tree_awake[0])}, rows {T.n}, load {load:.3f} N, weight {w:.3f} N")
print("FAILED" if FAIL else "ALL PASSED")
sys.exit(1 if FAIL else 0)
