"""Who did it (the attribution ledger: robot / physics; the resident is a passive body, not a party) and direction relative to the resident.
Headless, PASS/FAIL, non-zero exit code on failure.

  .venv/bin/python tests/unit/harness/test_attribution.py

1. Attribution: a purpose-built small scene (real MuJoCo + real behaviour layer): the robot block pushes A into B (chain), the robot lifts C and
   lets go (direct + inertia), the robot taps D so that it slides into E (inertia + chain), F falls through the air by itself (physics), the
   robot steps on a pedal and the bin lid is raised by a spring of the behaviour layer (driven).
2. A whole episode in the toy scene: the stand-in robot puts the cup at his hand; the cup's shares, the part done by the robot.
3. The direction predicate side_of_resident: standing, sitting and lying orientations.
"""
import os
import shutil

import mujoco
import numpy as np

from roboaide.harness import predicates, rules, runner
from roboaide.harness.agent.main import ScriptedAgent
from roboaide.harness.backend import MujocoBackend, Registry
from tests.helpers import TOY, TOY_SCRIPTS, Check, tmpdir

c = Check("who did it, direction")

# ---------------------------------------------------------------- 1. attribution: a purpose-built small scene
XML = """
<mujoco><compiler angle="radian"/><option timestep="0.002" integrator="implicitfast"/>
<default><geom friction="0.6 0.01 0.001" solref="0.01 1"/></default>
<worldbody>
  <geom name="floor" type="plane" size="5 5 0.1"/>
  <body name="robot_pusher" mocap="true" pos="-0.35 0 0.05"><geom type="box" size="0.05 0.08 0.05"/></body>
  <body name="box_a" pos="0 0 0.05"><freejoint/><geom type="box" size="0.05 0.05 0.05" mass="0.5"/></body>
  <body name="box_b" pos="0.25 0 0.05"><freejoint/><geom type="box" size="0.05 0.05 0.05" mass="0.5"/></body>
  <body name="box_c" pos="0 1 0.05"><freejoint/><geom type="box" size="0.05 0.05 0.05" mass="0.3"/></body>
  <body name="box_d" pos="0 -1 0.05"><freejoint/><geom type="box" size="0.05 0.05 0.05" mass="0.3"/></body>
  <body name="box_e" pos="0.3 -1 0.05"><freejoint/><geom type="box" size="0.05 0.05 0.05" mass="0.3"/></body>
  <body name="box_f" pos="1.5 1.5 0.6"><freejoint/><geom type="box" size="0.05 0.05 0.05" mass="0.3"/></body>
  <body name="bin" pos="-1.5 0 0.3"><geom type="box" size="0.15 0.15 0.3"/>
    <body name="pedal" pos="0.32 0 -0.2"><joint name="pedal" type="hinge" axis="0 1 0" range="0 0.4" damping="0.05"/><geom type="box" size="0.05 0.03 0.01" mass="0.1"/></body>
    <body name="lid" pos="-0.15 0 0.312"><joint name="lid" type="hinge" axis="0 -1 0" range="0 1.2" damping="0.2"/><geom type="box" size="0.15 0.15 0.01" pos="0.15 0 0" mass="0.3"/></body>
  </body>
  <body name="p_torso" mocap="true" pos="3 3 0.5"><geom name="p_torso_cap" type="capsule" fromto="-0.3 0 0 0.3 0 0" size="0.12" contype="0" conaffinity="0"/></body>
</worldbody></mujoco>
"""


class FakeResident:
    """The passive resident: does not move, writes nothing."""
    events = ()

    def after_physics(self):
        pass

    def state(self):
        return dict(posture="stand", hands=["L", "R"], pos=[3, 3, 0.5], shoulders={"L": [3, 3.2, 1.3], "R": [3, 2.8, 1.3]}, arm_len={"L": 0.6, "R": 0.6})

    def proximity(self):
        return dict(min_dist=None, closing=0.0, part=None)

    def set_robot_geoms(self, ids):
        pass


class FakeRobot:
    """The robot: the base block moves 0.7 m along +x during 0-1.5 s (pushes A, A then hits B); at 0.3 s it gives D a velocity (a tap);
    during 0.5-1.0 s it lifts C by 0.25 m and lets go at 1.0 s (C then falls by itself); during 1.6-2.0 s it presses the pedal fully (writing
    the pedal joint in its own step, like the stand-in's operate). Everything is written to qpos / qvel in its own step, as the test stand-in does."""

    def __init__(self, ref):
        self.ref, self.t, self.c0 = ref, 0.0, None

    def step(self, dt):
        b = self.ref[0]
        m, d = b.model, b.data
        self.t += dt
        oc, od = b.objects["box_c"], b.objects["box_d"]
        if abs(self.t - 0.3) < dt / 2:
            d.qvel[od["dadr"]] = 2.5
        if 0.5 <= self.t <= 1.0:
            if self.c0 is None:
                self.c0 = d.qpos[oc["qadr"]:oc["qadr"] + 3].copy()
            d.qpos[oc["qadr"]:oc["qadr"] + 3] = self.c0 + [0.0, 0.0, 0.25 * (self.t - 0.5) / 0.5]
            d.qvel[oc["dadr"]:oc["dadr"] + 6] = 0
        mid = m.body_mocapid[m.body("robot_pusher").id]
        if self.t <= 1.5:
            d.mocap_pos[mid][0] = -0.35 + 0.7 * self.t / 1.5
        if 1.6 <= self.t <= 2.0:
            j = m.joint("pedal")
            d.qpos[j.qposadr[0]] = 0.4 * (self.t - 1.6) / 0.4
            d.qvel[j.dofadr[0]] = 0

    def state(self):
        return dict(holding=[], pos=[0, 0, 0], speed=0.0)

    def geoms(self):
        m = self.ref[0].model
        return [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("robot")]

    def holds(self, o):
        return False


def attr_scene(xml=XML):
    from roboaide.behaviors import World
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    sim = World(m, d, [dict(name="bin", type="CoupledJoints", bind=dict(leader="pedal", follower="lid", follower_spring="lid"), params=dict(mode="follow", stiffness=2.0))], frames={}, fields={})
    ref = [None]
    b = MujocoBackend("attr", m, d, sim, FakeResident(), Registry(), object_names=["box_a", "box_b", "box_c", "box_d", "box_e", "box_f"])
    ref[0] = b
    b.attach_robot(FakeRobot(ref))
    return b


b = attr_scene()
b.start_attribution()
for _ in range(int(3.0 / b.dt)):
    b.step()
A = b.attrib
sh = {n: A.shares("object", n) for n in ("box_a", "box_b", "box_c", "box_d", "box_e", "box_f")}
fmt = lambda d: {k: round(v, 2) for k, v in d.items()} if d else d
c.ok("the robot pushes A: all of A's displacement is booked to the robot (direct contact)", sh["box_a"] and sh["box_a"]["robot"] > 0.95, fmt(sh["box_a"]))
c.ok("A hits B: B's displacement is booked to the robot too (chain, first mover)", sh["box_b"] and sh["box_b"]["robot"] > 0.95 and A.last("object", "box_b") == "robot", fmt(sh["box_b"]))
b1 = attr_scene(XML.replace('timestep="0.002"', 'timestep="0.001"'))     # the same scene at 1 ms: ticks every 0.01 s of simulated time either way
b1.start_attribution()
for _ in range(int(3.0 / b1.dt)):
    b1.step()
sh1 = {n: b1.attrib.shares("object", n) for n in ("box_a", "box_b")}
c.ok("attribution ticks every 0.01 s: 5 steps at 2 ms, 10 at 1 ms", (A.every, b1.attrib.every) == (5, 10), (A.every, b1.attrib.every))
c.ok("at 1 ms A and B are booked to the robot as at 2 ms", all(sh1[n] and sh1[n]["robot"] > 0.95 for n in sh1), {n: fmt(v) for n, v in sh1.items()})
c.ok("the robot lifts C and lets go: while held, the robot writes its pose; falling after the release is still the robot's (inertia); all of C's path is booked to the robot", A.s["path"][A.obj_index["box_c"], 0] > 0.4
     and A.s["path"][A.obj_index["box_c"], 1] < 0.01, A.s["path"][A.obj_index["box_c"]].round(3).tolist())
c.ok("the robot taps D (2.5 m/s): D sliding away is booked to the robot (its velocity + inertia)", sh["box_d"] and sh["box_d"]["robot"] > 0.95, fmt(sh["box_d"]))
c.ok("D hits E: E is booked to the robot too (inertia spreads)", sh["box_e"] and sh["box_e"]["robot"] > 0.95, fmt(sh["box_e"]))
c.ok("the ledger has only two parties, robot and physics", A.s["path"].shape[1] == 2 and set(sh["box_a"]) == {"robot", "physics"})
c.ok("F falls through the air by itself: booked to physics", sh["box_f"] and sh["box_f"]["physics"] > 0.95 and A.last("object", "box_f") == "physics", fmt(sh["box_f"]))
ps, ls = A.shares("joint", "pedal"), A.shares("joint", "lid")
c.ok("the robot presses the pedal: the pedal joint goes to the robot; the bin lid raised by the behaviour layer's spring also goes to the robot, by \"who last changed the behaviour's inputs\"", ps and ps["robot"] > 0.95 and ls and ls["robot"] > 0.95
     and float(b.data.qpos[b.model.joint("lid").qposadr[0]]) > 0.3, (fmt(ps), fmt(ls), round(float(b.data.qpos[b.model.joint("lid").qposadr[0]]), 3)))
ob = A.s["obs"].get("bin.engaged")
c.ok("the behaviour layer's state quantity bin.engaged going from false to true is booked to the robot", ob is not None and any(tr[1] == "robot" and tr[3] is True for tr in ob["transitions"]), ob and ob["transitions"])
c.ok("shares: the parties' displacement vectors add up to the total displacement (A's two shares sum to 1)", abs(sum(sh["box_a"].values()) - 1.0) < 1e-6)
rep = A.report(watch=["box_a"])
c.ok("report: each thing with each party's path, the shares and who acted last; the summary counts things by \"who mostly moved it\"", rep["summary"]["objects_moved_mostly_by"] == {"robot": 5, "physics": 1}
     and {r["thing"] for r in rep["things"]} >= {"box_a", "box_b", "box_c", "box_d", "box_e", "box_f", "pedal", "lid"}, rep["summary"])
atom = lambda **p: predicates.ATOMS["caused_by"]["fn"](b, dict(dict(mode="share", min_share="const:caused_by_min_share"), **p), rules.Constants())
c.ok("predicate caused_by: the three modes share / last / any", atom(who="robot", object="box_b") and not atom(who="physics", object="box_b") and atom(who="robot", object="box_e", mode="last")
     and atom(who="physics", object="box_f") and atom(who="robot", joint="lid") and atom(who="robot", obs="bin.engaged", mode="last") and not atom(who="robot", object="box_f", mode="any"))
c.raises("the who of caused_by can only be robot / physics", lambda: predicates.compile_formula({"caused_by": {"who": "resident", "object": "box_a"}}, "t", rules.Constants()), predicates.FormulaError, ["robot/physics"])
c.raises("the parameters of caused_by: exactly one of object / joint / obs", lambda: predicates.compile_formula({"caused_by": {"who": "robot", "object": "box_a", "joint": "lid"}}, "t", rules.Constants()), predicates.FormulaError, ["exactly one"])
# checkpoint restore: the ledger goes back with it, and going on gives the same result
b2 = attr_scene()
b2.start_attribution()
for _ in range(int(1.2 / b2.dt)):
    b2.step()
st = b2.attrib.capture()
from roboaide.harness.agent.util import pack, unpack

b2.attrib.restore(unpack(pack(st)))
for _ in range(int(1.8 / b2.dt)):
    b2.step()
c.ok("the ledger can be checkpointed: saved midway (through the checkpoint encoding) and continued, the shares equal those of an uninterrupted run", all(np.allclose(b2.attrib.s["net"][i], A.s["net"][i]) for i in range(A.n)))

# ---------------------------------------------------------------- 2. a whole toy-scene episode
runs = tmpdir("attr")
g, ep, _ = runner.run_inproc(os.path.join(TOY, "fetch-cup"), ScriptedAgent(TOY_SCRIPTS["fetch-cup"]))
cup = next(t for t in g["attribution"]["things"] if t["thing"] == "cup")
c.ok("toy fetch-cup: the cup's displacement is mostly the robot's (the stand-in writes poses directly); part done by the robot = 1.0; the grade has no part done by the resident", cup["share"]["robot"] > 0.9
     and g["robot_part_score"] == 1.0 and "resident_part_score" not in g, (cup["share"], g["robot_part_score"]))
c.ok("every milestone carries credit (who did it, how it was judged)", all("credit" in m and "components" in m["credit"] for s in g["stages"] for m in s["milestones"]))
c.ok("the one-line result states the part done by the robot", "part done by the robot 1.00" in __import__("roboaide.harness.grader", fromlist=["x"]).summary_line(g))

# ---------------------------------------------------------------- 3. direction
C = rules.Constants()
face_x = dict(shoulders={"L": [0, 0.2, 1.4], "R": [0, -0.2, 1.4]})       # standing, facing +x: right hand toward -y
side = lambda e, pt: tuple(round(v, 3) for v in predicates.side_of(e, pt, C))
c.ok("standing, facing +x: (0, -0.5) is right, (0, 0.5) is left, (0.6, 0) straight in front", side(face_x, [0, -0.5, 1])[0] > 0.1 and side(face_x, [0, 0.5, 1])[0] < -0.1 and side(face_x, [0.6, 0, 1])[1] > 0.5)
lying = dict(shoulders={"L": [-0.6, 0.18, 0.7], "R": [-0.6, -0.18, 0.7]})   # lying flat, head toward -x (west): right hand to the south (-y), "front" toward the feet (+x)
c.ok("lying flat, head to the west: the bedside table on the south side is on her right, \"front\" is toward the feet", side(lying, [-0.5, -0.8, 0.6])[0] > 0.5 and side(lying, [0.4, 0, 0.6])[1] > 0.9)


class V:
    def __init__(self, e, objs):
        self.e, self.objs = e, objs

    def resident_state(self):
        return self.e

    def frame(self, n):
        return None

    def pose(self, n):
        return (np.asarray(self.objs[n], float), np.eye(3)) if n in self.objs else None


v = V(lying, dict(cup=[-0.5, -0.8, 0.6], far=[-0.5, -2.5, 0.6], mid=[-0.2, -0.1, 0.6], foot=[0.3, 0.05, 0.6]))
so = lambda o, s: predicates.ATOMS["side_of_resident"]["fn"](v, dict(object=o, side=s, within="const:side_of_resident_max_m"), C)
c.ok("predicate side_of_resident: right, not left; too far (> 1.5 m) does not count; centred (lateral < 0.1 m) counts as neither side; toward the feet counts as front", so("cup", "right") and not so("cup", "left") and not so("far", "right")
     and not so("mid", "right") and not so("mid", "left") and so("foot", "front") and not so("cup", "front"))

shutil.rmtree(runs, ignore_errors=True)
c.done()
