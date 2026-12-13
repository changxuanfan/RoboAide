"""Small test tools: assemble a standalone small model, apply force to joints like a gripper, PASS/FAIL records, snapshot replay comparison."""
import json
import sys

import mujoco
import numpy as np

from roboaide.physics import materials
from roboaide.physics.model import head as _room_head


# Small models use the same engine settings as the whole room (integrator, friction cone, contact softness from PHYSICS in
# roboaide/physics/model.py), so forces measured in fixture unit tests match those in the room.
def _head_rad():
    return (_room_head().replace("<mujoco>", '<mujoco><compiler angle="radian"/>', 1)
            .replace('<default class="humancap">', '<default class="nc"><geom contype="0" conaffinity="0"/></default><default class="humancap">', 1))


# Angle units:
#   HEAD has compiler angle="radian", for hand-written mechanism models (range, springref, euler written in radians).
#   Assets (Asset.body_xml in roboaide/physics/asset.py) write hinge ranges and spring zeros in degrees from the description, and the room's
#   world.head() has no compiler tag, so it compiles with MuJoCo's default degrees. An asset put straight into HEAD has its range read
#   as radians (a 180° rail becomes 180 rad, i.e. no limit) and its spring zero wrong too (-20° becomes -20 rad). Hence:
#     small models with assets use HEAD_DEG (degrees, as in the room), or build(..., angle="degree");
#     with both assets and hand-written radian parts (euler, joint ranges), write the asset in radians with body_xml(..., angle="radian").
#   The output of Asset.body_xml starts with a comment <!--asset name angle=degree or radian-->; build() raises an error when that unit
#   does not match the compile unit, so limits do not silently disappear again.


def head(angle="radian"):
    """HEAD or HEAD_DEG, built from PHYSICS now (see __getattr__)."""
    h = _head_rad()
    return h if angle == "radian" else h.replace('<compiler angle="radian"/>', '<compiler angle="degree"/>', 1)


def __getattr__(name):
    """rig.HEAD / rig.HEAD_DEG are built from PHYSICS when read, so a change of PHYSICS["timestep"] after import applies (a string made
    at import kept the old values: a timestep A/B in one process silently ran everything at the import-time step)."""
    if name in ("HEAD", "HEAD_DEG"):
        return head("radian" if name == "HEAD" else "degree")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def build(world_xml, equality="", actuator="", contact="", angle="radian", asset=""):
    """Returns (model, data). world_xml is the content of <worldbody>. A geom with class="nc" does not collide (for parts used only to
    test a mechanism).
    angle: unit of angles in world_xml. Hand-written mechanisms default to "radian"; with assets (Asset.body_xml writes degrees by
    default) use "degree".
    asset: content of <asset> (the asset's asset_xml: collision meshes)."""
    wrong = "angle=degree-->" if angle == "radian" else "angle=radian-->"
    if wrong in world_xml:
        raise ValueError(f"testkit.build: world_xml contains an asset written in {'degrees' if angle == 'radian' else 'radians'} (Asset.body_xml) "
                         f"but is compiled in {'radians' if angle == 'radian' else 'degrees'}. "
                         f"Use build(..., angle=\"{'degree' if angle == 'radian' else 'radian'}\"), or set the asset body_xml's angle to match the compile unit")
    xml = (head(angle) + "<asset>" + asset + "</asset>" + '<worldbody><geom name="floor" type="plane" size="5 5 .1"/>' + world_xml + "</worldbody><equality>" + equality
           + "</equality><actuator>" + actuator + "</actuator><contact>" + contact + "</contact></mujoco>")
    m = mujoco.MjModel.from_xml_string(xml)
    materials.constraint_floor(m)                       # as a room's compile (model.compile_scene)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


class Check:
    def __init__(self, title):
        self.fail = 0
        print(f"== {title}")

    def ok(self, name, cond, detail=""):
        self.fail += 0 if cond else 1
        print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail != "" else ""))
        return bool(cond)

    def raises(self, name, fn, exc, must_contain=()):
        try:
            fn()
        except exc as e:
            msg = str(e)
            return self.ok(name, all(s in msg for s in must_contain), msg[:150])
        return self.ok(name, False, "no error raised")

    def done(self):
        print(f"== {'all passed' if not self.fail else f'{self.fail} failed'}")
        sys.exit(1 if self.fail else 0)


def dof(m, joint):
    return int(m.jnt_dofadr[m.joint(joint).id])


def q(m, d, joint):
    return float(d.qpos[m.jnt_qposadr[m.joint(joint).id]])


def push(world, joint, force, seconds):
    """Apply a constant force/torque to the joint for seconds (like a finger pressing), then remove it."""
    m, d = world.model, world.data
    i = dof(m, joint)
    d.qfrc_applied[i] = force
    world.advance(int(round(seconds / m.opt.timestep)))
    d.qfrc_applied[i] = 0.0


def push_body(world, body, wrench, seconds):
    """Apply a constant force and torque (6 numbers, world frame) at the body's CoM for seconds, then remove it."""
    m, d = world.model, world.data
    b = m.body(body).id
    d.xfrc_applied[b] = wrench
    world.advance(int(round(seconds / m.opt.timestep)))
    d.xfrc_applied[b] = 0.0


def place(world, joint, pos, quat=(1, 0, 0, 0)):
    """Put a free body directly at a pose with zero velocity (like a gripper placing it there and letting go)."""
    m, d = world.model, world.data
    j = m.joint(joint).id
    a, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
    d.qpos[a:a + 3], d.qpos[a + 3:a + 7], d.qvel[v:v + 6] = pos, quat, 0
    mujoco.mj_forward(m, d)


def snapshot(world):
    return json.dumps(world.observables(), sort_keys=True, ensure_ascii=False, default=float), world.data.qpos.copy()


def roundtrip(world, script, n, advance=None):
    """Snapshot -> n steps -> restore -> n steps again: are the public state quantities and qpos bit-identical both times? script(k)
    applies forces before step k and must depend only on k.
    advance() takes one physics step, world.advance(1) by default; pass your own when the scene also has an resident to hold.
    Returns (state quantities equal, qpos equal, restored state equals the snapshot moment)."""
    advance = advance or (lambda: world.advance(1))
    st = world.capture_state()
    before = snapshot(world)
    for k in range(n):
        script(k)
        advance()
    a = snapshot(world)
    ev_a = list(world.timeline.events)
    world.restore_state(st)
    back = snapshot(world)
    for k in range(n):
        script(k)
        advance()
    b = snapshot(world)
    return a[0] == b[0] and ev_a == list(world.timeline.events), bool(np.array_equal(a[1], b[1])), back[0] == before[0] and bool(np.array_equal(back[1], before[1]))
