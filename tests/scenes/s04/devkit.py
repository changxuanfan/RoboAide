"""Small benches for the S04 objects: a published object (or a few) on a floor with the room's engine settings, stepped with
their behaviours, driven by forces at named frames or joints like a hand would."""
import math

import mujoco
import numpy as np

from benchmark.s04.devices import column, wash  # noqa: F401  registers S04ThermoShower and S04VanityBasin
from roboaide.behaviors import World
from roboaide.physics import selfcollide
from roboaide.physics.asset import Asset
from roboaide.physics.step import step_capped
from tests.unit.behaviors.rig import build


class Placed:
    """One published object put into the bench: its xml, collision meshes, contacts, equality, frames (prefixed)."""

    def __init__(self, name, prefix, pos=(0, 0, 0), yaw=0.0, fixed=True, raw=True):
        self.a = Asset(name)
        self.prefix = prefix
        self.xml = self.a.body_xml(pos=pos, yaw=yaw, fixed=fixed, prefix=prefix) if raw else self.a.placed(pos[:2], yaw=yaw, z=pos[2], fixed=fixed, prefix=prefix)
        self.contact = self.a.contact_xml() + selfcollide.contact_xml(self.a, prefix, fixed=fixed, body_xml=self.xml)
        self.equality = (self.a.meta.get("equality") or "").replace("{P}", prefix + "_")
        self.frames = {f"{prefix}/{k}": dict(v, body=f"{prefix}_{v['body']}") for k, v in (self.a.meta.get("frames") or {}).items()}


class Bench:
    def __init__(self, placed, specs, extra_xml="", extra_frames=None, extra_asset=""):
        world = "".join(p.xml for p in placed) + extra_xml
        asset = "".join({p.a.name: p.a.asset_xml for p in placed}.values()) + extra_asset
        contact = "".join(p.contact for p in placed)
        equality = "".join(p.equality for p in placed)
        self.m, self.d = build(world, equality=equality, angle="degree", asset=asset, contact=contact)
        frames = {}
        for p in placed:
            frames.update(p.frames)
        frames.update(extra_frames or {})
        self.w = World(self.m, self.d, specs, frames=frames, fields={})
        self.joint_force, self.point_force = {}, []

    def j(self, name):
        return float(self.d.qpos[self.m.jnt_qposadr[self.m.joint(name).id]])

    def jdeg(self, name):
        return math.degrees(self.j(name))

    def setq(self, name, value):
        self.d.qpos[self.m.jnt_qposadr[self.m.joint(name).id]] = value
        self.d.qvel[self.m.jnt_dofadr[self.m.joint(name).id]] = 0.0
        mujoco.mj_forward(self.m, self.d)

    def obs(self, key):
        n, k = key.split(".", 1)
        return self.w.behaviors[n].s[k]

    def frame(self, body, local):
        b = self.m.body(body).id
        return self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ np.asarray(local, float)

    def _apply(self):
        own = getattr(self, "_own", None)
        if own is not None:
            self.d.qfrc_applied[:] -= own
        before = self.d.qfrc_applied.copy()
        for name, f in self.joint_force.items():
            self.d.qfrc_applied[self.m.jnt_dofadr[self.m.joint(name).id]] += f
        self._own = self.d.qfrc_applied - before
        # point forces go through xfrc_applied (a body wrench), because behaviours with a joint_force output overwrite qfrc_applied
        # of their dof (the stopper's water load): a hand pressing the part must not be wiped out by that
        self.d.xfrc_applied[:] = 0.0
        for body, local, force in self.point_force:
            bid = self.m.body(body).id
            f = np.asarray(force, float)
            self.d.xfrc_applied[bid, :3] += f
            self.d.xfrc_applied[bid, 3:] += np.cross(self.frame(body, local) - self.d.xipos[bid], f)

    def run(self, seconds, each=None):
        n = int(round(seconds / self.m.opt.timestep))
        for _ in range(n):
            if each:
                each(self)
            self._apply()
            step_capped(self.m, self.d)
            self.w.step()
        if getattr(self, "_own", None) is not None:
            self.d.qfrc_applied[:] -= self._own
            self._own = None
        self.d.xfrc_applied[:] = 0.0

    def release(self):
        self.joint_force, self.point_force = {}, []
        self.d.xfrc_applied[:] = 0.0

    def free_pos(self, body):
        return self.d.xpos[self.m.body(body).id].copy()

    def teleport(self, body, pos, quat=(1, 0, 0, 0)):
        j = self.m.body(body).jntadr[0]
        a, dv = self.m.jnt_qposadr[j], self.m.jnt_dofadr[j]
        self.d.qpos[a:a + 3] = pos
        self.d.qpos[a + 3:a + 7] = quat
        self.d.qvel[dv:dv + 6] = 0.0
        mujoco.mj_forward(self.m, self.d)

    def max_penetration(self):
        return max([-self.d.contact[i].dist for i in range(self.d.ncon)] + [0.0])


def box_xml(name, pos, half, mass, rgba="0.5 0.5 0.6 1"):
    return (f'<body name="{name}" pos="{pos[0]} {pos[1]} {pos[2]}"><freejoint/>'
            f'<geom type="box" size="{half[0]} {half[1]} {half[2]}" mass="{mass}" rgba="{rgba}" friction="0.6 0.01 0.001"/></body>')
