"""Small benches for the S06 mechanism prototypes: build a device alone on a floor with the room's engine settings, step it with its
behaviours, and drive joints or body points like a hand would."""
import mujoco
import numpy as np

import benchmark.s06.devices  # noqa: F401  registers the S06 behaviour types
from roboaide.behaviors import World
from roboaide.physics.step import step_capped
from tests.unit.behaviors.rig import build


class Bench:
    def __init__(self, world_xml, specs, frames, fields=None, asset="", contact="", equality=""):
        self.m, self.d = build(world_xml, equality=equality, angle="degree", asset=asset, contact=contact)
        self.w = World(self.m, self.d, specs, frames=frames, fields=fields or {})
        self.joint_force = {}                # joint name -> generalized force held on
        self.point_force = []                # (body, point world, force world) held on
        self.body_torque = []                # (body, torque world) held on: an outside hand turning a part (no reaction on its parent)

    def j(self, name):
        return float(self.d.qpos[self.m.jnt_qposadr[self.m.joint(name).id]])

    def setq(self, name, value):
        self.d.qpos[self.m.jnt_qposadr[self.m.joint(name).id]] = value
        self.d.qvel[self.m.jnt_dofadr[self.m.joint(name).id]] = 0.0

    def obs(self, key):
        n, k = key.split(".", 1)
        return self.w.behaviors[n].s[k]

    def _apply(self):
        """Replace this bench's own forces of the last step, leaving what behaviours wrote (motors write qfrc_applied too)."""
        own = getattr(self, "_own", None)
        if own is not None:
            self.d.qfrc_applied[:] -= own
        before = self.d.qfrc_applied.copy()
        for name, f in self.joint_force.items():
            self.d.qfrc_applied[self.m.jnt_dofadr[self.m.joint(name).id]] += f
        for body, point, force in self.point_force:
            mujoco.mj_applyFT(self.m, self.d, np.asarray(force, float), np.zeros(3), np.asarray(point, float), self.m.body(body).id,
                              self.d.qfrc_applied)
        for body, torque in self.body_torque:
            b = self.m.body(body).id
            mujoco.mj_applyFT(self.m, self.d, np.zeros(3), np.asarray(torque, float), self.d.xipos[b], b, self.d.qfrc_applied)
        self._own = self.d.qfrc_applied - before

    def _torques(self):
        for body, torque in self.body_torque:
            b = self.m.body(body).id
            mujoco.mj_applyFT(self.m, self.d, np.zeros(3), np.asarray(torque, float), self.d.xipos[b], b, self.d.qfrc_applied)

    def run(self, seconds, each=None):
        n = int(round(seconds / self.m.opt.timestep))
        for _ in range(n):
            if each:
                each(self)
            self._apply()
            step_capped(self.m, self.d)          # the room's step function (friction cap, hooks), as in an episode
            self.w.step()
        if getattr(self, "_own", None) is not None:     # let go: remove this bench's forces, keep the behaviours'
            self.d.qfrc_applied[:] -= self._own
            self._own = None

    def point(self, body, local):
        b = self.m.body(body).id
        return self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ np.asarray(local, float)


    def turn(self, joint, target, body, gain=2.0, tmax=0.5, damp=0.1, seconds=1.5, tol_deg=3.0):
        """A hand turning a hinged part to target (rad) by an outside torque on that part alone (no reaction on its parent), eased off
        within tol_deg of the target; then let go."""
        import math
        jid = self.m.joint(joint).id
        dof = self.m.jnt_dofadr[jid]

        def each(bb):
            axis = bb.d.xmat[bb.m.body(body).id].reshape(3, 3) @ bb.m.jnt_axis[jid]
            err = target - bb.j(joint)
            tau = max(-tmax, min(tmax, gain * err)) - damp * bb.d.qvel[dof]
            bb.body_torque = [(body, axis * tau)] if abs(err) > math.radians(tol_deg) else []
        self.run(seconds, each)
        self.body_torque = []

    def teleport(self, body, pos):
        """Put a free body somewhere at rest (test set-up only, never during a measured motion)."""
        j = self.m.body(body).jntadr[0]
        a, dv = self.m.jnt_qposadr[j], self.m.jnt_dofadr[j]
        self.d.qpos[a:a + 3] = pos
        self.d.qvel[dv:dv + 6] = 0.0
