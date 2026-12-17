"""Prepare the occupied changing station without transporting cargo over the infant."""
import mujoco
import numpy as np

from roboaide.physics import contacts

from .handling import Handling
from .handling import prepare as prepare_base

__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_changing_rx"
OPTIONS = {'robot': 'rby1a', 'setup': 'nursery_changing_rx', 'nursery_service': 'D06-29', 'robot_pose': 'door'}
SETUP = {'outcomes': ['packet', 'pump'], 'hold': 0.5, 'changing': True, 'clear_chair': True}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1


def _world_boxes(b, geoms):
    """World-aligned envelopes of individual collision shapes, including rotated meshes."""
    box = b.model.geom_aabb[geoms]
    basis = b.data.geom_xmat[geoms].reshape(-1, 3, 3)
    centers = b.data.geom_xpos[geoms] + np.einsum("ijk,ik->ij", basis, box[:, :3])
    extent = np.einsum("ijk,ik->ij", abs(basis), box[:, 3:])
    return centers - extent, centers + extent


def _overhead(baby, cargo):
    low, high = baby
    lo, hi = cargo
    # Exclude cargo below the changing pad and objects beside the baby's footprint.
    near = ((hi[:, 2] > low[:, 2].min()) &
            (hi[:, :2] > low[:, :2].min(axis=0)).all(axis=1) &
            (lo[:, :2] < high[:, :2].max(axis=0)).all(axis=1))
    if not near.any():
        return False
    overlap = (hi[near, None, :] > low).all(axis=2)
    overlap &= (lo[near, None, :2] < high[:, :2]).all(axis=2)
    return bool(overlap.any())


class Changing(Handling):
    def initialize(self, b):
        super().initialize(b)
        m = b.model
        live = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        self.baby_shapes = np.flatnonzero(live & self.infant[m.geom_bodyid])
        # Registry entries include jointed switches and the mounted work lamp.
        # Only free assemblies can be transported from one support to another.
        roots = m.body_rootid[m.geom_bodyid]
        free = m.body_jntadr[roots]
        loose = (free >= 0) & (m.jnt_type[free] == mujoco.mjtJoint.mjJNT_FREE)
        self.portable = np.flatnonzero(live & b._portable & loose)
        self.protected = b._rob | (b._portable & loose)
        self.origin_xyz = b.data.geom_xpos[self.portable].copy()
        from ..family_access import RightAccess
        self.access = RightAccess(b) if getattr(b, "family_key", None) else None
        if not self.baby_shapes.size or not self.portable.size:
            raise ValueError("Missing changing station collision shapes")

    def evaluate(self, b):
        good, bad = super().evaluate(b)
        # Check loose bodies as well as actively held ones, including a release mid-flight.
        # Static overhead articles are not being carried. Include any held
        # article and any loose collider displaced beyond 1 mm of rest jitter.
        moved = np.linalg.norm(b.data.geom_xpos[self.portable] - self.origin_xyz, axis=1) > .001
        for name in b.robot.state()["holding"]:
            if name in b.objects:
                moved |= np.isin(self.portable, b.objects[name]["geoms"])
        if moved.any():
            bad |= _overhead(_world_boxes(b, self.baby_shapes), _world_boxes(b, self.portable[moved]))
        t = contacts.table(b.model, b.data)
        others = t.geom[:, ::-1]
        forbidden = (others >= 0) & self.protected[others]
        bad |= np.any(self.infant[t.body] & forbidden & (t.active & (t.dist <= 0))[:, None])
        if self.access:
            clear, blocked = self.access.evaluate(b, t)
            self.state["clearance"] = clear
            good &= clear
            bad |= blocked
        return good, bad


begin = Changing


def prepare(b, setup):
    """A fixed side landing. Re-stage existing objects before settling only."""
    import math
    prepare_base(b, setup)
    if getattr(b, 'family_key', None) != 'D06-29':
        raise ValueError('Side-landing opening requires the supported mother and infant')
    m, d = b.model, b.data

    def free(name):
        joint = int(m.body_jntadr[m.body(name).id])
        if joint < 0 or m.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(name)
        return d.joint(joint)

    def place(names, center, yaw):
        angle = math.radians(yaw)
        quat = np.array([math.cos(angle/2), 0., 0., math.sin(angle/2)])
        turn = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        origin = free(names[0]).qpos[:2].copy()
        for name in names:
            obj = free(name)
            q = obj.qpos
            q[:2] = np.asarray(center) + turn @ (q[:2]-origin)
            rot = np.empty(4)
            mujoco.mju_mulQuat(rot, quat, q[3:])
            q[3:] = rot
            obj.qvel[:] = 0.

    # Preserve the organizer contents, cold warmer stack and every existing identity.
    place(('wipes_warmer_box', 'wipes_warmer_stack'), (2.55, 3.518), 0.)
    place(('dresser_caddy_caddy', 'lotion_pump_bottle', 'caddy_baby_oil_body',
           'caddy_cotton_buds_body', 'caddy_nail_scissors_body'), (2.575, 3.268), 90.)
    pack = free('cart_wipes_pack')
    pack.qpos[:] = [2.405, 3.24, .862, math.cos(-math.pi/4), 0., 0., math.sin(-math.pi/4)]
    pack.qvel[:] = 0.
    d.joint('cart_wipes_flap').qpos[0] = 0.
    d.joint('cart_wipes_flap').qvel[0] = 0.
    mujoco.mj_forward(m, d)
