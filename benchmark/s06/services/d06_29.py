import mujoco
import numpy as np

from .handling import prepare as prepare_base

SCENE_STATE = "nursery_changing_rx"
OPTIONS = {'robot': 'rby1a', 'setup': 'nursery_changing_rx', 'nursery_service': 'D06-29', 'robot_pose': 'door'}
SETUP = {'clear_chair': True}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1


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
