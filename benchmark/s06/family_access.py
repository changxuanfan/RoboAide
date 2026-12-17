"""Geometric access checks; no image injection, observer camera, or posed human assistance."""
import math

import mujoco
import numpy as np

from . import pacifier


def cart_view(b, camera, size, occupied):
    """Only a completed onboard view may witness the slot, in acquisition or replay.

    A geometric opportunity is not proof that the image was interpreted. A clear
    ray to one exposed corner is not a view of the center and adjacent gap.
    """
    name = camera.get('mj_camera')
    if not name or name not in b.robot.cameras().values():
        return False
    d, m = b.data, b.model
    ci = m.camera(name).id
    mount = int(m.cam_bodyid[ci])
    if mount not in b.robot_bodies:
        return False
    eye = d.cam_xpos[ci]
    if eye[0] <= d.body('ma_root').xpos[0]:
        return False
    rot = d.cam_xmat[ci].reshape(3, 3)
    w, h = size
    f = h * .5 / math.tan(math.radians(m.cam_fovy[ci]) / 2)
    center = np.asarray(pacifier.CART_POINT)
    item = m.body(pacifier.OBJECT).id
    tray = m.body(pacifier.CART).id
    if occupied:
        center = d.xipos[item]
    def visible(pos, target):
        ray = pos-eye
        u, v, z = ray @ rot
        if z >= -.02:
            return None
        xy = np.array([w*.5 - f*u/z, h*.5 + f*v/z])
        if not (3 < xy[0] < w-3 and 3 < xy[1] < h-3):
            return None
        gid = np.full(1, -1, np.int32)
        dist = mujoco.mj_ray(m, d, eye, ray/np.linalg.norm(ray), None, 1, mount, gid)
        if dist <= 0 or m.geom_bodyid[gid[0]] != target:
            return None
        if target == tray and abs(dist-np.linalg.norm(ray)) > .012:
            return None
        return xy
    size_m = .012 if occupied else .018
    seen = []
    for x in (-size_m, 0., size_m):
        for y in (-size_m, 0., size_m):
            xy = visible(center + [x, y, 0], item if occupied else tray)
            if xy is not None:
                seen.append(xy)
    if len(seen) < (4 if occupied else 9):
        return False
    xy = np.array(seen)
    return bool(np.min(np.ptp(xy, axis=0)) >= 6 and np.linalg.svd(xy-xy.mean(0), compute_uv=False)[1] >= 3)


def approach(b, target, direction, shoulder, length, blockers, radius=.030):
    """Screen a straight, positive-width approach. This is not an arm IK solution."""
    m, d = b.model, b.data
    axis = direction / np.linalg.norm(direction)
    start = target + axis*(radius+.005)
    end = target + axis*.11
    if max(np.linalg.norm(x-shoulder) for x in (target, start, end)) > length:
        return False
    # Expand all candidate collision boxes by a palm clearance radius. A line
    # intersection with any slab vetoes that approach, even if not in contact.
    bounds = m.geom_aabb[blockers]
    R = d.geom_xmat[blockers].reshape(-1, 3, 3)
    ctr = d.geom_xpos[blockers] + np.einsum('ijk,ik->ij', R, bounds[:, :3])
    span = np.einsum('ijk,ik->ij', np.abs(R), bounds[:, 3:]) + radius
    for a, z in ((start, end), (end, d.body('ma_wrist.R').xpos)):
        delta = z-a
        v = np.where(np.abs(delta) < 1e-10, 1e-10, delta)
        near, far = (ctr-span-a)/v, (ctr+span-a)/v
        enter = np.maximum(np.minimum(near, far).max(1), 0.)
        leave = np.minimum(np.maximum(near, far).min(1), 1.)
        if (enter <= leave).any():
            return False
    return True


def wrong_side(pos, origin):
    """Work from the right of the original support frame; do not follow a displaced mother."""
    near = np.linalg.norm(pos[:, :2] - origin[:2], axis=1) < .62
    return bool((near & (pos[:, 2] > .50) & (pos[:, 0] < origin[0])).any())


class RightAccess:
    """Neither the right hand nor the child is a delivery target."""
    def __init__(self, b):
        m, d = b.model, b.data
        self.names = ['care_cart_cart', 'cart_wipes_pack', 'dresser_caddy_caddy', 'lotion_pump_bottle',
                      'wipes_spare_a_pack', 'changing_sconce_arm', 'wipes_warmer_box']
        self.ids = [m.body(n).id for n in self.names]
        self.start = d.xpos[self.ids].copy()
        self.orient = d.xquat[self.ids].copy()
        self.arm = float(d.joint('changing_sconce_arm').qpos[0])
        self.flap = float(d.joint('cart_wipes_flap').qpos[0])
        self.lock_ready = bool(self.flap >= 1.50)
        self.lit = b.obs('changing_sconce_lamp.lit')
        self.shoulder = d.body('ma_upperarm01.R').xpos.copy()
        self.length = b.resident.state()['arm_len']['R']
        self.origin = d.body('ma_root').xpos.copy()
        self.down = float(d.joint('lotion_pump_pump').qpos[0])
        self.live = ((m.geom_contype != 0) | (m.geom_conaffinity != 0)) & (m.geom_rbound > 0)
        body_names = [m.body(i).name for i in range(m.nbody)]
        self.protected = np.array([n.startswith(('wipes_spare_a_', 'changing_sconce_', 'care_cart_', 'wipes_warmer_'))
                                   or (self.lock_ready and n.startswith('cart_wipes_')) for n in body_names])
        self.reachable = np.flatnonzero(self.live & np.array([not (n.startswith('ma_') and n.endswith('.R'))
                                                             for n in body_names])[m.geom_bodyid])
        if (not b.obs('lotion_pump.locked') or not (self.flap < .05 or self.lock_ready)
                or self.shoulder[0] <= self.origin[0]):
            raise ValueError('Changing station needs a right-side opening and locked lotion')

    def points(self, b):
        d = b.data
        p = d.body('cart_wipes_pack')
        top = d.body('lotion_pump_head')
        return p.xpos + p.xmat.reshape(3,3)[:, 2]*.056, top.xpos + top.xmat.reshape(3,3)[:, 2]*.215

    def evaluate(self, b, table):
        d = b.data
        bad = (np.linalg.norm(d.xpos[self.ids]-self.start, axis=1).max() > .005 or
               np.min(abs((d.xquat[self.ids] * self.orient).sum(1))) < .999 or
               abs(d.joint('changing_sconce_arm').qpos[0]-self.arm) > .005 or
               b.obs('changing_sconce_lamp.lit') != self.lit or
               d.joint('lotion_pump_pump').qpos[0] > self.down + .0002 or
               b.obs('lotion_pump.dispensed_l') > 0 or
               (self.lock_ready and abs(d.joint('cart_wipes_flap').qpos[0] - self.flap) > .005))
        hit = table.active & (table.dist <= 0)
        actors = (table.geom >= 0) & b._rob[np.maximum(table.geom, 0)]
        bad |= bool(np.any(hit[:,None] & actors & self.protected[table.body[:,::-1]]))
        # Work close to the dresser must stay on the mother's right. The base
        # may approach from outside the work volume; it cannot cross the pad.
        ids = np.flatnonzero(self.live & b._rob)
        pos = d.geom_xpos[ids]
        bad |= wrong_side(pos, self.origin)
        upright = d.body('lotion_pump_bottle').xmat[8] > .94
        pack, top = self.points(b)
        clear = all(any(approach(b, end, np.array(vec), self.shoulder, self.length, self.reachable)
                        for vec in ([0., 0., 1.], [-.3, -.5, 1.], [0., -.4, 1.])) for end in (pack, top))
        return bool(upright and clear), bool(bad)
