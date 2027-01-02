import mujoco
import numpy as np

from benchmark.scene import world_pose
from robocare.room_view import forward

from .routine import prepare as base_prepare


def _place(b, name, center, surface):
    m, d = b.model, b.data
    center = np.asarray(world_pose(b, center))
    i = m.body(name).id
    j = int(m.body_jntadr[i])
    if j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(name)
    # All three staged objects are untethered mesh bodies with a flat support side.
    q = d.joint(j).qpos
    q[:] = (*center, surface + 0.25, 1.0, 0.0, 0.0, 0.0)
    d.joint(j).qvel[:] = 0
    forward(m, d)
    vertices = []
    for g in range(m.body_geomadr[i], m.body_geomadr[i] + m.body_geomnum[i]):
        if (m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = m.geom_dataid[g]
            start = m.mesh_vertadr[mesh]
            v = m.mesh_vert[start : start + m.mesh_vertnum[mesh]]
            vertices.extend(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    v = np.asarray(vertices)
    q[:2] += center - (v.min(0)[:2] + v.max(0)[:2]) / 2
    q[2] += surface + 0.0015 - v[:, 2].min()
    forward(m, d)


def prepare(b, setup):
    base_prepare(b, setup)
    for name, point in setup.get("place", {}).items():
        _place(b, name, np.array(point[:2]), point[2])
