"""Depth from physical surfaces, shared by the robot API and diagnostics."""

import mujoco
import numpy as np

from . import cameras as CAM


def housing(m, ci):
    """The bodies a depth camera does not see: its own housing, first, then the housing's welded look children. The housing is the
    body the camera is in, or, when that body is a bare frame (no geometry, no joint), the body it is fixed to (the Stretch 3's D405
    is a frame inside the link that carries the device's shell). The look children are the jointless bodies <housing>_thin_look that
    the speed split puts a link's sub-millimetre look geoms in (stretch3/patch.py: the D405's lens and front plate, 0.1 mm, sit in
    front of the camera; seen, every ray stopped on them nearer than the device's 0.07 m and the picture was all invalid)."""
    b = int(m.cam_bodyid[ci])
    if m.body_geomnum[b] == 0 and m.body_jntnum[b] == 0 and m.body_parentid[b] > 0:
        b = int(m.body_parentid[b])
    look = m.body(b).name + "_thin_look"
    kids = tuple(
        k
        for k in range(m.nbody)
        if int(m.body_parentid[k]) == b and int(m.body_jntnum[k]) == 0 and m.body(k).name == look
    )
    return (b, *kids)


DEPTH_THREADS = 4  # the rays of one depth picture are cast in up to this many threads (the scene option depth_threads); the picture does not depend on the number
_RAY_DATA = [None, []]  # the model the copies below belong to, and one copy of the state per thread


def cast_rays(m, d, origin, directions, exclude, cutoff, threads=None):
    """Distance along each unit direction from `origin` to the first geom (-1: none within `cutoff`), not counting the body `exclude`
    (a body id, or housing()'s tuple: the first body is excluded, a hit on one of the others counts as a miss and the ray goes on
    from just past it).
    One ray in the whole room takes 40 microseconds (19,000 geoms, whatever the cutoff): 4 s for a 424 x 240 picture, 16 s for
    848 x 480. So the rays are split over threads. mj_multiRay uses the state's stack, so each thread casts on its own copy of the
    state; the result is identical to a single call."""
    from concurrent.futures import ThreadPoolExecutor

    from ..cores import cores

    n = len(directions)
    nt = max(1, min(int(threads or DEPTH_THREADS), cores(quiet=True), n // 2000 or 1))

    body, past = (
        (int(exclude[0]), set(int(x) for x in exclude[1:]))
        if isinstance(exclude, (tuple, list))
        else (int(exclude), set())
    )

    def cast(dd, vec):
        vec = np.ascontiguousarray(vec, dtype=float).reshape(-1, 3)
        dist, gid = np.full(len(vec), -1.0), np.full(len(vec), -1, np.int32)
        mujoco.mj_multiRay(m, dd, origin, vec.reshape(-1), None, 1, body, gid, dist, None, len(vec), cutoff)
        for _ in range(
            16 if past else 0
        ):  # rays stopped on a look child of the housing (lens, front plate...): on from 0.1 mm past the hit, until clear
            again = np.flatnonzero((gid >= 0) & np.isin(m.geom_bodyid[np.maximum(gid, 0)], list(past))) if past else []
            if not len(again):
                break
            g1 = np.full(1, -1, np.int32)
            for i in again:
                start = np.asarray(origin, float) + (dist[i] + 1e-4) * vec[i]
                h = mujoco.mj_ray(m, dd, start, vec[i], None, 1, body, g1)
                hit = h >= 0 and dist[i] + 1e-4 + h <= cutoff
                dist[i], gid[i] = (dist[i] + 1e-4 + h, g1[0]) if hit else (-1.0, -1)
        return dist

    if nt == 1:
        return cast(d, directions)
    if _RAY_DATA[0] is not m or len(_RAY_DATA[1]) < nt:
        _RAY_DATA[0], _RAY_DATA[1] = m, [mujoco.MjData(m) for _ in range(nt)]
    copies = _RAY_DATA[1][:nt]
    for dd in copies:
        mujoco.mj_copyData(dd, m, d)
    parts = np.array_split(np.arange(n), nt)
    with ThreadPoolExecutor(nt) as pool:
        return np.concatenate(list(pool.map(lambda a: cast(a[0], directions[a[1]]), zip(copies, parts))))


def depth_image(m, d, ci, robot, cam, *, seed=0, threads=None, noise=True, size=None):
    """Sensor-axis metres at each pixel centre, NaN for misses or surfaces inside the near limit."""
    width, height, lo, hi, _, *override = CAM.depth_table(robot)[cam]
    w, h = size or (width, height)
    if (w, h) != (width, height):
        device = next(c["device"] for c in CAM.ROBOTS[robot] if c.get("depth") == cam)
        lo = CAM.DEVICES[device]["depth"]["min_z_m"].get(f"{w}x{h}", lo)
    fovy = override[0] if override else None
    f = (h / 2) / np.tan(
        np.radians(float(fovy if fovy is not None else m.cam_fovy[ci])) / 2
    )  # pixels; square pixels, centre of the image
    u, v = np.meshgrid(np.arange(w) + 0.5 - w / 2, np.arange(h) + 0.5 - h / 2)
    ray = np.stack([u / f, -v / f, -np.ones_like(u)], -1).reshape(
        -1, 3
    )  # camera frame: x right, y up, looking along -z
    along = 1.0 / np.linalg.norm(ray, axis=1)  # cosine between each ray and the optical axis
    world = np.ascontiguousarray((ray * along[:, None]) @ d.cam_xmat[ci].reshape(3, 3).T)
    dist = cast_rays(
        m, d, np.array(d.cam_xpos[ci], float), world, housing(m, ci), float(hi) / float(along.min()) + 0.01, threads
    )
    z = np.where(dist >= 0, dist * along, np.inf).astype(np.float32).reshape(h, w)
    gone = (z < lo) | (z > hi) | ~np.isfinite(z)  # too near to be matched, or nothing met by the ray
    k = CAM.depth_error(robot, cam) if noise else 0.0
    if k:  # the device's error: grows with the square of the distance (cameras.py)
        import zlib

        step = int(round(float(d.time) / float(m.opt.timestep)))
        rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, zlib.crc32(cam.encode()), step])
        q = 1.0 + np.float64(k) * np.where(gone, 0.0, z) * rng.standard_normal(
            z.shape
        )  # noise of fixed size on the disparity (cameras.py)
        gone |= q <= 0  # a disparity not above zero: no value (far beyond any room)
        z = (np.where(gone, 0.0, z) / np.where(gone, 1.0, q)).astype(np.float32)
    # MultiRay cutoff culls bodies, so long surfaces can still return distant hits.
    z[gone | ~np.isfinite(z) | (z < lo) | (z > hi)] = np.nan
    return z
