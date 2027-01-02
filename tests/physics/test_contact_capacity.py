"""Compare the compiled friction history with the ordered NumPy reductions."""

import numpy as np

from robocare.physics.step import _capacity


def test_contact_capacity():
    rng = np.random.default_rng(316)
    body = rng.integers(0, 8, 80, dtype=np.int32)
    root = np.array([0, 1, 1, 3, 3, 5, 6, 6, 8], np.int32)
    prev = np.zeros(len(root))
    prev[-1] = 1.05e-9
    for n in (0, 1, 2000, 35, 0, 0):
        adr = rng.integers(-1, 300, n, dtype=np.int32)
        dim = rng.choice([1, 3, 4, 6], n).astype(np.int32)
        geom = rng.integers(-1, len(body), (n, 2), dtype=np.int32)
        friction = rng.random((n, 5))
        force = rng.normal(size=300)
        w = 0.15
        ok = (adr >= 0) & (dim >= 3) & (geom >= 0).all(axis=1)
        cap = np.maximum(force[adr[ok]], 0.0) * friction[ok, 0]
        ids = root[body[geom[ok]]]
        cur = np.zeros_like(prev)
        np.add.at(cur, ids[:, 0], cap)
        np.add.at(cur, ids[:, 1], cap)
        expected = np.where(prev > 0, (1 - w) * prev + w * cur, cur)
        expected[(expected < 1e-9) & (cur == 0)] = 0.0
        actual = _capacity(prev, w, adr, dim, geom, friction, force, body, root)
        assert actual.tobytes() == expected.tobytes()
        prev = actual


def test_friction_cap_matches_ordered_reference_for_mixed_contacts():
    """The two solref formats use different units. Include flexes, mocaps, and static supports."""
    from robocare.physics.step import _limit_friction, friction_b0

    rng = np.random.default_rng(185)
    for n in (0, 1, 8, 256, 512):
        root = np.array([0, 1, 1, 3, 3, 5, 6, 6], np.int32)
        body = rng.integers(0, 8, 80, dtype=np.int32)
        weld = np.array([0, 1, 1, 3, 3, 0, 6, 6], np.int32)
        mocap = np.array([-1, -1, -1, 0, -1, -1, -1, -1], np.int32)
        mass = np.array([0.0, 0.5, 0.1, 0.2, 0.0, 0.6, 0.7, 0.3])
        capacity = rng.random(8) * 3
        geom = rng.integers(-1, len(body), (n, 2), dtype=np.int32)
        impedance = rng.uniform(0.1, 1.0, (n, 5))
        normal = np.tile([0.001, 1.0], (n, 1))
        normal[::3] = [-300.0, -150.0]
        actual = np.zeros_like(normal)
        actual[1::4] = [-200.0, -10.0]
        actual[2::4] = [0.003, 1.0]
        expected = actual.copy()
        idx = np.flatnonzero(rng.random(n) > 0.15)
        sliding = rng.random(len(idx)) > 0.1
        speeds = rng.random(len(idx))
        speeds[::4] = 0.001
        take = sliding & (geom[idx] >= 0).all(axis=1)
        ids = idx[take]
        bs = body[geom[ids]]
        rs = root[bs]
        active = (weld[bs] != 0) & (mocap[rs] < 0) & (mass[rs] > 0.0)
        ac = (active * capacity[rs] * (1.0 / np.maximum(mass[rs], 1e-12))).sum(axis=1)
        room = speeds[take] - 0.001 * (2 * ac)
        limit = np.where(room > 1e-9, (2 * ac) / np.maximum(room, 1e-9), np.inf)
        ref = np.where(actual[ids, 0:1] != 0, actual[ids], normal[ids])
        dw = impedance[ids, 1]
        b0, direct = friction_b0(ref, dw)
        use = (ac > 0.0) & (limit > 0.0) & (limit < b0)
        i = ids[use]
        expected[i, 0] = np.where(direct[use], ref[use, 0], 2 / (dw[use] * limit[use]))
        expected[i, 1] = np.where(direct[use], -limit[use] * dw[use], 1.0)
        assert _limit_friction(
            idx, sliding, speeds, geom, normal, actual, impedance, body, root, weld, mocap, mass, capacity, 2.0, 0.001
        ) == len(i)
        assert actual.tobytes() == expected.tobytes()
