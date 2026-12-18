"""Compare the compiled friction history with the ordered NumPy reductions."""
import numpy as np

from roboaide.physics.step import _capacity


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
        w = .15
        ok = (adr >= 0) & (dim >= 3) & (geom >= 0).all(axis=1)
        cap = np.maximum(force[adr[ok]], 0.) * friction[ok, 0]
        ids = root[body[geom[ok]]]
        cur = np.zeros_like(prev)
        np.add.at(cur, ids[:, 0], cap)
        np.add.at(cur, ids[:, 1], cap)
        expected = np.where(prev > 0, (1 - w) * prev + w * cur, cur)
        expected[(expected < 1e-9) & (cur == 0)] = 0.
        actual = _capacity(prev, w, adr, dim, geom, friction, force, body, root)
        assert actual.tobytes() == expected.tobytes()
        prev = actual
