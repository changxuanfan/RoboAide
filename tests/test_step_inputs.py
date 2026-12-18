"""Exact prefilters at the boundaries used by contact friction and collision prediction."""
import numpy as np

from roboaide.physics import step


def test_candidate_filter_preserves_diagonal_sliding_and_row_order():
    adr = np.array([3, -1, 0, 6, 9, 12, 15], dtype=np.int32)
    dim = np.array([3, 3, 3, 1, 3, 4, 3], dtype=np.int32)
    kind = np.full(18, step.ELLIPTIC, dtype=np.int32)
    kind[9] = -1
    v = np.zeros(18)
    v[4:6] = [-.71, .71]
    v[1:3] = [.49, -.49]
    v[7:9] = v[10:12] = [10., 10.]
    v[13] = 1.
    v[16] = np.nextafter(1., 2.)
    idx = step._sliding_candidates(adr, dim, kind, v, 1.)
    assert idx.tolist() == [0, 5, 6]
    a = adr[idx]
    assert idx[np.hypot(v[a + 1], v[a + 2]) > 1.].tolist() == [0, 6]


def test_candidate_filter_matches_vector_reference():
    rng = np.random.default_rng(3968)
    n = 300
    v = rng.normal(0., .001, 6*n)
    kind = rng.choice(np.array([step.ELLIPTIC, -1], np.int32), len(v))
    dim = rng.choice(np.array([1, 3, 4, 6], np.int32), n)
    adr = np.arange(0, 6*n, 6, dtype=np.int32)
    adr[::5] = -1
    valid = np.flatnonzero((adr >= 0) & (dim >= 3) & (kind[adr] == step.ELLIPTIC))
    for threshold in [0., .0005, .001, .01]:
        def retain(idx):
            a = adr[idx]
            return idx[np.hypot(v[a + 1], v[a + 2]) > threshold]
        candidates = step._sliding_candidates(adr, dim, kind, v, threshold)
        np.testing.assert_array_equal(retain(candidates), retain(valid))


def test_pose_continuity_keeps_the_strict_threshold_and_excludes_untracked_joints():
    tracked = np.array([True, False, True])
    last = np.zeros(3)
    for change, expected in [(0., True), (.000999999, True), (-.001, False), (.001, False),
                             (.1, False), (float("nan"), False)]:
        current = np.array([0., 100., change])
        assert step._continuous(current, last, tracked) == expected
