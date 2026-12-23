"""Exact prefilters at the boundaries used by contact friction and collision prediction."""
import mujoco
import numpy as np

from roboaide.physics import step


def test_stationary_velocity_blocks_match_exact_sweep_after_sparse_edits():
    bodies = ''.join(f'<body pos="{i*.05} 0 0"><freejoint/><geom size=".02"/>'
                     '<body pos="0 .04 0"><joint type="hinge"/><geom size=".01"/></body></body>'
                     for i in range(35))
    m = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody>{bodies}</worldbody></mujoco>')
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    rng = np.random.default_rng(671)
    outcomes = set()
    for i in (0, 15, 16, 31, 32, 34):
        for scale in (0., .01, .5, 5., 50.):
            d.qvel.fill(0.)
            d.qvel[7*i:7*i+7] = rng.normal(size=7) * scale
            actual = step.spec_needed(m, d)
            assert actual == step._spec_needed_reference(m, d)
            outcomes.add(actual)
    assert outcomes == {False, True}


def test_shared_sweep_partner_uses_each_movers_own_threshold():
    # The faster mover is far from the thin object. Its speed must not
    # cause the slower mover to qualify for the same speculative pair.
    m = mujoco.MjModel.from_xml_string("""
        <mujoco><option timestep=".001"/><worldbody>
          <body pos="1 0 0"><freejoint/><geom size=".04"/></body>
          <body pos=".039 0 0"><freejoint/><geom size=".04"/></body>
          <body><freejoint/><geom type="box" size=".001 .03 .03"/></body>
          <body pos="4 0 0"><freejoint/><geom type="box" size=".0001 .02 .02"/></body>
        </worldbody></mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    threshold = step.SPEC_SAFETY * .001 / m.opt.timestep
    d.qvel[0] = threshold * 2
    outcomes = set()
    for velocity in (.5 * threshold, np.nextafter(threshold, 0.), threshold, np.nextafter(threshold, np.inf), 1.1 * threshold):
        d.qvel[6] = velocity
        actual = step.spec_needed(m, d)
        assert actual == step._spec_needed_reference(m, d)
        outcomes.add(actual)
    assert outcomes == {False, True}


def test_spin_gate_includes_only_selected_roots_above_threshold():
    roots = np.array([2, 5, 7], dtype=int)
    velocity = np.zeros((8, 6))
    velocity[0] = 90.
    velocity[2, 3:] = 80.
    velocity[5, :3] = [3., 4., 0.]
    for gate in (25., np.nextafter(25., 0.), np.nextafter(25., 26.)):
        w = velocity[roots, :3]
        assert step._any_fast_spin(roots, velocity, gate) == ((w * w).sum(1) > gate).any()


def test_position_history_reuse_is_private_across_snapshot_and_restore():
    m = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><freejoint/><geom size=".02"/></body></worldbody></mujoco>')
    d = mujoco.MjData(m)
    m.opt.enableflags |= step._SPEC_BIT
    flags = step._spec_begin(m, d)
    step._spec_end(m, d, flags)
    original = step._history(step._SPEC_DATA, d)["q"]
    saved = step.capture_state(d)
    d.qpos[0] += 1.
    step._remember_position(d)
    assert step._history(step._SPEC_DATA, d)["q"] is original
    assert original[0] == 1. and saved["spec"]["q"][0] == 0.
    step.restore_state(d, saved)
    assert step._history(step._SPEC_DATA, d)["q"][0] == 0.
    step._remember_position(d)
    assert saved["spec"]["q"][0] == 0.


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
