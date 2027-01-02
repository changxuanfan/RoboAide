"""Exact prefilters at the boundaries used by contact friction and collision prediction."""

import mujoco
import numpy as np

from robocare.physics import step


def test_stationary_velocity_blocks_match_exact_sweep_after_sparse_edits():
    bodies = "".join(
        f'<body pos="{i * 0.05} 0 0"><freejoint/><geom size=".02"/>'
        '<body pos="0 .04 0"><joint type="hinge"/><geom size=".01"/></body></body>'
        for i in range(35)
    )
    m = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{bodies}</worldbody></mujoco>")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    rng = np.random.default_rng(671)
    outcomes = set()
    for i in (0, 15, 16, 31, 32, 34):
        for scale in (0.0, 0.01, 0.5, 5.0, 50.0):
            d.qvel.fill(0.0)
            d.qvel[7 * i : 7 * i + 7] = rng.normal(size=7) * scale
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
    threshold = step.SPEC_SAFETY * 0.001 / m.opt.timestep
    d.qvel[0] = threshold * 2
    outcomes = set()
    for velocity in (
        0.5 * threshold,
        np.nextafter(threshold, 0.0),
        threshold,
        np.nextafter(threshold, np.inf),
        1.1 * threshold,
    ):
        d.qvel[6] = velocity
        actual = step.spec_needed(m, d)
        assert actual == step._spec_needed_reference(m, d)
        outcomes.add(actual)
    assert outcomes == {False, True}


def test_spin_gate_includes_only_selected_roots_above_threshold():
    roots = np.array([2, 5, 7], dtype=int)
    velocity = np.zeros((8, 6))
    velocity[0] = 90.0
    velocity[2, 3:] = 80.0
    velocity[5, :3] = [3.0, 4.0, 0.0]
    for gate in (25.0, np.nextafter(25.0, 0.0), np.nextafter(25.0, 26.0)):
        w = velocity[roots, :3]
        assert step._any_fast_spin(roots, velocity, gate) == ((w * w).sum(1) > gate).any()


def test_position_history_reuse_is_private_across_snapshot_and_restore():
    m = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><freejoint/><geom size=".02"/></body></worldbody></mujoco>'
    )
    d = mujoco.MjData(m)
    m.opt.enableflags |= step._SPEC_BIT
    flags = step._spec_begin(m, d)
    step._spec_end(m, d, flags)
    original = step._history(step._SPEC_DATA, d)["q"]
    saved = step.capture_state(d)
    d.qpos[0] += 1.0
    step._remember_position(d)
    assert step._history(step._SPEC_DATA, d)["q"] is original
    assert original[0] == 1.0 and saved["spec"]["q"][0] == 0.0
    step.restore_state(d, saved)
    assert step._history(step._SPEC_DATA, d)["q"][0] == 0.0
    step._remember_position(d)
    assert saved["spec"]["q"][0] == 0.0


def test_candidate_filter_preserves_diagonal_sliding_and_row_order():
    adr = np.array([3, -1, 0, 6, 9, 12, 15], dtype=np.int32)
    dim = np.array([3, 3, 3, 1, 3, 4, 3], dtype=np.int32)
    kind = np.full(18, step.ELLIPTIC, dtype=np.int32)
    kind[9] = -1
    v = np.zeros(18)
    v[4:6] = [-0.71, 0.71]
    v[1:3] = [0.49, -0.49]
    v[7:9] = v[10:12] = [10.0, 10.0]
    v[13] = 1.0
    v[16] = np.nextafter(1.0, 2.0)
    dist = np.full(len(adr), -0.005)
    dist[1] = -0.01
    idx, pairs, deep = step._sliding_candidates(adr, dim, kind, v, 1.0, dist, 0.005)
    assert not deep
    dist[5] = np.nextafter(-0.005, -1.0)
    assert step._sliding_candidates(adr, dim, kind, v, 1.0, dist, 0.005)[2]
    assert idx.tolist() == [0, 5, 6]
    a = adr[idx]
    np.testing.assert_array_equal(pairs[:, : len(idx)], [v[a + 1], v[a + 2]])
    assert idx[np.hypot(v[a + 1], v[a + 2]) > 1.0].tolist() == [0, 6]


def test_candidate_filter_matches_vector_reference():
    rng = np.random.default_rng(3968)
    n = 300
    v = rng.normal(0.0, 0.001, 6 * n)
    kind = rng.choice(np.array([step.ELLIPTIC, -1], np.int32), len(v))
    dim = rng.choice(np.array([1, 3, 4, 6], np.int32), n)
    adr = np.arange(0, 6 * n, 6, dtype=np.int32)
    adr[::5] = -1
    valid = np.flatnonzero((adr >= 0) & (dim >= 3) & (kind[adr] == step.ELLIPTIC))
    for threshold in [0.0, 0.0005, 0.001, 0.01]:

        def retain(idx):
            a = adr[idx]
            return idx[np.hypot(v[a + 1], v[a + 2]) > threshold]

        dist = rng.uniform(-0.002, 0.002, n)
        candidates, pairs, deep = step._sliding_candidates(adr, dim, kind, v, threshold, dist, 0.001)
        a = adr[candidates]
        np.testing.assert_array_equal(pairs[:, : len(a)], [v[a + 1], v[a + 2]])
        assert deep == (dist[candidates] < -0.001).any()
        np.testing.assert_array_equal(retain(candidates), retain(valid))


def test_pose_continuity_keeps_the_strict_threshold_and_excludes_untracked_joints():
    tracked = np.array([True, False, True])
    last = np.zeros(3)
    for change, expected in [
        (0.0, True),
        (0.000999999, True),
        (-0.001, False),
        (0.001, False),
        (0.1, False),
        (float("nan"), False),
    ]:
        current = np.array([0.0, 100.0, change])
        assert step._continuous(current, last, tracked) == expected


def test_sweep_window_keeps_near_partners_on_both_sides_of_each_axis():
    m = mujoco.MjModel.from_xml_string("""
        <mujoco><option timestep=".001"/><worldbody>
          <body><freejoint/><geom size=".04"/></body>
          <body><freejoint/><geom type="box" size=".001 .03 .03"/></body>
        </worldbody></mujoco>""")
    d = mujoco.MjData(m)
    for axis in range(3):
        for sign in (-1.0, 1.0):
            results = set()
            for distance in (0.04, 0.07, 0.09, 0.2, 3.0):
                d.qpos[7:10] = 0.0
                d.qpos[7 + axis] = distance * sign
                d.qvel.fill(0.0)
                d.qvel[axis] = sign
                mujoco.mj_forward(m, d)
                result = step.spec_needed(m, d)
                assert result == step._spec_needed_reference(m, d)
                results.add(result)
            assert results == {False, True}


def test_prewarm_covers_single_and_strided_contacts_without_writing_model():
    m = mujoco.MjModel.from_xml_string("""
        <mujoco><option integrator="discrete" timestep=".001"/>
          <worldbody><body><freejoint/><geom size=".04"/></body></worldbody>
        </mujoco>""")
    before = [a.copy() for a in (m.geom_solref, m.geom_solimp, m.geom_friction, m.body_subtreemass)]
    step.prewarm_contacts(m)
    for a, b in zip(before, (m.geom_solref, m.geom_solimp, m.geom_friction, m.body_subtreemass), strict=True):
        np.testing.assert_array_equal(a, b)
    for kernel, index in (
        (step._sliding_candidates, 0),
        (step._limit_friction, 3),
        (step._capacity, 2),
        (step._panel_row, 1),
        (step._defer_rolling, 7),
    ):
        if hasattr(kernel, "signatures"):
            assert {"A", "C"} <= {signature[index].layout for signature in kernel.signatures}


def test_native_proxy_sources_and_destination_frames():
    import pytest

    native = pytest.importorskip("robocare.physics._accelerated")
    source = np.array([2, 0])
    target = np.array([1, 3])
    pos = np.arange(12.0, dtype=float).reshape(4, 3)
    quat = np.arange(16.0, dtype=float).reshape(4, 4)
    size = pos + 1.0
    flags = np.zeros(4, np.uint8)
    last = np.concatenate([x[source].ravel() for x in (pos, quat, size)])

    def current():
        return native.proxies_current(source, target, pos, quat, size, flags, last)

    assert current()
    for data in (pos, quat, size):
        value = data[0, -1]
        data[0, -1] = np.nextafter(value, np.inf)
        assert not current()
        data[0, -1] = value
        assert current()
    flags[target[0]] = 1
    assert not current()


def test_native_medium_and_control_boundaries():
    import pytest

    native = pytest.importorskip("robocare.physics._accelerated")
    bodies = np.array([0, 2])
    free = np.array([6])
    awake = np.array([0, 1, 0], np.int32)
    v = np.zeros(12)

    def active():
        return native.medium_active(awake, bodies, v, free, True, 0.01, 0.1)

    v[6] = 1.0
    assert not active()
    awake[2] = 1
    assert active()
    for i, x in ((6, 0.01), (10, 0.1)):
        v.fill(0.0)
        v[i] = x
        assert not active()
        v[i] = np.nextafter(x, np.inf)
        assert active()
    last = np.array([0.0, 0.02])
    ctrl = np.array([0.0, 1.0, 0.02])
    assert native.held_controls(ctrl, bodies, last)
    ctrl[0] = -0.0
    assert not native.held_controls(ctrl, bodies, last)
    ctrl[0] = 0.0
    ctrl[2] = np.nextafter(0.02, 0.0)
    assert not native.held_controls(ctrl, bodies, last)


def test_single_thread_compilation_is_local_and_preserves_xml(tmp_path, monkeypatch):
    from robocare.physics.serial_compile import compile_spec

    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    xml = '<mujoco model="a > b"><worldbody><geom size=".1"/></worldbody></mujoco>'
    filename = tmp_path / "valid.xml"
    filename.write_text(xml)
    assert mujoco.MjModel.from_xml_path(filename=str(filename)).ngeom == 1
    assert mujoco.MjModel.from_xml_string(xml).ngeom == 1
    spec = mujoco.MjSpec.from_string(xml)
    spec.compiler.usethread = True
    assert compile_spec(spec).ngeom == 1
    assert spec.compiler.usethread
    assert not getattr(mujoco.MjSpec.compile, "_serial", False)


def test_single_thread_budget_restores_compiler_on_failure(monkeypatch):
    from types import SimpleNamespace

    import pytest

    from robocare.physics.serial_compile import compile_spec

    compiler = SimpleNamespace(usethread=True)

    def fail():
        assert not compiler.usethread
        raise ValueError("invalid model")

    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    with pytest.raises(ValueError, match="invalid model"):
        compile_spec(SimpleNamespace(compiler=compiler, compile=fail))
    assert compiler.usethread
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    assert compile_spec(SimpleNamespace(compiler=compiler, compile=lambda: compiler.usethread))
