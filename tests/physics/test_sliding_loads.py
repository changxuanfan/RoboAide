"""Regression tests with measured motion, without relying on solver internals."""

import mujoco
import pytest

from robocare.behaviors.core import World
from robocare.behaviors.liquid_grid import SpillGrid
from robocare.physics import speed, wet
from robocare.physics.model import head


def slide(initial, final, load):
    floor = '<geom type="box" size="1 1 .01" pos="0 0 -.01" friction=".5 .001 .001"/>'
    if load is not None:
        floor = f"<body>{floor}</body>"
    other = f'<body pos="-.5 0 .1"><freejoint/><geom type="box" size=".1 .1 .1" mass="{load}"/></body>' if load else ""
    model = mujoco.MjModel.from_xml_string(
        head()
        + f"""<worldbody>{floor}
        <body name="cup" pos="0 0 .019999"><freejoint/>
        <geom type="box" size=".05 .05 .02" mass="{initial}" friction=".5 .001 .001"/></body>
        {other}</worldbody></mujoco>"""
    )
    data = mujoco.MjData(model)
    world = World(model, data, [])
    speed.step(model, data, 200)
    if initial != final:
        data.qvel[0] = 0.2
        speed.step(model, data, 3)
        write = world.writer("body_inertial", "cup", "test", "mass")
        write((final, model.body_ipos[1].copy(), model.body_iquat[1].copy(), model.body_inertia[1] * final / initial))
        world._flush_inertial()
    data.qvel[0] = 1.0
    x = data.qpos[0]
    peak = 0.0
    for _ in range(300):
        speed.step(model, data)
        peak = max(peak, data.qpos[2] - 0.02)
    return data.qpos[0] - x, peak


def test_mass_change_preserves_coulomb_stopping_distance():
    distance, _ = slide(1.0, 0.2, None)
    assert distance == pytest.approx(1.0 / (2 * 0.5 * 9.81), abs=0.003)


def test_remote_load_on_fixed_support_does_not_lift_slider():
    assert slide(1.0, 1.0, 30) == pytest.approx(slide(1.0, 1.0, None), abs=1.0e-6)


def test_water_film_releases_a_sleeping_load():
    model = mujoco.MjModel.from_xml_string(
        head()
        + """<worldbody>
        <geom name="floor" type="plane" size="1 1 .1" friction=".5 .001 .001"/>
        <body name="load" pos="0 0 .02">
          <joint type="slide" axis="1 0 0" stiffness="4" springref="1"/>
          <joint type="slide" axis="0 0 1"/>
          <geom type="box" size=".05 .05 .02" mass="1" friction=".7 .001 .001"/>
        </body></worldbody></mujoco>"""
    )
    speed.enable_sleep(model, 0.005)
    data = mujoco.MjData(model)
    data.qpos[1] = 0.2
    mujoco.mj_forward(model, data)
    grid = SpillGrid(model, data, 0, 0, 0, half=0.5)
    data.qpos[1] = 0
    mujoco.mj_forward(model, data)
    wet.attach(data, grid)
    speed.step(model, data, 500)
    assert not data.ntree_awake
    grid.dump(0, 0, 1, 0.4)
    grid._refresh()
    speed.step(model, data, 500)
    assert data.qpos[0] == pytest.approx(0.178, abs=0.002)


@pytest.mark.parametrize("shape", [(1, 5), (5, 1), (5, 5)])
def test_film_moves_only_to_open_neighbors_and_conserves_volume(shape):
    import numpy as np

    from robocare.behaviors.liquid_grid import _flow

    depth = np.zeros(shape)
    depth.flat[0] = 0.018
    initial = depth.sum()
    absorbed = np.zeros_like(depth)
    surface = np.zeros_like(depth)
    capacity = np.full_like(depth, 0.001)
    mask = np.ones(shape, dtype=bool)
    mask.flat[2] = False
    params = depth, absorbed, surface, surface, capacity, mask, 0.01, 1.2, 0.5, 0.001
    n, *box = _flow(*params, 0.02, 1, 0, 1, 0, 1)
    assert n == 1
    assert box == [0, min(2, shape[0]), 0, min(2, shape[1])]
    assert absorbed.flat[1] > 0
    assert not depth.flat[2] and not absorbed.flat[2]
    _flow(*params, 0.2, 1000, *box)
    assert depth.min() >= -1e-15
    assert not depth.flat[2] and not absorbed.flat[2]
    assert (absorbed <= capacity).all()
    assert depth.sum() + absorbed.sum() == pytest.approx(initial, abs=1e-14)


def test_flow_disjoint_row_spans_match_independent_patches():
    """A dry gap and non-overlapping row spans must not read stale face slots."""
    import numpy as np

    from robocare.behaviors.liquid_grid import _flow

    shape = (29, 37)
    floor = np.zeros(shape)
    retention = np.full(shape, 0.001)
    capacity = np.zeros(shape)
    opened = np.ones(shape, bool)
    opened[7, 8] = False
    floor[20:, :] = 0.003
    capacity[5, 7] = 0.002
    capacity[21, 28] = 0.001
    sources = [(6, 7, 0.022), (21, 29, 0.013), (21, 28, 0.0008)]

    def advance(points):
        h, ab = np.zeros(shape), np.zeros(shape)
        for y, x, depth in points:
            h[y, x] = depth
        # Use a common sub-step for the two patches. A larger time
        # interval would couple them through the global CFL limit.
        _flow(h, ab, floor, retention, capacity, opened, 0.01, 1.2, 0.5, 0.001, 0.0004, 1, 0, 29, 0, 37)
        return h, ab

    whole = advance(sources)
    left, right = advance(sources[:1]), advance(sources[1:])
    for actual, a, b in zip(whole, left, right):
        np.testing.assert_array_equal(actual, a + b)
    assert whole[1][21, 28] > 0


def test_restore_retains_deferred_mass_and_published_coefficients():
    import numpy as np

    m = mujoco.MjModel.from_xml_string(
        head()
        + """<worldbody>
        <body name="cup"><freejoint/><geom size=".05" mass=".2"/></body>
        </worldbody></mujoco>"""
    )
    d = mujoco.MjData(m)
    w = World(m, d, [])
    write = w._writer("body_inertial", "cup", "test", "mass")
    before = m.dof_M0.copy()
    write((0.4, m.body_ipos[1].copy(), m.body_iquat[1].copy(), m.body_inertia[1] * 2))
    state = w.capture_state()
    w._flush_inertial()
    published = m.dof_M0.copy()
    assert not np.array_equal(before, published)
    w.restore_state(state)
    assert w._idirty == {1}
    np.testing.assert_array_equal(m.dof_M0, before)
    w._flush_inertial()
    np.testing.assert_array_equal(m.dof_M0, published)


def test_filling_cup_beside_flex_preserves_weld_and_matches_full_mass_update(monkeypatch):
    import numpy as np

    m = mujoco.MjModel.from_xml_string(
        head()
        + """<worldbody>
        <body name="cup"><freejoint/><geom size=".05" mass=".2"/></body>
        <body name="lid" pos="0 0 .06"><freejoint/><geom size=".01"/></body>
        <flexcomp name="cloth" type="grid" count="3 3 1" spacing=".05 .05 .05"
                  pos="1 0 .2" radius=".005" dim="2" mass=".1"/>
        </worldbody><equality><weld body1="cup" body2="lid" active="false"/></equality></mujoco>"""
    )
    d = mujoco.MjData(m)
    w = World(m, d, [])
    write = w._writer("body_inertial", "cup", "test", "mass")
    m.eq_data[0, 3] = 0.017
    weld = m.eq_data.copy()
    write((0.4, m.body_ipos[1].copy(), m.body_iquat[1].copy(), m.body_inertia[1] * 2))
    with monkeypatch.context() as patch:
        patch.setattr(w, "_full_set_const", lambda: pytest.fail("unrelated cloth caused full rebuild"))
        w._flush_inertial()
    keys = ("body_subtreemass", "body_invweight0", "dof_invweight0", "dof_M0", "flexedge_invweight0")
    local = {key: getattr(m, key).copy() for key in keys}
    w._full_set_const()
    np.testing.assert_array_equal(m.eq_data, weld)
    for key in keys:
        np.testing.assert_allclose(local[key], getattr(m, key), rtol=1e-9, atol=1e-12, err_msg=key)


def test_mass_checkpoint_keeps_body_bounds_without_copying_mesh_nodes():
    import numpy as np

    m = mujoco.MjModel.from_xml_string(
        head()
        + """
        <asset><mesh name="tetra" vertex="0 0 0  .05 0 0  0 .05 0  0 0 .05"/></asset>
        <worldbody>
          <body name="cup"><freejoint/><geom size=".05" mass=".2"/>
            <geom type="mesh" mesh="tetra" pos=".1 0 0" mass=".05"/>
          </body>
        </worldbody></mujoco>"""
    )
    w = World(m, mujoco.MjData(m), [])
    w._writer("body_inertial", "cup", "test", "mass")
    before = m.bvh_aabb.copy()
    state = w.capture_state()
    n = len(state["derived"]["bvh_aabb"])
    assert 0 < n < len(before)
    assert n == m.body_bvhadr[1] + m.body_bvhnum[1]
    m.bvh_aabb[:n] = 0
    w.restore_state(state)
    np.testing.assert_array_equal(m.bvh_aabb, before)


def test_wet_contact_kernel_matches_grid_at_boundaries_and_on_flex():
    from types import SimpleNamespace

    import numpy as np

    from robocare import acceleration

    pytest.importorskip("robocare.physics._accelerated")
    grid = object.__new__(SpillGrid)
    grid.wet = True
    grid.dx = 0.1
    grid.x0 = grid.y0 = 0.0
    grid.nx = grid.ny = 2
    grid.gmask = np.array([True, False, False])
    grid.z = np.zeros((2, 2))
    grid.mu = np.array([[0.25, 0.4], [np.nan, 0.2]])
    points = np.array(
        [
            [0, 0, 0],
            [0.1, 0, 0.019],
            [0.1, 0.1, 0.02],
            [-1e-10, 0.1, 0],
            [0.2, 0.1, 0],
            [0, 0.1, 0],
            [0.12, 0.15, 0],
            [0.1, 0.1, 0],
        ]
    )
    geoms = np.array([[0, 1], [-1, 0], [0, 0], [1, 0], [1, 0], [0, 1], [0, 0], [-1, 1]], np.int32)
    contact = SimpleNamespace(geom=geoms, pos=points)
    data = SimpleNamespace(contact=contact, ncon=len(points))
    results = []
    for fast in (False, True):
        contact.friction = np.tile([0.3, 0.6, 0.01, 0.02, 0.03], (data.ncon, 1))
        with acceleration.fast_devices(fast):
            assert grid.apply_wet_friction(None, data) == 3
        results.append(contact.friction)
    np.testing.assert_array_equal(*results)


def test_grid_refresh_wakes_only_on_friction_reduction(monkeypatch):
    import numpy as np

    from robocare.behaviors.liquid_grid import _LUT_MU

    grid = SpillGrid.__new__(SpillGrid)
    grid.ny, grid.nx, grid.min_film = 4, 7, 0.001
    grid.h = np.zeros((4, 7))
    grid.bbox = [1, 4, 2, 6]
    materials = np.flatnonzero(np.isfinite(_LUT_MU))
    low = materials[_LUT_MU[materials].argmin()]
    high = materials[_LUT_MU[materials].argmax()]
    grid.mat = np.full(grid.h.shape, high, np.int8)
    events = []
    monkeypatch.setattr(wet, "film_changed", lambda g, previous: events.append(previous))
    grid._refresh()
    grid.h[2, 3] = grid.min_film
    grid._refresh()
    assert not events and not grid.wet
    grid.h[2, 3] *= 2
    grid._refresh()
    assert len(events) == 1 and grid.wet
    grid._refresh()
    assert len(events) == 1
    grid.mat[2, 3] = low
    grid._refresh()
    assert len(events) == 2 and events[-1][2, 3] == _LUT_MU[high]
    grid.h.fill(0)
    grid._refresh()
    assert len(events) == 2 and not grid.wet


def test_flow_extent_matches_array_reduction():
    import numpy as np

    from robocare.behaviors.liquid_grid import _extent

    rng = np.random.default_rng(54)
    for n in (0, 1, 5, 40):
        h = np.zeros((9, 12))
        ab = np.zeros_like(h)
        hs = np.full_like(h, 1e-4)
        for target in (h, ab):
            target[rng.integers(2, 8, n), rng.integers(1, 11, n)] = rng.uniform(0, 2e-4, n)
        asleep, top, bottom, left, right = _extent(h, ab, hs, 2, 8, 1, 11)
        assert asleep == (np.maximum(h - hs, 0).max() < 2e-5)
        j, i = np.nonzero((h > 0) | (ab > 0))
        if n:
            assert (top, bottom, left, right) == (j.min(), j.max() + 1, i.min(), i.max() + 1)
        else:
            assert top >= bottom


def test_region_reductions_match_bincount_and_last_deepest():
    import numpy as np

    from robocare.behaviors.liquid_grid import _region_stats

    rng = np.random.default_rng(101)
    for _ in range(12):
        lab = np.zeros((14, 18), dtype=np.int32)
        lab[1:-1, 2:-2] = rng.integers(0, 4, (12, 14))
        old = rng.choice(np.array([0, 3, 400011], np.int32), size=lab.shape)
        h = rng.choice([1e-6, 1e-5, 5e-5, 1e-4], size=lab.shape)
        ab = rng.choice([0.0, 1e-6, 1e-4], size=lab.shape)
        cap, z = ab.copy(), rng.random(lab.shape)
        sg = np.arange(lab.size, dtype=np.int32).reshape(lab.shape)
        x0, y0, dx = -2.0, 0.25, 0.01
        got, hit, weights = _region_stats(lab, 3, h, ab, cap, z, sg, old, x0, y0, dx, 5e-5, 1e-5, (1, 13, 2, 16))
        j, i = np.nonzero(lab)
        labels = lab[j, i]
        a, b = h[j, i], ab[j, i]
        v = a + b
        vol = np.bincount(labels, v)
        ref = [vol]
        for t in (x0 + (i + 0.5) * dx, y0 + (j + 0.5) * dx, z[j, i]):
            ref.append(np.bincount(labels, v * t) / np.maximum(vol, 1e-300))
        ref.append(np.bincount(labels, (a > 5e-5) & (cap[j, i] == 0)) * (dx * dx))
        ref.append(np.bincount(labels, (a > 1e-5) | (b > 1e-5)) * (dx * dx))
        ref.append(np.bincount(labels, b) * (dx * dx) * 1e3)
        np.testing.assert_array_equal(got, ref)
        pairs = {}
        for c in range(1, 4):
            assert hit[c] == sg[j, i][(labels == c) & (v == v[labels == c].max())][-1]
            for gid in (3, 400011):
                part = v[(labels == c) & (old[j, i] == gid)]
                if len(part):
                    pairs[c, gid] = np.bincount(np.zeros(len(part), dtype=int), part)[0]
        assert dict(weights) == pairs


@pytest.mark.parametrize(
    "change", ["none", "deposit", "opening", "floor", "capacity", "absorbed", "dt", "limit", "grow", "restore"]
)
def test_prepared_film_checks_all_inputs_at_publication(change, monkeypatch):

    from robocare.behaviors import liquid_grid

    m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="plane" size="1 1 .1"/></worldbody></mujoco>')
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    g = SpillGrid(m, d, 0.0, 0.0, 0.0, half=0.15)
    _, mask = g.dump(0.0, 0.0, 0.01)
    mask.fill(False)  # Public masks must never alias the prepared drop.
    saved = g.state()
    ref = SpillGrid.from_state(m, d, saved)
    g._prepare_flow(0.02)
    assert g._prepared is not None
    assert g.h.tobytes() == ref.h.tobytes() and g.ab.tobytes() == ref.ab.tobytes()
    if change == "restore":
        g = SpillGrid.from_state(m, d, g.state())
        assert g._prepared is None
    for grid in (g, ref):
        j, i = grid.cell(0.0, 0.0)
        if change == "opening":
            grid.open[j, i + 1] = False
        elif change == "floor":
            grid.z[j, i] += 0.001
        elif change == "capacity":
            grid.cap[j, i] += 0.001
        elif change == "absorbed":
            grid.ab[j, i] += 1e-7
        elif change == "grow":
            assert grid.grow(-0.22, -0.22, 0.22, 0.22)
        grid.dump(0.0, 0.0, 0.012 if change == "deposit" else 0.01)
    args = (0.018 if change == "dt" else 0.02, 1 if change == "limit" else 1000)
    expected = ref.step(*args)
    calls = []
    original = liquid_grid._flow

    def count(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(liquid_grid, "_flow", count)
    assert g.step(*args) == expected
    assert len(calls) == (change != "none")
    assert g._prepared is None
    assert (g.bbox, g.asleep, g.t, g.nsub) == (ref.bbox, ref.asleep, ref.t, ref.nsub)
    assert g.h.tobytes() == ref.h.tobytes() and g.ab.tobytes() == ref.ab.tobytes()


def test_wet_load_candidates_keep_only_active_rows_in_reduced_cells():
    import numpy as np

    native = pytest.importorskip("robocare.physics._accelerated")
    mu = np.array([[0.4, 0.25], [np.nan, 0.3]])
    reduced = np.array([[1, 0], [1, 1]], np.uint8)
    mask = np.array([1, 0], np.uint8)
    # Negative geom ids occur on flex contacts. The floor can be on either side.
    geom = np.array([[0, 1], [-1, 0], [0, 0], [0, 1], [0, 1], [0, 1], [1, -1], [1, 0]], dtype="long")
    pos = np.array(
        [[0, 0, 0], [0.1, 0.1, -0.019], [0.1, 0, 0], [0, 0.1, 0], [-1e-10, 0, 0], [0, 0, 0.02], [0, 0, 0], [0.2, 0, 0]]
    )
    active = np.ones(len(pos), np.uint8)
    for expected in ([0, 1], [1]):
        assert native.wet_loads(geom, pos, active, mask, np.zeros_like(mu), mu, reduced, 0.0, 0.0, 0.1) == expected
        active[0] = 0
