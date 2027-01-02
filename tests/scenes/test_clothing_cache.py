"""Obstacle motion reruns pressure even when the underlying body fit is reusable."""

from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from robocare.resident import posed_garments as clothes
from robocare.resident.garment_support import Support


def test_fit_cache_tracks_body_support_and_other_actors_separately():
    class Model:
        geom_size = np.ones((2, 3))

    m = Model()
    d = NS(model=m, xpos=np.zeros((2, 3)), geom_xpos=np.zeros((2, 3)), geom_xmat=np.zeros((2, 9)))
    surface = Support.__new__(Support)
    surface.ids = np.array([0])
    surface.gaps = lambda d, obstacles=None: np.array([0.001])
    surface.obstacles = lambda d: np.array([1])

    def press(data, gaps, shell, out, obstacles):
        out["pants"] += data.geom_xpos[obstacles]

    surface.fit = Mock(side_effect=press)
    actor = clothes._Clothing.__new__(clothes._Clothing)
    actor.ensure_ready = lambda: None
    actor.transforms = lambda d: d.xpos[:1]
    actor.ids = np.array([0])
    actor.shoes = None
    actor.support = surface
    actor.body_fit = actor.last = (None, None)
    rest = np.zeros((1, 3))
    rest.setflags(write=False)
    actor._body_fit = Mock(return_value=(None, {}, (), {"pants": rest}, None, None))
    other = NS(prefix="p2", transforms=lambda d: d.xpos[1:])
    actor.interacting_surfaces = Mock(side_effect=lambda *_: iter([object()]))

    with patch.dict(clothes._bound, {m: {"p1": actor, "p2": other}}):
        opening = actor.posed(d)
        assert actor.posed(d) is opening
        assert surface.fit.call_count == 1
        for position in (1.0, 2.0, 0.0):
            d.geom_xpos[1] = position
            result = actor.posed(d)
            np.testing.assert_array_equal(result["pants"], np.full((1, 3), position))
            assert not result["pants"].flags.writeable
        assert actor._body_fit.call_count == 1
        assert surface.fit.call_count == 4
        np.testing.assert_array_equal(opening["pants"], rest)
        for i, target in enumerate((d.xpos[0], d.xpos[1], d.geom_xpos[0], m.geom_size[0]), 2):
            target[0] += 0.001
            actor.posed(d)
            assert actor._body_fit.call_count == i

        # A remote actor can move without changing the fitted clothing. The
        # next near pose must still invalidate the solution on both transitions.
        actor.interacting_surfaces.side_effect = lambda *_: iter(())
        last = actor.posed(d)
        d.xpos[1] += 2
        assert actor.posed(d) is last
        assert actor._body_fit.call_count == 5
        actor.interacting_surfaces.side_effect = lambda *_: iter([object()])
        actor._body_fit.return_value = (None, {}, (object(),), {"pants": rest}, None, None)
        actor.share_gap = Mock()
        surface.active = lambda _: ([], [])
        d.xpos[1] -= 2
        near = actor.posed(d)
        assert near is not last
        actor.share_gap.assert_called_once()
        actor._body_fit.return_value = (None, {}, (), {"pants": rest}, None, None)
        actor.interacting_surfaces.side_effect = lambda *_: iter(())
        d.xpos[1] += 2
        assert actor.posed(d) is not near
        assert actor._body_fit.call_count == 7


def test_neighbour_check_uses_skinned_vertices_and_padding():
    shell = NS(V=np.zeros((1, 3)))
    actor = clothes._Clothing.__new__(clothes._Clothing)
    other = NS(
        ensure_ready=lambda: None,
        weight={"skin": np.ones((1, 1))},
        parts={"skin": (np.array([[-1.0, 0.0, 0.0]]),)},
        faces=(),
    )
    pose = np.c_[np.eye(3).reshape(1, 9), [[1.149, 0.0, 0.0]]]
    with patch.object(clothes, "_Surface") as mesh:
        assert list(actor.interacting_surfaces(shell, [(other, pose)])) == [mesh.return_value]
        pose[0, 9] += 0.002
        assert list(actor.interacting_surfaces(shell, [(other, pose)])) == []
        mesh.assert_called_once()


def test_gap_filter_matches_individual_distances_with_rotations_and_live_masks():
    import threading

    import mujoco

    from robocare.resident.garment_support import REACH

    # Moving pads with different collision bits, a plane, a rotated obstacle
    # with a loose bounding sphere, and an initially disabled block.
    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <geom type="plane" size="2 2 .1" contype="1" conaffinity="0"/>
        <geom type="box" size=".01 .1 .25" pos="0 .02 .18" euler="30 0 30" contype="2" conaffinity="0"/>
        <geom type="sphere" size=".04" pos="-.03 0 .08" contype="0" conaffinity="0"/>
        <body>
          <freejoint/>
          <geom type="sphere" size=".04" contype="0" conaffinity="1"/>
          <geom type="sphere" size=".03" pos=".08 0 0" contype="0" conaffinity="2"/>
        </body>
      </worldbody>
    </mujoco>""")
    data = mujoco.MjData(model)
    s = Support.__new__(Support)
    s.ids = np.array([3, 4])
    s.other = np.arange(3)
    s.lock = threading.Lock()
    for step in range(45):
        model.geom_contype[2] = step % 4
        data.qpos[:3] = [-0.16 + 0.006 * step, 0.0, 0.04 + 0.002 * (step % 15)]
        mujoco.mj_forward(model, data)
        for subset in (s.other, s.other[:2], s.other[:0]):
            expected = np.full(len(s.ids), REACH)
            for i, pad in enumerate(s.ids):
                for j in subset:
                    if model.geom_conaffinity[pad] & model.geom_contype[j]:
                        gap = mujoco.mj_geomDistance(model, data, pad, j, REACH, None)
                        expected[i] = min(expected[i], gap)
            np.testing.assert_array_equal(s.gaps(data, subset), expected)
            if len(subset) == 3:
                np.testing.assert_array_equal(s.gaps(data), expected)


def test_support_cull_matches_full_rotated_bounds_and_live_sizes():
    import mujoco
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(391)
    n = 300
    box, plane, mesh, other = (
        int(k)
        for k in (
            mujoco.mjtGeom.mjGEOM_BOX,
            mujoco.mjtGeom.mjGEOM_PLANE,
            mujoco.mjtGeom.mjGEOM_MESH,
            mujoco.mjtGeom.mjGEOM_SPHERE,
        )
    )
    model = NS(
        geom_type=rng.choice([box, mesh, other, plane], n),
        geom_contype=np.ones(n, int),
        geom_conaffinity=np.ones(n, int),
        geom_size=rng.random((n, 3)),
        geom_aabb=rng.uniform(-0.8, 0.8, (n, 6)),
        geom_rbound=rng.random(n),
    )
    model.geom_aabb[:, 3:] = abs(model.geom_aabb[:, 3:])
    s = Support.__new__(Support)
    s.ids = np.arange(4)
    s.other = np.arange(4, n)
    for _ in range(20):
        pos = rng.normal(size=(n, 3)) * 4
        rot = Rotation.random(n, random_state=rng).as_matrix()
        model.geom_contype[4:] = rng.integers(0, 2, n - 4)
        model.geom_conaffinity[4:] = 0
        model.geom_size[:] = rng.random((n, 3))
        d = NS(model=model, geom_xpos=pos, geom_xmat=rot.reshape(n, 9))
        p, r = pos[s.ids], model.geom_rbound[s.ids, None] + 0.08
        lower, upper = (p - r).min(0), (p + r).max(0)
        expected = []
        for i in s.other:
            if not model.geom_contype[i] or model.geom_type[i] == other:
                continue
            center = pos[i] + rot[i] @ model.geom_aabb[i, :3]
            half = abs(rot[i]) @ (model.geom_size[i] if model.geom_type[i] == box else model.geom_aabb[i, 3:])
            if model.geom_type[i] == plane or ((center + half >= lower) & (center - half <= upper)).all():
                expected.append(i)
        np.testing.assert_array_equal(s.obstacles(d), expected)


def test_camera_settling_preserves_seams_and_invalidates_on_support_motion():
    actor = clothes._Clothing.__new__(clothes._Clothing)
    actor.support = NS(mesh_clearance={})
    actor.sewn = np.array([0]), np.array([1])
    actor.split = [1]
    actor.parts = {name: (np.zeros((1, 3)),) for name in ("skin", "sweater", "sweater_rib")}
    actor.weight = {name: np.ones((1, 1)) for name in actor.parts}
    cached = {name: np.zeros((1, 3)) for name in ("sweater", "sweater_rib")}
    data = NS(geom_xpos=np.zeros((1, 3)), geom_xmat=np.eye(3).reshape(1, 9), model=NS(geom_rbound=np.ones(1)))
    obstacles = np.array([0])

    def key(x, gap=0.001, people=()):
        mat = np.zeros((1, 12))
        mat[0, 9] = x
        return (
            mat.tobytes(),
            (
                np.array([gap]).tobytes(),
                obstacles.tobytes(),
                data.geom_xpos.tobytes(),
                data.geom_xmat.tobytes(),
                b"size",
            ),
            people,
        )

    original = key(0)

    def solve(x, gap=0.001, people=()):
        frame = key(x, gap, people)
        return actor._settling(
            data, original, frame, np.frombuffer(frame[0]).reshape(1, 12), np.array([gap]), obstacles, cached
        )

    for step in (0.0001, 0.0004, 0.0007):
        moved = solve(step)
        np.testing.assert_array_equal(moved["sweater"], [[step, 0.0, 0.0]])
        np.testing.assert_array_equal(moved["sweater_rib"], moved["sweater"])
        assert not moved["sweater"].flags.writeable
    assert not cached["sweater"].any()
    assert solve(0.0008) is None
    assert solve(0.0001, gap=0.0007) is None
    assert solve(0.0001, people=(("p", b"other"),)) is None
    other = (("p", b"pose"),)
    old_pair, new_pair = key(0, people=other), key(0.0001, people=other)

    def pair():
        return actor._settling(
            data,
            old_pair,
            new_pair,
            np.frombuffer(new_pair[0]).reshape(1, 12),
            np.array([0.001]),
            obstacles,
            cached,
            [other],
        )

    actor.body_fit = None, ("body", None, [])
    actor.interacting_surfaces = lambda *a, padding: iter([] if padding >= 0.15075 else ["near"])
    assert pair() is not None
    actor.interacting_surfaces = lambda *a, **kw: iter(["near"])
    assert pair() is None
    actor.body_fit = None, ("body", None, ["near"])
    actor.interacting_surfaces = lambda *a, **kw: iter([])
    assert pair() is None
    data.geom_xpos[0, 0] = 0.0008
    assert solve(0.0001) is None
    actor.support.mesh_clearance[0] = np.zeros(3), np.zeros(3), 0.01
    assert solve(0.0001) is not None
    data.geom_xpos[0, 0] = 0.0091
    assert solve(0.0001) is None


def test_fold_interpolation_matches_nearest_extension():
    from scipy.ndimage import map_coordinates

    from robocare.resident.garment_folds import _linear

    random = np.random.default_rng(31)
    field = random.random((7, 9, 5))
    points = random.uniform(-2, 11, (50, 3))
    points[:2] = [(0, 0, 0), (6, 8, 4)]
    expected = map_coordinates(field, points.T, order=1, mode="nearest")
    actual = [_linear(field, *point) for point in points]
    np.testing.assert_allclose(actual, expected, atol=2e-15, rtol=0)


def test_compiled_pressure_matches_triangle_reduction():
    from robocare.resident.garment_surface import _pressure, _Surface, _unit

    rng = np.random.default_rng(4)
    vertices = rng.normal(size=(120, 3)) * 0.006
    faces = np.arange(len(vertices)).reshape(-1, 3)
    surface = _Surface(vertices, faces)
    points = rng.normal(size=(64, 3)) * 0.003
    indices, weights, q, sq = surface.candidates(points)
    normals = _unit((weights[..., None] * surface.N[indices]).sum(2))
    heights = ((points[:, None] - q) * normals).sum(2)
    distance = np.sqrt(sq)
    near = np.clip(1 - (distance - distance.min(1)[:, None] - 0.0003) / 0.006, 0, 1)
    dist = np.linalg.norm(points[:, None] - vertices[indices].mean(2), axis=2)
    taper = np.clip((dist[:, -1:] - dist) / 0.003, 0, 1)
    expected = (near * taper * np.clip((0.0018 - heights) / 0.002, 0, 1)).max(1)
    actual = _pressure(points, vertices, surface.N, indices, weights, q, sq)
    np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=0)
