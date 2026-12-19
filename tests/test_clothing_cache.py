"""Obstacle motion reruns pressure even when the underlying body fit is reusable."""
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from roboaide.resident import posed_garments as clothes
from roboaide.resident.garment_support import Support


def test_fit_cache_tracks_body_support_and_other_actors_separately():
    class Model:
        geom_size = np.ones((2, 3))

    m = Model()
    d = NS(model=m, xpos=np.zeros((2, 3)), geom_xpos=np.zeros((2, 3)), geom_xmat=np.zeros((2, 9)))
    surface = Support.__new__(Support)
    surface.ids = np.array([0])
    surface.gaps = lambda d: np.array([.001])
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

    with patch.dict(clothes._bound, {m: {"p1": actor, "p2": other}}):
        opening = actor.posed(d)
        assert actor.posed(d) is opening
        assert surface.fit.call_count == 1
        for position in (1., 2., 0.):
            d.geom_xpos[1] = position
            result = actor.posed(d)
            np.testing.assert_array_equal(result["pants"], np.full((1, 3), position))
            assert not result["pants"].flags.writeable
        assert actor._body_fit.call_count == 1
        assert surface.fit.call_count == 4
        np.testing.assert_array_equal(opening["pants"], rest)
        for i, target in enumerate((d.xpos[0], d.xpos[1], d.geom_xpos[0], m.geom_size[0]), 2):
            target[0] += .001
            actor.posed(d)
            assert actor._body_fit.call_count == i


def test_gap_filter_matches_individual_distances_with_rotations_and_live_masks():
    import threading

    import mujoco

    from roboaide.resident.garment_support import REACH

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
        data.qpos[:3] = [-.16 + .006*step, 0., .04 + .002*(step % 15)]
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
    box, plane, mesh, other = (int(k) for k in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_PLANE,
                                               mujoco.mjtGeom.mjGEOM_MESH, mujoco.mjtGeom.mjGEOM_SPHERE))
    model = NS(geom_type=rng.choice([box, mesh, other, plane], n), geom_contype=np.ones(n, int),
               geom_conaffinity=np.ones(n, int), geom_size=rng.random((n,3)),
               geom_aabb=rng.uniform(-.8,.8,(n,6)), geom_rbound=rng.random(n))
    model.geom_aabb[:,3:] = abs(model.geom_aabb[:,3:])
    s = Support.__new__(Support)
    s.ids = np.arange(4)
    s.other = np.arange(4,n)
    for _ in range(20):
        pos = rng.normal(size=(n,3))*4
        rot = Rotation.random(n, random_state=rng).as_matrix()
        model.geom_contype[4:] = rng.integers(0,2,n-4)
        model.geom_conaffinity[4:] = 0
        model.geom_size[:] = rng.random((n,3))
        d = NS(model=model,geom_xpos=pos,geom_xmat=rot.reshape(n,9))
        p,r = pos[s.ids], model.geom_rbound[s.ids,None] + .08
        lower,upper = (p-r).min(0),(p+r).max(0)
        expected = []
        for i in s.other:
            if not model.geom_contype[i] or model.geom_type[i]==other:
                continue
            center = pos[i]+rot[i] @ model.geom_aabb[i,:3]
            half = abs(rot[i]) @ (model.geom_size[i] if model.geom_type[i]==box else model.geom_aabb[i,3:])
            if model.geom_type[i]==plane or ((center+half>=lower)&(center-half<=upper)).all():
                expected.append(i)
        np.testing.assert_array_equal(s.obstacles(d),expected)
