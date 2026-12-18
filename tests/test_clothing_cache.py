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
