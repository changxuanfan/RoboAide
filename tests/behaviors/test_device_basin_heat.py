"""A dry, closed tap does not imply a constant basin temperature."""

import mujoco
import pytest

from benchmark.objects.bathroom.wash import S04VanityBasin
from robocare.behaviors import World
from robocare.physics import asset


def test_empty_basin_reports_cooling_and_new_external_temperature(monkeypatch):
    # A one-litre bowl with constant cross section isolates the thermal update from the scene pack.
    cavity = dict(
        heights_m=[0.0, 0.1],
        liters=[0.0, 1.0],
        floor_z=0.0,
        rim_z=0.1,
        mark_h_m=0.05,
        capacity_l=1.0,
        area_mark_m2=0.01,
        drain=dict(gasket_r=0.012, sealed_tol_m=0.0002, hole_r=0.01, stem_r=0.002),
    )
    monkeypatch.setattr(asset, "description", lambda name: {"cavity": cavity})

    m = mujoco.MjModel.from_xml_string("""<mujoco><option timestep=".001"/><worldbody>
      <body pos="1 0 0"><joint name="lift" type="slide" range="0 1"/><geom size=".01"/></body>
      <body pos="2 0 0"><joint name="swivel" type="slide" range="-1 1"/><geom size=".01"/></body>
      <body pos="3 0 0"><joint name="plug" type="slide" range="0 .02"/><geom size=".01"/></body>
    </worldbody></mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    w = World(
        m,
        d,
        [
            dict(
                name="sink",
                type=S04VanityBasin.__name__,
                bind=dict(lift="lift", swivel="swivel", plug="plug", load="plug", mouth="world", outlet="world"),
            )
        ],
    )
    heat, liquid = w.fields["heat"], w.fields["liquid"]

    def advance(count):
        for _ in range(count):
            d.time += 0.001
            w.step()

    liquid.add("sink", 0.5, 65.0)
    advance(10)
    liquid.remove("sink", 0.5)
    advance(10)
    old = w.observables()["sink.water_temp_c"]
    advance(40)
    cooled = heat.temp("sink")
    assert cooled < old
    assert w.observables()["sink.water_temp_c"] == pytest.approx(cooled, abs=1e-10)
    heat.set_temp("sink", 31.0)
    advance(10)
    assert w.observables()["sink.water_temp_c"] == 31.0


def test_overflow_reaches_floor_in_rotated_vanity(monkeypatch):
    import numpy as np

    # The opening itself is turned 45 degrees within a 90 degree placement.
    cavity = dict(
        heights_m=[0.0, 0.1],
        liters=[0.0, 1.0],
        floor_z=0.7,
        rim_z=0.8,
        mark_h_m=0.05,
        capacity_l=1.0,
        area_mark_m2=0.008,
        opening="mouth",
        drain=dict(gasket_r=0.012, sealed_tol_m=0.0002, hole_r=0.01, stem_r=0.002),
    )
    stub = dict(
        cavity=cavity,
        bounds=[[0.0, -0.6, 0.3], [0.6, 0.6, 0.8]],
        frames={"mouth": dict(pos=[0.3, 0.0, 0.8], quat=[0.92387953, 0.0, 0.0, 0.38268343])},
    )
    monkeypatch.setattr(asset, "description", lambda name: stub)
    model = mujoco.MjModel.from_xml_string("""
      <mujoco><worldbody>
        <geom type="plane" size="4 4 .1"/>
        <geom type="box" pos="1 1 .69" size=".25 .25 .01"/>
        <site name="rim" pos="1 1 .8" euler="0 0 135"/>
        <body pos="0 1 0"><joint name="lift" type="slide" range="0 1"/><geom size=".01"/></body>
        <body pos="0 2 0"><joint name="swivel" type="slide" range="-1 1"/><geom size=".01"/></body>
        <body pos="0 3 0"><joint name="plug" type="slide" range="0 .02"/><geom size=".01"/></body>
      </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ports = dict(lift="lift", swivel="swivel", plug="plug", load="plug", mouth="rim", outlet="rim")
    w = World(
        model, data, [dict(name="bowl", type=S04VanityBasin.__name__, bind=ports)], fields={"liquid": {"grid": False}}
    )
    lq = w.fields["liquid"]
    name, accepted = lq.transfer(np.array([1.0, 1.0, 1.0]), 1.25)
    assert name == "bowl" and accepted == pytest.approx(1.0)
    lq.step(0.01, 0.01)
    assert lq.volume("bowl") == pytest.approx(1.0)
    assert lq.s["spilled_l"] == pytest.approx(0.25)
    (patch,) = lq.s["patches"]
    assert patch["l"] == pytest.approx(0.25)
    np.testing.assert_allclose([patch["x"], patch["y"], patch["z"]], [1.0, 1.32, 0.0], atol=1e-6)
