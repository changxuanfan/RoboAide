"""Liquid and inventory commands and their downstream fields."""

import mujoco
import numpy as np
import pytest

from robocare.behaviors import World
from robocare.behaviors.library.lidded_vessels import SpoutVessel


def fixed(rows):
    m = mujoco.MjModel.from_xml_string("""<mujoco>
    <option timestep=".001"/>
    <worldbody><body><joint name="valve" type="slide" range="0 1"/><geom size=".01"/></body></worldbody>
    </mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    frames = dict(
        tank=dict(body="world", pos=[0.0, 0.0, 0.2]),
        cup=dict(body="world", pos=[0.0, 0.0, 0.1]),
        tip=dict(body="world", pos=[0.0, 0.0, 0.3]),
        spout=dict(body="world", pos=[0.0, 0.0, 0.11]),
        inverted=dict(body="world", pos=[0.0, 0.0, 0.2], quat=[0.0, 1.0, 0.0, 0.0]),
    )
    return World(m, d, rows, frames=frames, fields={"liquid": dict(grid=False)})


def tick(w, count=10):
    for _ in range(count):
        w.data.time += w.dt
        w.step()


CUP = dict(name="cup", type="LiquidContainer", bind=dict(opening="cup"))


def test_tap_excludes_tank_and_keeps_composition_and_properties():
    w = fixed(
        [
            dict(name="tank", type="LiquidContainer", bind=dict(opening="tank")),
            dict(name="tap", type="Faucet", bind=dict(outlet="tip", valve="valve"), params=dict(from_container="tank")),
            CUP,
        ]
    )
    lq = w.fields["liquid"]
    lq.add("tank", 0.001, temp_c=55.0, kind="tea", attrs={"steep_s": 22.0})
    w.data.joint("valve").qpos[0] = 1.0
    tick(w)
    assert w.observables()["tap.into"] == "cup"
    assert lq.volume("tank") == 0
    assert lq.volume("cup") == pytest.approx(0.001)
    assert lq.contents("cup") == ({"tea": 0.001}, {"steep_s": 22.0})


def test_spout_updates_public_mix_on_the_discharge_tick():
    w = fixed(
        [
            dict(
                name="can",
                type=SpoutVessel.__name__,
                bind=dict(opening="tank", spout="spout"),
                params=dict(volume_l=0.2),
            ),
            CUP,
        ]
    )
    tick(w)
    obs = w.observables()
    assert obs["can.spout_into"] == "cup"
    assert sum(obs["can.mix_ml"].values()) == pytest.approx(1000 * obs["can.volume_l"])
    assert obs["can.volume_l"] + obs["cup.volume_l"] == pytest.approx(0.2)


def test_upside_down_flask_uses_central_outflow_without_nan():
    w = fixed([dict(name="flask", type="NeckedFlask", bind=dict(opening="inverted"), params=dict(volume_l=0.25)), CUP])
    with np.errstate(invalid="raise", divide="raise"):
        tick(w)
    assert w.observables()["cup.volume_l"] == pytest.approx(0.0006)
    assert w.fields["liquid"].s["c"]["flask"]["pouring"]  # the visible stream follows this flag


@pytest.mark.parametrize("verb", ["drink", "fill"])
@pytest.mark.parametrize("liters", [-0.5, float("nan"), float("inf")])
def test_reject_invalid_liquid_amounts_without_edit(verb, liters):
    w = fixed([CUP])
    tick(w)
    lq = w.fields["liquid"]
    before = lq.capture_state()
    result = w.command("cup", verb, liters=liters)
    assert not result["ok"] and before == lq.capture_state()


@pytest.mark.parametrize("verb", ["take", "put"])
@pytest.mark.parametrize("n", [-1, 0, 0.5, True])
def test_reject_invalid_inventory_counts(verb, n):
    w = fixed([dict(name="box", type="Inventory", params=dict(compartments={"cell": {"item": 2}}))])
    result = w.command("box", verb, compartment="cell", item="item", n=n)
    assert not result["ok"] and w.observables()["box.total"] == 2
