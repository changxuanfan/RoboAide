"""An outer basin collects overflow without stealing the inner vessel's stream."""

import mujoco
import pytest

from robocare.behaviors import World


def nested(*, barrier=None, moved=False, drain=False):
    block = (
        ""
        if barrier is None
        else f'<body name="block"><geom type="box" pos="0 0 {barrier}" size=".05 .05 .005"/></body>'
    )
    model = mujoco.MjModel.from_xml_string(f"""<mujoco><worldbody>
        <body name="sink"><geom type="box" pos="0 0 -.005" size=".2 .2 .005"/></body>
        <body name="cup" pos="{0.4 if moved else 0} 0 0"><geom type="box" pos="0 0 .049" size=".03 .03 .001"/></body>
        {block}</worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    frames = dict(
        rim=dict(body="sink", pos=[0.0, 0.0, 0.0 if drain else 0.2]), mouth=dict(body="cup", pos=[0.0, 0.0, 0.15])
    )
    rows = [
        dict(
            name="outer",
            type="LiquidContainer",
            bind=dict(opening="rim"),
            params=dict(radius=0.2, height=0.2, capacity_l=25.0, drain=drain, basin=not drain),
        ),
        dict(
            name="inner",
            type="LiquidContainer",
            bind=dict(opening="mouth"),
            params=dict(radius=0.03, height=0.10, capacity_l=0.2),
        ),
    ]
    return World(model, data, rows, frames=frames, fields={"liquid": dict(grid=False)}).fields["liquid"]


TIP = [0.0, 0.0, 0.3]


def test_open_cup_in_basin_then_submerged():
    liquid = nested()
    assert liquid.stream(TIP, 0.05) == "inner"
    liquid.add("outer", 21.0)
    assert liquid.stream(TIP, 0.05) == "outer"
    assert liquid.volume("inner") == pytest.approx(0.05)
    assert nested(moved=True).stream(TIP, 0.05) == "outer"


@pytest.mark.parametrize("height", [0.16, 0.18, 0.24])
def test_barrier_below_or_above_rim(height):
    liquid = nested(barrier=height)
    if height == 0.16:
        liquid.set_closed("inner", True)
    assert liquid.stream(TIP, 0.05) is None
    assert liquid.s["patches"][0]["surface"] == "block"
    assert liquid.volume("outer") == liquid.volume("inner") == 0.0


def test_overflow_conserves_contents_and_updates_both_observations():
    liquid = nested()
    liquid.add("inner", 0.19)
    assert liquid.stream(TIP, 0.05, kind="tea", attrs={"steep_s": 25.0}) == "inner"
    assert liquid.contents("outer")[0] == pytest.approx({"tea": 0.04})
    assert liquid.contents("outer")[1] == {"steep_s": 25.0}
    assert liquid.world.behaviors["outer"].s["volume_l"] == pytest.approx(0.04)
    assert liquid.world.behaviors["inner"].s["volume_l"] == pytest.approx(0.2)
    assert liquid.s["spilled_l"] == 0.0


def test_drain_lands_at_grate():
    liquid = nested(drain=True, moved=True)
    assert liquid.stream(TIP, 0.05) == "outer"
    liquid.jets = dict(tap=dict(top=TIP, into="outer", rate_lps=0.1))
    (jet,) = liquid.shapes()
    assert jet["z"] == pytest.approx(0.0)
    assert jet["onto"] == "solid"
    assert liquid.s["c"]["outer"]["in_l"] == 0.05


def test_cooker_preserves_unrelated_components():
    from benchmark.objects.rice_cooker import RiceCooker

    liquid = nested()
    for kind, amount in [("water", 0.1), ("rice", 0.04), ("oil", 0.01)]:
        liquid.add("inner", amount, kind=kind)
    cooker = RiceCooker("cooker", dict(pot="inner", simmer_s=1.0))
    cooker.f = liquid.world.fields
    cooker.setup({})
    cooker.step(dict(sensor=-0.003, lid_closed=True, pot_temp=99.5, cook=True, off=False), 1.0)
    assert cooker.s["cooked"]
    assert liquid.contents("inner")[0] == pytest.approx({"cooked_rice": 0.14, "oil": 0.01})


def test_oil_bottle_uses_registered_density():
    from robocare.behaviors.library.jar_and_egg_tools import bindings_jar
    from tests.behaviors.test_device_transfer import fixed

    recipe = bindings_jar("sesame_oil_bottle", liquid=True, opener=None)
    (row,) = [r for r in recipe if r["type"] == "LiquidContainer"]
    world = fixed([dict(row, bind=dict(opening="cup"))])
    field = world.fields["liquid"]
    assert field.contents(row["name"])[0] == {"oil": 0.18}
    assert field.liquid_kg(row["name"]) == pytest.approx(0.1656)
