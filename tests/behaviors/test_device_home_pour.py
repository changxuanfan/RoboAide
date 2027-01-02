"""One shared physical model. Independent liquid, heat, and infrared controllers."""

import mujoco
import pytest

from benchmark.home.adapter import Apartment
from robocare.behaviors import World


def apartment(barrier=False, reverse=False, *, basin=False):
    shelf = '<geom type="box" pos="0 0 .6" size=".2 .2 .01"/>' if barrier else ""
    m = mujoco.MjModel.from_xml_string(f"""<mujoco><option timestep=".001"/>
        <worldbody>{shelf}
          <body name="cup" pos="1 0 .5"><freejoint name="carry"/><geom size=".03"/></body>
          <body pos="1 1 .1"><joint name="lever" type="slide" range="0 1"/><geom size=".01"/></body>
        </worldbody></mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    fields = {"liquid": {"grid": False}}
    bedroom = World(
        m,
        d,
        [dict(name="cup", type="LiquidContainer", bind=dict(opening="mouth")), dict(name="tv", type="Television")],
        frames={"mouth": {"body": "cup", "pos": [0.0, 0.0, 0.04]}},
        fields=fields,
    )
    kitchen = World(
        m,
        d,
        [
            dict(name="s02/tap", type="Faucet", bind=dict(valve="lever", outlet="tip")),
            dict(name="s02/sink", type="LiquidContainer", bind=dict(opening="rim"), params=dict(basin=basin)),
        ],
        frames={"tip": {"body": "world", "pos": [0.0, 0.0, 0.7]}, "rim": {"body": "world", "pos": [0.0, 0.0, 0.2]}},
        fields=fields,
    )
    return Apartment(dict(s02=kitchen, s01=bedroom) if reverse else dict(s01=bedroom, s02=kitchen))


def advance(home, n=10):
    mujoco.mj_forward(home.model, home.data)
    for _ in range(n):
        home.data.time += 0.001
        home.step()


@pytest.mark.parametrize("reverse", [False, True])
def test_carried_cup_receives_stream_then_leaves_and_replays(reverse):
    h = apartment(reverse=reverse)
    kitchen, bed = h.rooms["s02"], h.rooms["s01"]
    water, other = kitchen.fields["liquid"], bed.fields["liquid"]
    h.data.joint("lever").qpos[0] = 1.0
    advance(h)
    assert water.volume("s02/sink") == pytest.approx(0.001)
    h.data.joint("carry").qpos[0] = 0.0
    h.data.joint("lever").qpos[0] = 0.0
    advance(h)
    saved = h.capture_state()
    for _ in range(2):
        h.data.joint("lever").qpos[0] = 1.0
        kitchen.fields["signal"].emit("tv", "power")
        advance(h, 20)
        assert h.observables()["s02/tap.into"] == "cup"
        assert other.volume("cup") == pytest.approx(0.002)
        assert water.volume("s02/sink") == pytest.approx(0.001)
        assert not h.observables()["tv.on"]
        assert "cup" not in water.s["c"]
        h.data.joint("carry").qpos[0] = 1.0
        h.data.joint("lever").qpos[0] = 0.0
        advance(h)
        h.data.joint("lever").qpos[0] = 1.0
        advance(h)
        assert water.volume("s02/sink") == pytest.approx(0.002)
        h.restore_state(saved)


def test_solid_shelf_blocks_foreign_container():
    h = apartment(barrier=True)
    h.data.joint("carry").qpos[0] = 0.0
    h.data.joint("lever").qpos[0] = 1.0
    advance(h, 20)
    assert h.rooms["s01"].fields["liquid"].volume("cup") == 0.0
    assert h.rooms["s02"].fields["liquid"].volume("s02/sink") == 0.0


def test_mixture_heat_and_overflow_follow_the_receiver():
    h = apartment()
    h.data.joint("carry").qpos[0] = 0.0
    advance(h)
    water = h.rooms["s02"].fields["liquid"]
    other = h.rooms["s01"].fields["liquid"]
    pos = [0.0, 0.0, 0.7]
    assert water.stream(pos, 0.35, 80.0, kind="tea", attrs={"steep_s": 25.0}) == "cup"
    assert other.contents("cup") == ({"tea": 0.3}, {"steep_s": 25.0})
    assert other.temp("cup") > 22.0
    assert water.heat.temp("room_air") == 22.0
    assert h.observables()["@liquid.spilled_l"] == pytest.approx(0.05)
    other.set_closed("cup", True)
    # The closed cup is a physical obstruction until it leaves the stream.
    assert water.stream(pos, 0.01) is None
    assert water.volume("s02/sink") == 0.0
    h.data.joint("carry").qpos[0] = 1.0
    advance(h)
    assert water.stream(pos, 0.01) == "s02/sink"


def test_fresh_backend_rebuilds_receiver_references():
    from types import SimpleNamespace

    from robocare.harness.backend import MujocoBackend

    def make():
        home = apartment()
        backend = MujocoBackend(
            "test", home.model, home.data, home, SimpleNamespace(set_robot_geoms=lambda _: None), None
        )
        backend.attach_robot(SimpleNamespace(geoms=lambda: [], capture_state=lambda: {}, restore_state=lambda _: None))
        advance(home)
        backend.prepare_recovery()
        return backend

    original, fresh = make(), make()
    original.data.joint("carry").qpos[0] = 0.0
    advance(original.sim)
    snap = original.capture()
    fresh.restore(snap)
    fresh.data.joint("lever").qpos[0] = 1.0
    dry = float(fresh.model.body("cup").mass[0])
    advance(fresh.sim, 20)
    cup = fresh.model.body("cup")
    assert cup.mass[0] == pytest.approx(dry + 0.002)
    assert fresh.model.body_subtreemass[cup.id] == cup.mass[0]
    assert fresh.sim.rooms["s01"].fields["liquid"].volume("cup") == pytest.approx(0.002)
    assert original.sim.rooms["s01"].fields["liquid"].volume("cup") == 0.0
    assert fresh.sim.rooms["s02"].fields["liquid"]._pour_peers[0] is fresh.sim.rooms["s01"].fields["liquid"]


@pytest.mark.parametrize("reverse", [False, True])
def test_overflow_returns_to_basin_in_other_room(reverse):
    home = apartment(reverse=reverse, basin=True)
    home.data.joint("carry").qpos[0] = 0.0
    advance(home)
    kitchen = home.rooms["s02"].fields["liquid"]
    carried = home.rooms["s01"].fields["liquid"]
    carried.add("cup", 0.29)
    target, accepted = kitchen.transfer([0.0, 0.0, 0.7], 0.05, kind="tea")
    assert target == "cup"
    assert accepted == pytest.approx(0.01)
    assert kitchen.contents("s02/sink")[0] == pytest.approx({"tea": 0.04})
    assert carried.volume("cup") == pytest.approx(0.3)
    assert kitchen.s["spilled_l"] == carried.s["spilled_l"] == 0.0


def test_stream_resamples_moving_mouth_between_ticks():
    h = apartment()
    bed, kitchen = h.rooms["s01"], h.rooms["s02"]
    water = kitchen.fields["liquid"]
    tip = [0.0, 0.0, 0.7]
    advance(h)
    for x, expected in [(1.0, False), (0.0, True), (1.0, False)]:
        h.data.joint("carry").qpos[0] = x
        mujoco.mj_forward(h.model, h.data)
        assert (
            any(owner is bed.fields["liquid"] and name == "cup" for owner, name, _ in water.receivers(tip)) is expected
        )


def test_stationary_rim_does_not_cache_field_state_or_expose_the_cache():
    h = apartment()
    room = h.rooms["s01"]
    cup = room.behaviors["cup"]
    water = room.fields["liquid"]
    advance(h)
    c = water.s["c"]["cup"]
    original = c["pos"].copy(), c["axis"].copy()
    saved = h.capture_state()
    for _ in range(2):
        c = water.s["c"]["cup"]
        c["pos"][0] = c["axis"][1] = 999.0
        cup.set_initial_liquid(0.02, 71.0, kind="tea")
        advance(h)
        assert (c["pos"], c["axis"]) == original
        assert cup.s["temp_c"] > 60.0
        assert cup.s["mix_ml"] == pytest.approx({"tea": 20.0})
        h.restore_state(saved)
        advance(h)
        assert cup.s["mix_ml"] == {}
