"""Moving receivers, measured overflow, and fractional heat periods."""

import math

import mujoco
import pytest

from benchmark.home.adapter import Apartment
from benchmark.objects.appliances import InductionHob
from robocare.behaviors import World
from robocare.behaviors.library.care_aids import DosePump
from tests.behaviors.test_sheet_inputs import pack


def model():
    m = mujoco.MjModel.from_xml_string("""<mujoco><option timestep=".001" gravity="0 0 0"/><worldbody>
    <body name="cup" pos="0 0 .5"><freejoint name="carry"/><geom size=".03" mass=".100"/></body>
    <body pos="1 1 .1"><joint name="flow" type="slide" range="0 1" damping="1"/><geom size=".01"/></body>
    </worldbody></mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


FRAMES = {
    "mouth": {"body": "cup", "pos": [0.0, 0.0, 0.04]},
    "tip": {"body": "world", "pos": [0.0, 0.0, 0.72]},
    "rim": {"body": "world", "pos": [0.0, 0.0, 0.25]},
}
TAP = dict(name="tap", type="Faucet", bind=dict(valve="flow", outlet="tip"))
SINK = dict(name="sink", type="LiquidContainer", bind=dict(opening="rim"))
CUP = dict(name="cup", type="LiquidContainer", bind=dict(opening="mouth"))


def step(w, count, on=False):
    for _ in range(count):
        w.data.joint("flow").qpos[0] = float(on)
        w.data.joint("flow").qvel[0] = 0.0
        mujoco.mj_step(w.model, w.data)
        w.step()


@pytest.mark.parametrize("order", ["local", "source_first", "receiver_first"])
@pytest.mark.parametrize("speed", [-0.2, 0.2])
def test_live_mouth_and_mass_on_the_transfer_tick(order, speed):
    m, d = model()
    if order == "local":
        h = World(m, d, [TAP, SINK, CUP], frames=FRAMES)
    else:
        source = World(m, d, [TAP, SINK], frames=FRAMES)
        receiver = World(m, d, [CUP], frames=FRAMES)
        h = Apartment(dict(s01=source, s02=receiver) if order == "source_first" else dict(s02=receiver, s01=source))
    # The moving cup crosses its radius (35 mm) between samples.
    d.joint("carry").qpos[0] = 0.035 - 0.015 * speed
    d.joint("carry").qvel[0] = speed
    step(h, 19)
    step(h, 1, True)
    expected = 0.001 if speed < 0 else 0.0
    assert h.observables()["tap.into"] == ("cup" if speed < 0 else "sink")
    assert h.observables()["cup.volume_l"] == pytest.approx(expected)
    assert m.body("cup").mass[0] == pytest.approx(0.1 + expected)
    saved = h.capture_state()
    d.qfrc_applied[0] = 1.0
    step(h, 1)
    direct = d.qvel[0]
    h.restore_state(saved)
    assert m.body("cup").mass[0] == pytest.approx(0.1 + expected)
    d.qfrc_applied[0] = 1.0
    step(h, 1)
    assert d.qvel[0] == direct


@pytest.mark.parametrize("volume", [0.1, 0.298, 0.3])
@pytest.mark.parametrize("home", [False, True])
def test_dose_counts_only_retained_liquid(volume, home):
    m, d = model()
    cup = dict(CUP, params={"volume_l": volume})
    pump = dict(name="pump", type=DosePump.__name__, bind=dict(pump="flow", outlet="tip"))
    if home:
        w = Apartment(dict(s01=World(m, d, [cup], FRAMES), s02=World(m, d, [pump], FRAMES)))
    else:
        w = World(m, d, [cup, pump], FRAMES)
    step(w, 20)
    step(w, 4, True)
    step(w, 16)
    obs = w.observables()
    take = min(0.005, 0.3 - volume)
    assert obs["pump.dispensed_l"] == pytest.approx(0.005)
    assert obs["pump.received_l"].get("cup", 0.0) == pytest.approx(take)
    assert obs["pump.doses"].get("cup", 0.0) == pytest.approx(take / 0.005)
    assert obs["cup.received_l"] == pytest.approx(take)
    assert obs["pump.missed_l"] == pytest.approx(0.005 - take)
    assert obs["@liquid.spilled_l"] + obs["cup.volume_l"] == pytest.approx(volume + 0.005)


@pytest.mark.parametrize("start", [0, 10, 30, 40, 60, 90])
def test_power_integrates_between_switch_edges_including_restore(start):
    m, d = model()
    w = World(
        m,
        d,
        [
            dict(
                name="pot",
                type="ElectricKettle",
                bind=dict(opening="mouth", lever="flow", lever_spring="flow", lever_damping="flow"),
                params=dict(volume_l=0.6, loss_w_per_k=0.0),
            )
        ],
        FRAMES,
    )
    heat = w.fields["heat"]
    before = heat.temp("pot")
    step(w, start)
    step(w, 10, True)
    saved = w.capture_state()
    for _ in range(2):
        step(w, 100)
        assert (heat.temp("pot") - before) * heat.s["C"]["pot"] == pytest.approx(15.0)
        assert len(w.fields["sound"].events(kind="click")) == 2
        w.restore_state(saved)


def test_empty_kettle_timer_trips_without_heating():
    m, d = model()
    w = World(
        m,
        d,
        [
            dict(
                name="pot",
                type="ElectricKettle",
                bind=dict(opening="mouth", lever="flow", lever_spring="flow", lever_damping="flow"),
                params=dict(dry_s=0.1),
            )
        ],
        FRAMES,
    )
    step(w, 50, True)
    assert not w.observables()["pot.heating"]
    step(w, 60, True)
    assert w.observables()["pot.off_reason"] == "dry"
    assert w.fields["heat"].temp("pot") == 22.0


def test_invalid_commands_are_atomic():
    m, d = model()
    w = World(
        m,
        d,
        [
            dict(name="hob", type=InductionHob.__name__, bind=dict(zones=["mouth"] * 4)),
            dict(name="pump", type=DosePump.__name__, bind=dict(pump="flow", outlet="tip")),
        ],
        FRAMES,
    )
    for bad in (-1, math.inf, math.nan, True):
        assert not w.command("pump", "refill", liters=bad)["ok"]
    assert w.observables()["pump.remaining_l"] == 0.3
    for bad in (-1, 0.5, math.inf, 4, True):
        assert not w.command("hob", "set", level=5, zone=bad)["ok"]
    for bad in (-1, 0.5, math.inf, 10, True):
        assert not w.command("hob", "set", level=bad, zone=0)["ok"]
    assert w.observables()["hob.levels"] == [0] * 4
    assert w.command("hob", "set", level=4, zone=3)["ok"]
    assert w.command("hob", "off")["ok"]
    box = pack()
    for bad in (-1, 1.5, True, math.nan):
        assert not box.command("box", "restock", count=bad)["ok"]
    assert box.observables()["box.total"] == 5


def test_two_heaters_and_a_surface_share_time_without_stepping_other_nodes():
    m, d = model()
    w = World(m, d, [CUP], FRAMES)
    h = w.fields["heat"]
    for node in ("a", "b", "other"):
        h.add_node(node, 0.0, 1.0)
    h.set_pos("a", [3.0, 2.0, 1.0])
    h.set_pos("b", [3.0, 2.0, 1.0])
    h.set_power("other", 7.0)
    step(w, 5)
    h.set_power("a", 100.0, "hot")
    step(w, 5)
    h.set_surface("plate", [3.0, 2.0, 1.0], 0.1, 0.1, 200.0)
    step(w, 5)
    h.set_power("a", -50.0, "cold")
    step(w, 10)
    h.set_power("a", 0.0, "hot")
    saved = w.capture_state()
    for _ in range(2):
        step(w, 5)
        h.set_surface("plate", [3.0, 2.0, 1.0], 0.1, 0.1, 0.0)
        step(w, 10)
        h.set_power("a", 0.0, "cold")
        step(w, 10)
        assert h.temp("a") == pytest.approx(2.0 + 2.0 - 1.25)
        assert h.temp("b") == pytest.approx(2.0)
        assert h.temp("other") == 7.0 * 0.05
        w.restore_state(saved)


@pytest.mark.parametrize("same_room", [False, True])
def test_hinged_lid_is_read_when_the_stream_reaches_it(same_room):
    m, d = model()
    cup = dict(CUP, bind=dict(opening="mouth", lid="flow"))
    if same_room:
        h = World(m, d, [TAP, cup], FRAMES)
    else:
        h = Apartment(dict(s01=World(m, d, [TAP], FRAMES), s02=World(m, d, [cup], FRAMES)))
    step(h, 19)
    assert h.observables()["cup.closed"]
    # The same joint drives the lid and the valve on this fixture.
    step(h, 1, True)
    assert h.observables()["tap.into"] == "cup"
    assert h.observables()["cup.volume_l"] == pytest.approx(0.001)


def test_air_pump_partial_catch_is_visible_before_next_field_tick():
    m, d = model()
    w = World(
        m,
        d,
        [
            dict(SINK, params={"volume_l": 0.2}),
            dict(CUP, params={"volume_l": 0.28}),
            dict(name="pump", type="AirPump", bind=dict(pump="flow", outlet="tip"), params={"source": "sink"}),
        ],
        FRAMES,
    )
    step(w, 4, True)
    obs = w.observables()
    assert obs["pump.caught_l"] == pytest.approx(0.02)
    assert obs["pump.missed_l"] == pytest.approx(0.05)
    assert obs["sink.volume_l"] == pytest.approx(0.13)
    assert obs["cup.volume_l"] == pytest.approx(0.3)
    assert m.body("cup").mass[0] == pytest.approx(0.4)


def test_drip_tray_cannot_absorb_more_than_remaining_space():
    from robocare.behaviors.library.living_room_aids import WaterDispenser

    m, d = model()
    w = World(
        m,
        d,
        [
            dict(SINK, params={"volume_l": 0.2}),
            dict(CUP, params={"volume_l": 0.298}),
            dict(
                name="pump",
                type=WaterDispenser.__name__,
                bind=dict(btn_hot="flow", btn_warm="flow", btn_room="flow", lock="flow", outlet="tip"),
                params=dict(tank="sink", tray="cup", tray_body="world", hot_delay=0.0),
            ),
        ],
        FRAMES,
        fields={"liquid": dict(grid=False, evap_l_per_m2_h=0.0)},
    )
    lq = w.fields["liquid"]
    lq.spill([2.0, 2.0, 0.75], 0.005, kind="tea")
    step(w, 10)
    assert w.observables()["pump.drained_to_tray_l"] == pytest.approx(0.002)
    assert w.observables()["cup.volume_l"] == pytest.approx(0.3)
    assert sum(p["l"] for p in lq.s["patches"]) == pytest.approx(0.003)
    step(w, 10, True)
    obs = w.observables()
    assert obs["pump.dispensed_l"] > 0
    assert obs["pump.missed_l"] == pytest.approx(obs["pump.dispensed_l"])
    assert obs["pump.tank_l"] == obs["sink.volume_l"]


@pytest.mark.parametrize("home", [False, True])
def test_checkpoint_does_not_advance_periodic_mass_sample(home):
    from benchmark.objects.filter_jug import FilterJug

    m, d = model()
    # Filtering changes the amount every millisecond. The liquid field
    # samples this internal transfer on its normal ten-millisecond cadence.
    w = World(
        m,
        d,
        [
            dict(CUP, params={"volume_l": 0.2}),
            SINK,
            dict(name="switch", type="SpringReturnButton", bind=dict(joint="flow")),
            dict(
                name="filter",
                type=FilterJug.__name__,
                bind=dict(seated=["switch.pressed"]),
                params=dict(reservoir="cup", jug="sink"),
            ),
        ],
        FRAMES,
    )
    h = Apartment(dict(s01=w)) if home else w
    step(h, 3)
    saved = h.capture_state()

    def trace():
        result = []
        for _ in range(11):
            d.qfrc_applied[0] = 1.0
            step(h, 1)
            result.append((float(d.qvel[0]), float(m.body("cup").mass[0]), w.fields["liquid"].volume("cup")))
        return result

    first = trace()
    h.restore_state(saved)
    assert trace() == first


@pytest.mark.parametrize("legacy", [False, True])
def test_field_only_and_legacy_snapshots_reconstruct_vessel_mass(legacy):
    m, d = model()
    w = World(m, d, [CUP], FRAMES)
    liquid = w.fields["liquid"]
    w.command("cup", "fill", liters=0.1)
    saved = w.capture_state()
    w.command("cup", "drink", liters=0.04)
    assert m.body("cup").mass[0] == pytest.approx(0.16)
    if legacy:
        del saved["fields"]["liquid"]["mass_keys"]
        w.restore_state(saved)
    else:
        liquid.restore_state(saved["fields"]["liquid"])
    assert m.body("cup").mass[0] == pytest.approx(0.2)


def test_no_idle_opening_queries_and_no_local_catch_through_shelf():
    m = mujoco.MjModel.from_xml_string("""<mujoco><option timestep=".001" gravity="0 0 0"/><worldbody>
        <geom type="box" pos="0 0 .65" size=".2 .2 .01"/>
        <body name="cup" pos="0 0 .5"><freejoint/><geom size=".03"/></body>
        <body pos="1 1 .1"><joint name="flow" type="slide" range="0 1"/><geom size=".01"/></body>
        </worldbody></mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    w = World(m, d, [TAP, CUP], FRAMES, fields={"liquid": {"mass": False, "grid": False}})
    liquid = w.fields["liquid"]
    read = liquid._mouths["cup"]
    calls = []

    def counted():
        calls.append(w.k)
        return read()

    liquid._mouths["cup"] = counted
    step(w, 99)
    assert not calls
    step(w, 1, True)
    assert calls == [100]
    assert w.observables()["cup.volume_l"] == 0.0
    assert w.observables()["@liquid.spilled_l"] == pytest.approx(0.001)


def test_short_pulse_cools_for_the_remainder_of_the_period():
    m, d = model()
    w = World(m, d, [CUP], FRAMES)
    heat = w.fields["heat"]
    heat.add_node("heater", 22.0, 1.0)
    heat.link("heater", "building", 10.0)
    step(w, 10)
    heat.set_power("heater", 100.0)
    step(w, 10)
    heat.set_power("heater", 0.0)
    step(w, 30)
    assert heat.temp("heater") == pytest.approx(22.0 + 10.0 * (1.0 - math.exp(-0.1)) * math.exp(-0.3))


def test_sip_and_fill_are_atomic_on_invalid_types():
    m, d = model()
    w = World(m, d, [dict(CUP, params={"volume_l": 0.2})], FRAMES)
    before = w.fields["liquid"].capture_state()
    for verb in ("drink", "fill"):
        for bad in (True, "5", None):
            assert not w.command("cup", verb, liters=bad)["ok"]
    assert not w.command("cup", "fill", temp_c=False)["ok"]
    assert not w.command("cup", "fill", kind=[])["ok"]
    assert w.fields["liquid"].capture_state() == before


@pytest.mark.parametrize("soap", [False, True])
@pytest.mark.parametrize("barrier", [False, True])
def test_moving_cup_can_catch_a_jet_starting_inside_its_nozzle(soap, barrier):
    from benchmark.objects.bathroom.soap import S04HandSoap

    shelf = '<geom type="box" pos="0 0 .65" size=".2 .2 .01"/>' if barrier else ""
    m = mujoco.MjModel.from_xml_string(f"""<mujoco><option timestep=".001" gravity="0 0 0"/><worldbody>
        {shelf}
        <body name="cup" pos="0 0 .5"><freejoint/><geom size=".03"/></body>
        <body name="nozzle" pos="0 0 .72"><geom size=".004"/></body>
        <body pos="1 1 .1"><joint name="flow" type="slide" range="0 1"/><geom size=".01"/></body>
        <body pos="1 2 .1"><joint name="lock" type="slide" range="0 2"/><geom size=".01"/></body>
        </worldbody></mujoco>""")
    d = mujoco.MjData(m)
    d.joint("lock").qpos[0] = 2.0
    mujoco.mj_forward(m, d)
    pump = (
        dict(name="pump", type=S04HandSoap.__name__, bind=dict(press="flow", twist="lock", outlet="nozzle"))
        if soap
        else dict(name="pump", type="DosePump", bind=dict(pump="flow", outlet="nozzle"))
    )
    w = World(m, d, [CUP, pump], FRAMES, fields={"liquid": dict(grid=False)})
    step(w, 4, True)
    amount = w.observables()["pump.dispensed_l"]
    assert amount > 0.0
    assert w.observables()["cup.volume_l"] == pytest.approx(0.0 if barrier else amount)
    if barrier:
        assert w.fields["liquid"].s["patches"][0]["z"] == pytest.approx(0.66)
