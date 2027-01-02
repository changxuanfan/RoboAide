"""Device regressions at clock boundaries and after brief input changes."""

from types import SimpleNamespace

import mujoco
import pytest

from benchmark.home.practice import INTERCOM, PENDANT, ROUTES, SERVICE, PracticeReceiver
from benchmark.objects.appliances import InductionHob
from robocare.behaviors import World
from robocare.behaviors.devices.appliances import Heater
from robocare.behaviors.fields import HeatField
from robocare.behaviors.library.laundry_and_plants import FrontWasher


def _washer_world():
    names = ("power", "start", "temp", "spin", "dial", "door", "bolt", "drawer", "drum", "supply")
    bodies = "".join(
        f'<body pos="{i} 0 1"><joint name="{key}" type="slide" range="0 1"/><geom type="sphere" size=".1"/></body>'
        for i, key in enumerate(names)
    )
    model = mujoco.MjModel.from_xml_string(
        f'<mujoco><option timestep=".001"/><worldbody><site name="mark"/>{bodies}</worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rows = [dict(type="SpringReturnButton", name=k, bind=dict(joint=k)) for k in names[:4]]
    rows.append(dict(type="DetentIndex", name="dial", bind=dict(joint="dial")))
    ports = {k + "_btn": k + ".press_count" for k in names[:4]}
    ports.update(
        program="dial.index",
        door="door",
        bolt="bolt",
        drawer="drawer",
        drum="drum",
        drum_pos="drum",
        supply="supply",
        drain_out="mark",
        drawer_mouth="mark",
        bolt_spring="bolt",
        motor="drum",
    )
    rows.append(dict(type=FrontWasher.__name__, name="washer", bind=ports, params=dict(boxes={"main": "main"})))
    world = World(model, data, rows)
    liquid = world.fields["liquid"]
    liquid.add_container("main", 0.4, 0.04, 0.1, 0.08, kind="detergent")
    return world, data


@pytest.mark.parametrize("start,power,running", [(22, 32, False), (32, 42, False), (32, 22, True)])
def test_washer_input_order_and_closed_supply(start, power, running):
    world, data = _washer_world()
    liquid = world.fields["liquid"]
    for k in range(1, 101):
        data.time = 0.001 * k
        data.joint("start").qpos[0] = start <= k < start + 7
        data.joint("power").qpos[0] = power <= k < power + 7
        data.joint("bolt").qpos[0] = k > 70
        world.step()
    state = world.behaviors["washer"].s
    assert state["on"] and state["running"] == running
    assert state["filled_l"] == state["detergent_ml"] == 0.0
    assert liquid.volume("main") == pytest.approx(0.08)


@pytest.mark.parametrize("state", [dict(indexing=True), dict(_rel_t=0.5)])
def test_washer_resumes_while_the_door_is_unlocking(state):
    washer = _washer_world()[0].behaviors["washer"]
    washer.s.update(on=True, running=True, paused=True, **state)
    washer._start_pause(1.0, door_closed=True)
    assert washer.s["_want_lock"] and not washer.s["paused"]
    assert not washer.s["indexing"] and washer.s["_rel_t"] < 0


@pytest.mark.parametrize("supply", [0.0, 1.0])
def test_washer_full_cycle_or_dry_inlet(supply):
    world, _ = _washer_world()
    washer = world.behaviors["washer"]
    washer.p["speed"] = 100
    inputs = dict(
        door=0,
        bolt=1,
        drawer=0,
        supply=supply,
        drum=0,
        drum_pos=0,
        program=0,
        drain_out=((0, 0, 0), None),
        drawer_mouth=((0, 0, 0), None),
    )
    phases = set()
    for tick in range(2400):
        inputs.update(t=tick * 0.05, power_btn=int(tick >= 1), start_btn=int(tick >= 2))
        washer.step(inputs, 0.05)
        phases.add(washer.s["phase"])
        if washer.s["phase"] in ("done", "error"):
            break

    state = washer.s
    assert not state["running"]
    if supply:
        assert {"heat", "wash", "rinse", "drain", "spin", "done"} <= phases
        assert state["cycle_count"] == 1 and not state["error"]
        assert state["water_l"] == 0
        assert state["drained_l"] == pytest.approx(state["filled_l"] + 0.08)
    else:
        assert state["error"] == "E1"
        assert state["filled_l"] == state["drained_l"] == 0
        assert world.fields["liquid"].volume("main") == pytest.approx(0.08)


def test_induction_targets_the_detected_base_only():
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="pan"><freejoint/><geom size=".1" mass="1"/></body></worldbody></mujoco>'
    )
    field = HeatField({}, SimpleNamespace(model=model, data=mujoco.MjData(model)))
    hob = InductionHob("hob", dict(magnetic=["pan"]))
    hob._bind = {"pans": ["pan"]}
    hob.f = {"heat": field}
    hob.setup({})
    field.add_node("nearby", 22.0, 500.0)
    field.s["pos"]["nearby"] = (0.0, 0.0, 0.0)
    heater = Heater("zone", dict(index=0, watts=2000.0))
    heater._bind = dict(surface="plate", switch="hob.active", target="hob.pan")
    heater.f = {"heat": field}
    heater.setup({})
    inputs = dict(surface=((0.0, 0.0, 0.0), None), switch=[True], target=["pan"])
    heater.step(inputs, 0.05)
    assert field._share(field.s["surf"]["zone"]) == {"pan": 2000.0}
    field.step(0.1, 0.1)
    assert field.temp("pan") > 22.0 and field.temp("nearby") == 22.0
    heater.step(dict(inputs, switch=[False], target=[""]), 0.05)
    assert not field._share(field.s["surf"]["zone"])


@pytest.mark.parametrize("service", list(SERVICE))
@pytest.mark.parametrize("delay", [4, 6, 31])
def test_real_reminders_survive_the_public_sound_window(service, delay):
    profile = SERVICE[service]
    routes = ROUTES[profile]
    receiver = PracticeReceiver("test", dict(reservation=profile))
    sounds = []

    def emit(source, kind, time, loudness_db, reminder=False):
        assert source == INTERCOM
        sounds.append(dict(source=source, kind=kind, t=time, loudness_db=loudness_db))

    receiver.f = {"sound": SimpleNamespace(emit=emit)}
    receiver._bind = dict(call=dict.fromkeys(routes), cancel=dict.fromkeys(routes.values()), pendant=PENDANT)
    receiver._lights = lambda active: None
    receiver.setup({})
    receiver.reserve(service)
    receiver.arm(service)
    source = next(iter(routes))

    def tick(t, pressed=False, count=0):
        receiver.step(
            dict(
                t=t,
                call={k: pressed and k == source for k in routes},
                cancel=dict.fromkeys(routes.values(), False),
                call_edges={k: count if k == source else 0 for k in routes},
                cancel_edges=dict.fromkeys(routes.values(), 0),
                pendant=([0, 5.5, 0.7],),
            ),
            0.001,
        )

    tick(0.0)
    if delay < 30:
        receiver.previous(1, [0.0], 0.0, sounds.copy())
        sounds.clear()
    for t in range(5, delay, 5):
        tick(t)
    if delay > 30:
        receiver.previous(1, [30.0], 0.0, [sounds[-1]])
        sounds.clear()
    tick(delay, True, 1)
    receiver.previous(2, [r["t"] for r in sounds], 0.0, sounds.copy())
    tick(delay + 0.001, count=1)
    assert not receiver.s["interrupted"] and receiver.s["pending"] == source
