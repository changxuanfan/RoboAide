"""Press order and timer phase across sampling windows and checkpoints."""

import mujoco
import pytest

from benchmark.home.adapter import Apartment
from benchmark.objects.fridge import FridgeFreezer
from benchmark.objects.lounge.intercom import Intercom
from benchmark.objects.tv import S03Television
from benchmark.shared.keypad import KeypadDisplay
from robocare.behaviors import World


def room(home=False):
    xml = "".join(
        f'<body pos="{i} 0 0"><joint name="{k}" type="slide" range="0 1"/><geom size=".02"/></body>'
        for i, k in enumerate("abcd")
    )
    m = mujoco.MjModel.from_xml_string(
        f'<mujoco><option timestep=".001" gravity="0 0 0"/><worldbody>{xml}</worldbody></mujoco>'
    )
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    buttons = [dict(name=k, type="SpringReturnButton", bind=dict(joint=k)) for k in "abcd"]
    # Consumer before its producers. It must see only edges already sampled.
    rows = [
        dict(name="phone", type=KeypadDisplay.__name__, bind=dict(keys={"1": "a.press_count", "9": "b.press_count"})),
        *buttons,
        dict(name="lamp", type="Lamp", bind=dict(button="a.press_count"), params=dict(zones={"room": 125.0})),
        dict(name="radio", type="OnOffAppliance", bind=dict(button="a.press_count", at="world")),
        dict(
            name="meter",
            type="Display",
            bind=dict(power_button="a.press_count", trigger="b.press_count"),
            params=dict(measure_s=0.1),
        ),
        dict(
            name="tx",
            type="RemoteControl",
            bind=dict(buttons={"power": "a.pressed", "vol_up": "b.pressed", "menu": "c.pressed", "down": "d.pressed"}),
        ),
        dict(name="tv", type=S03Television.__name__),
        dict(
            name="bell",
            type=Intercom.__name__,
            bind=dict(talk="a.press_count", monitor="b.press_count", unlock="c.press_count"),
            params=dict(ring_s=0.0095),
        ),
        dict(
            name="fridge", type=FridgeFreezer.__name__, bind=dict(doors=["c"], drawers=["d"]), params=dict(alarm_s=0.25)
        ),
    ]
    w = World(m, d, rows)
    return Apartment({"s01": w}) if home else w


def advance(w, steps, keys=""):
    for _ in range(steps):
        for key in "abcd":
            w.data.joint(key).qpos[0] = 0.9 if key in keys else 0.0
        mujoco.mj_step(w.model, w.data)
        w.step()


def pulse(w, key):
    advance(w, 1, key)
    advance(w, 1)


@pytest.mark.parametrize("home", [False, True])
def test_first_sampling_window_and_order_across_restore(home):
    w = room(home)
    pulse(w, "b")
    pulse(w, "a")
    pulse(w, "b")
    snap = w.capture_state()
    for _ in range(2):
        advance(w, 4)
        obs = w.observables()
        assert obs["lamp.lit"] and obs["radio.running"]
        assert obs["tx.command_count"] == 3 and not obs["tv.on"]
        assert [s[1] for s in obs["tx.log"]] == ["vol_up", "power", "vol_up"]
        advance(w, 10)
        obs = w.observables()
        assert obs["phone.digits"] == "919"
        assert obs["tv.on"] and obs["tv.volume"] == 13
        w.restore_state(snap)


def test_queued_menu_commands_follow_the_active_overlay():
    w = room()
    for k in "acd":
        pulse(w, k)
    advance(w, 5)
    assert w.observables()["tv.menu_item"] == "Volume"
    assert w.observables()["tv.last_command"] == "down"


def test_display_keeps_power_parity_and_consumes_disabled_triggers():
    w = room()
    advance(w, 100)
    pulse(w, "a")
    pulse(w, "a")
    advance(w, 46)
    assert w.observables()["meter.on"]
    pulse(w, "a")
    advance(w, 48)
    assert not w.observables()["meter.on"]
    pulse(w, "b")
    advance(w, 48)
    pulse(w, "a")
    advance(w, 48)
    assert w.observables()["meter.on"] and not w.observables()["meter.measuring"]
    pulse(w, "b")
    advance(w, 155)
    assert w.observables()["meter.reading_count"] == 1


def test_expired_bell_cannot_release_latch():
    w = room()
    advance(w, 100)
    w.command("bell", "ring")
    advance(w, 9)
    advance(w, 1, "c")
    assert w.observables()["bell.state"] == "idle"
    assert not w.observables()["bell.unlocked"]


@pytest.mark.parametrize("home", [False, True])
def test_fridge_refresh_phase_is_preserved(home):
    w = room(home)
    advance(w, 100)
    advance(w, 40, "c")
    saved = w.capture_state()

    original = trace_at(w, 230)
    for target in (w, room(home)):
        target.restore_state(saved)
        assert trace_at(target, 230) == original


def trace_at(target, count):
    samples = []
    for _ in range(count):
        advance(target, 1, "c")
        s = target.behaviors["fridge"].s
        samples.append((s["unsealed_s"], s["fridge_c"], s["alarm"]))
    return samples, target.fields["sound"].events(kind="door_alarm")


def test_visual_branches_and_independent_sound_queries():
    w = room()
    advance(w, 100)
    off = w.capture_state()
    advance(w, 10, "a")
    on = w.capture_state()
    sound = w.fields["sound"]
    sound.events()[0]["pos"][0] = 99.0
    sound.observables()["events"][0]["pos"][1] = 99.0
    assert sound.events()[0]["pos"] == [0.0, 0.0, 0.0]
    w.restore_state(off)
    w.restore_state(on)
    assert w.timeline.at(w.data.time) == w.visual_state


def test_one_sound_outlives_a_repeating_alarm_during_a_long_wait():
    sound = room().fields["sound"]
    sound.emit("phone", "ring", time=0.0)
    sound.emit("intercom", "call", time=0.0, reminder=True)
    for t in range(1, 601):
        sound.emit("alarm", "beep", time=float(t))
        sound.step(float(t), 1.0)
    heard = sound.events(after_seq=0)
    assert [e["source"] for e in heard if e["source"] != "alarm"] == ["phone"]
    assert [e["t"] for e in heard if e["source"] == "alarm"] == [float(t) for t in range(570, 601)]
    sound.step(701.0, 1.0)
    assert {e["source"] for e in sound.events()} == {"alarm"}


def test_a_full_sound_buffer_drops_repeats_first():
    sound = room().fields["sound"]
    sound.emit("phone", "ring", time=0.0)
    for i in range(400):
        sound.emit("alarm", "beep", time=i * 0.01)
    heard = sound.events()
    assert len(heard) == 256 and heard[0]["source"] == "phone"
    assert [e["seq"] for e in heard] == sorted(e["seq"] for e in heard)
    assert heard[-1]["t"] == 3.99


def test_pending_edges_restore_into_fresh_backend():
    from types import SimpleNamespace

    from robocare.harness.backend import MujocoBackend

    def build():
        w = room(True)
        b = MujocoBackend("test", w.model, w.data, w, SimpleNamespace(set_robot_geoms=lambda _: None), None)
        b.attach_robot(SimpleNamespace(geoms=lambda: [], capture_state=lambda: {}, restore_state=lambda _: None))
        advance(w, 100)
        b.prepare_recovery()
        return b

    original, fresh = build(), build()
    pulse(original.sim, "b")
    pulse(original.sim, "a")
    fresh.restore(original.capture())
    pulse(fresh.sim, "b")
    advance(fresh.sim, 14)
    assert fresh.sim.observables()["phone.digits"] == "919"
    assert [entry[1] for entry in fresh.sim.observables()["tx.log"]] == ["vol_up", "power", "vol_up"]
    advance(original.sim, 16)
    assert original.sim.observables()["phone.digits"] == "91"


def test_volume_menu_stays_open_until_next_key():
    from types import SimpleNamespace

    phone = object.__new__(KeypadDisplay)
    phone.s = {}
    phone.p = {"offset_min": 0}
    phone.f = {"clock": SimpleNamespace(seconds=lambda: 13 * 3600)}
    phone.setup({})
    counts = {}

    def show(t, key=None):
        if key:
            counts[key] = counts.get(key, 0) + 1
        return phone.step({"keys": counts, "t": t}, 0.02)["text"]

    assert show(0, "up") == show(4) == show(600) == "Volume"
    assert phone.s["volume"] == 5 and phone.s["digits"] == ""
    assert show(601, "down") == "Clock"
    assert show(602, "up") == "Volume"
    assert show(603, "hangup") == "13:00"
    assert show(604, "down") == "Dial"
    assert show(605, "down") == "Volume"
    assert show(606, "vol_up") == "VOL 6"
    assert show(610) == "13:00"
    assert show(611, "sos") == "SOS key"
    assert show(615) == "13:00"
    assert show(616, "1") == "1"
    assert show(620) == "13:00"
