"""Sub-period key edges, ordinary repeats and receiver range share the existing sampling rate."""

from unittest.mock import patch

import mujoco
import pytest

from benchmark.home.adapter import Apartment
from robocare.behaviors import World
from robocare.behaviors.devices import RemoteControl


def fixture(home):
    m = mujoco.MjModel.from_xml_string("""<mujoco><option timestep=".001"/><worldbody>
    <body name="remote"><joint name="slide" type="slide" axis="1 0 0"/><geom size=".02"/></body>
    <body pos="0 1 0"><joint name="push" type="slide" range="0 .01"/><geom size=".01"/></body>
    </worldbody></mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    w = World(
        m,
        d,
        [
            dict(name="key", type="SpringReturnButton", bind=dict(joint="push")),
            dict(
                name="tx",
                type="RemoteControl",
                bind=dict(buttons={"vol_up": "key.pressed"}, emitter="remote"),
                params=dict(repeat_s=0.02),
            ),
            dict(name="rx", type="Television", bind=dict(receiver="world"), params=dict(start_on=True)),
        ],
    )
    return Apartment(dict(s01=w)) if home else w


def advance(sim, n, pressed=False):
    sim.data.joint("push").qpos[0] = 0.009 if pressed else 0.0
    mujoco.mj_forward(sim.model, sim.data)
    for _ in range(n):
        sim.data.time += 0.001
        sim.step()


@pytest.mark.parametrize("home", [False, True])
def test_short_press_replays_at_transmit_tick_only(home):
    sim = fixture(home)
    advance(sim, 10)
    tx, rx = sim.behaviors["tx"], sim.behaviors["rx"]
    advance(sim, 2, True)
    advance(sim, 7)
    assert tx.s["command_count"] == 0
    saved = sim.capture_state()
    for _ in range(2):
        advance(sim, 1)
        assert tx.s["command_count"] == 1 and tx.s["log"][0][0] == pytest.approx(0.02)
        assert rx.s["volume"] == 12
        advance(sim, 1)
        assert rx.s["volume"] == 13
        advance(sim, 10)
        assert rx.s["volume"] == 13
        sim.restore_state(saved)


@pytest.mark.parametrize("home", [False, True])
def test_range_gated_at_both_ends_and_repeat_cadence(home):
    sim = fixture(home)
    advance(sim, 10)
    tx, rx = sim.behaviors["tx"], sim.behaviors["rx"]
    advance(sim, 2, True)
    sim.data.joint("slide").qpos[0] = 8.1
    advance(sim, 8)
    sim.data.joint("slide").qpos[0] = 0.0
    advance(sim, 1)
    assert tx.s["command_count"] == 1 and rx.s["volume"] == 12
    advance(sim, 30, True)
    assert rx.s["volume"] == 14
    assert [r[0] for r in tx.s["log"]] == pytest.approx([0.02, 0.03, 0.05])
    advance(sim, 50)
    assert rx.s["volume"] == 14


def test_double_tap_and_quiet_period():
    sim = fixture(False)
    tx = sim.behaviors["tx"]
    advance(sim, 10)
    with patch.object(RemoteControl, "step", wraps=tx.step) as run:
        advance(sim, 500)
        assert run.call_count == 0
    advance(sim, 2, True)
    advance(sim, 2)
    advance(sim, 2, True)
    advance(sim, 5)
    assert tx.s["command_count"] == 2 and sim.behaviors["rx"].s["volume"] == 14


def test_legacy_snapshot_does_not_resend_historical_taps():
    sim = fixture(False)
    advance(sim, 10, True)
    advance(sim, 10)
    snapshot = sim.capture_state()
    snapshot["behaviors"]["tx"].pop("_sent", None)
    sim.restore_state(snapshot)
    advance(sim, 20)
    assert sim.behaviors["tx"].s["command_count"] == 1
