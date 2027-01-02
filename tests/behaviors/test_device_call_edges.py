"""Every press seen by the shared line has one receiver edge and one tone per active call."""

import mujoco
import pytest

from benchmark.home.adapter import Apartment
from robocare.behaviors import World


@pytest.mark.parametrize("household", [False, True])
def test_subcycle_call_cancel_and_repeat_across_restore(household):
    m = mujoco.MjModel.from_xml_string("""<mujoco><option timestep=".001"/><worldbody>
    <body><joint name="a" type="slide" range="0 .01"/><geom size=".01"/></body>
    <body pos="1 0 0"><joint name="b" type="slide" range="0 .01"/><geom size=".01"/></body>
    </worldbody></mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    w = World(
        m,
        d,
        [
            dict(name="key", type="SpringReturnButton", bind=dict(joint="a")),
            dict(name="reset", type="SpringReturnButton", bind=dict(joint="b")),
            dict(
                name="line",
                type="CallSystem",
                bind=dict(call={"panel": "key.pressed"}, cancel={"hall": "reset.pressed"}, indicators=["led"]),
            ),
        ],
    )
    sim = Apartment(dict(s01=w)) if household else w

    def tick(n):
        for _ in range(n):
            d.time += 0.001
            sim.step()

    def pulse(joint):
        d.joint(joint).qpos[0] = 0.009
        tick(2)
        d.joint(joint).qpos[0] = 0.0
        tick(2)

    tick(10)
    pulse("a")
    saved = sim.capture_state()
    for _ in range(2):
        pulse("a")
        pulse("b")
        tick(10)
        obs = sim.observables()
        assert obs["line.press_count"] == obs["key.press_count"] == 2
        assert obs["line.call_count"] == obs["line.cancel_count"] == 1
        assert [row[1] for row in obs["line.log"]] == ["call", "repeat", "cancel"]
        assert not obs["line.active"] and obs["@sound.count"] == 1
        sim.restore_state(saved)
