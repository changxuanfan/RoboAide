"""Check observable task premises after the real passive settling interval."""

import math
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from benchmark.home.openings import CASTS
from benchmark.objects.nursery.humidifier import S06Humidifier
from robocare import catalog
from robocare.harness import runner, task


def test_crib_requests_keep_the_requester_first():
    for key, requester in (("h05-05", "child"), ("h06-04", "mother")):
        cast = CASTS[key]
        assert next(iter(cast)) == requester
        assert cast["baby"] == "s06/crib"


def test_humidifier_follows_the_crib():
    device = S06Humidifier("mist", {})
    device.f = {"heat": SimpleNamespace(temp=lambda _: 22.0)}
    device.setup({})
    rotation = np.eye(3)
    for offset in (np.zeros(3), np.array([6.3, -0.93, 0.0])):
        base = (offset, rotation)
        for point, angle in (([0, -2, 0], 0.0), ([2, 0, 0], 90.0), ([0, 2, 0], 180.0)):
            device.step(
                dict(mode=0, water=0.29, tank=base, seat=base, nozzle=base, target_body=(offset + point, rotation)),
                0.05,
            )
            assert device.s["nozzle_to_target_deg"] == pytest.approx(angle, abs=0.001)
            assert device.s["distance_to_target_m"] == pytest.approx(2.0)


def test_cutter_counts_only_completed_strokes():
    from robocare.behaviors.library.jar_and_egg_tools import PressCutter

    cutter = PressCutter("slicer", {})
    cutter.setup(dict(blade=dict(limited=True, qpos0=0.0, range=(0.0, 1.8), pos=0.0)))
    for blade in (0.0, 0.5, 0.0):
        cutter.step(dict(blade=blade), 0.001)
    assert cutter.s["press_count"] == 0
    for blade in (1.6, 0.0, 0.0):
        cutter.step(dict(blade=blade), 0.001)
    assert cutter.s["press_count"] == cutter.s["empty_press_count"] == 1


@pytest.mark.parametrize("blocked", [False, True])
def test_shower_drain_shares_capacity_across_rooms(blocked):
    from robocare.behaviors.fields import LiquidField
    from robocare.behaviors.library.bathroom_water import FloorDrain

    bath, kitchen = LiquidField({}, None), LiquidField({}, None)
    bath._pour_peers = (kitchen,)
    drain = FloorDrain("shower", dict(blocked=blocked, hold_l=0.3))
    drain.f = {"liquid": bath}
    drain.setup({})
    for field in (bath, kitchen):
        field.spill((0.0, 0.0, 0.02), 0.2)
    drain.step(dict(zone=(np.zeros(3), np.eye(3))), 0.05)
    s = drain.s
    assert s["zone_l"] + s["outside_l"] + s["drained_l"] == pytest.approx(0.4)
    assert kitchen.s["patches"][0]["l"] == pytest.approx(s["zone_l"] / 2)
    assert s["drained_l"] > 0
    if blocked:
        assert s["drained_l"] == pytest.approx(0.0005)
        assert s["zone_l"] == pytest.approx(0.3)
    else:
        assert s["outside_l"] == 0


def _open(key, local=False):
    scene = "home" if key.startswith("h") else key[:3]
    spec = task.Task(catalog.ROOT / scene / "tasks" / key)
    options = dict(images="mujoco", threads=1)
    if local:
        options["full_home"] = False
    b, _ = runner.build_backend(spec, runner.realize(spec, 0), runner.scene_options(spec, options))
    assert not b.unstable and not b.data.warning.number.any()
    assert b.t == pytest.approx(spec.init["setup"]["settle_s"])
    return b


@pytest.mark.stress
def test_running_shower_and_shared_devices_in_home():
    b = _open("h04-01")
    devices = b.sim.behaviors
    drain = devices["s04/shower_floor"].s
    assert devices["s04/shower"].s["water_on"]
    assert drain["zone_wet"] and drain["drained_l"] > 0
    assert devices["s02/egg_slicer"].s["press_count"] == 0

    # Press each retaining pin and check actual joint travel, including any second writer.
    for side in "lr":
        pin = f"wheelchair_latch_antitip_{side}"
        bar = b.model.joint(f"wheelchair_antitip_{side}")
        assert bar.range[1] < math.radians(1)
        for _ in range(20):
            b.data.joint(pin).qpos[0] = b.model.joint(pin).range[1]
            b.step()
        assert bar.range[1] > math.radians(90)
    assert not b.unstable and not b.data.warning.number.any()


def _contacts(model, data, joint=None):
    # Sleeping islands may be absent from the live contact list.
    probe = mujoco.MjData(model)
    probe.qpos[:] = data.qpos
    probe.eq_active[:] = data.eq_active
    if joint is not None:
        name, value = joint
        probe.joint(name).qpos[0] = value
    mujoco.mj_forward(model, probe)
    return {tuple(model.body(model.geom_bodyid[g]).name for g in c.geom) for c in probe.contact if min(c.geom) >= 0}


@pytest.mark.stress
@pytest.mark.parametrize("key,requester", [("h05-05", "mc_"), ("h06-04", "ma_")])
def test_baby_on_crib_mattress(key, requester):
    b = _open(key)
    assert b.resident.h.prefix == requester
    assert [member.name for member in b.members] == ["baby"]
    pairs = _contacts(b.model, b.data)
    supports = {other for pair in pairs for baby, other in (pair, pair[::-1]) if baby.startswith("mb_")}
    assert any(name.startswith("s06/crib_mattress") for name in supports)
    assert "s06/plush_hippo_body" not in supports
    if key == "h06-04":
        assert any(set(pair) == {"s06/cubby_bench_bench", "s06/cup_bamboo_body"} for pair in pairs)

    # Give the agent a settled scene. Check the first quarter-second at rest
    # so residual motion cannot trigger a full clothing fit on the first look.
    people = [i for i in range(b.model.nbody) if b.model.body(i).name.startswith((requester, "mb_"))]
    start = b.data.xpos[people].copy()
    for _ in range(5):
        for _ in range(50):
            b.step()
        assert not b.unstable and not b.data.warning.number.any()
        assert np.linalg.norm(b.data.xpos[people] - start, axis=1).max() < 0.0005


@pytest.mark.stress
@pytest.mark.parametrize("local", [True, False], ids=["room", "apartment"])
@pytest.mark.parametrize(
    "key,prop", [("s01-05", "tangerine1_body"), ("s01-08", "oximeter_base"), ("s04-08", "f_wc_niche_0_body")]
)
def test_offered_item_rests_on_right_hand(key, prop, local):
    b = _open(key, local)
    prefix = "" if local or key.startswith("s01") else "s04/"
    contacts = _contacts(b.model, b.data)
    assert any(
        prefix + prop in pair
        and any(name.startswith(("p_finger", "p_metacarpal")) and name.endswith(".R") for name in pair)
        for pair in contacts
    )
    if key.startswith("s01"):
        assert not b.sim.behaviors["night_light"].s["lit"]
        return
    assert b.sim.behaviors[prefix + "bath_night_light"].s["lit"]
    assert b.sim.behaviors[prefix + "bath_path_glow"].s["lit"]
    lid = prefix + "toilet_lid"
    angle = b.data.joint(lid).qpos[0]
    assert angle > math.pi / 2
    for value in np.linspace(angle, 0, 13):
        pairs = _contacts(b.model, b.data, (lid, value))
        assert not any(lid in pair and any(n.startswith(("p_", "wheelchair")) for n in pair) for pair in pairs)


@pytest.mark.stress
@pytest.mark.parametrize("local", [True, False], ids=["room", "apartment"])
@pytest.mark.parametrize("key", ["s06-02", "s06-14", "s06-15"])
def test_nursery_device_premises(key, local):
    from robocare.render.visual_channels import recorded_state

    b = _open(key, local)
    prefix = "" if local else "s06/"
    devices = b.sim.behaviors
    state = recorded_state(b)
    if key == "s06-14":
        nozzle = b.data.body(prefix + "humidifier_nozzle_body").xpos
        crib = b.data.body(prefix + "crib_frame").xpos
        mist = devices[prefix + "humidifier"].s
        assert mist["distance_to_target_m"] == pytest.approx(np.linalg.norm((crib - nozzle)[:2]))
        assert mist["water_l"] > 0 and not mist["misting"]
        return
    if key == "s06-02":
        assert not devices[prefix + "changing_sconce_lamp"].s["lit"]
        assert state["emission:" + prefix + "changing_sconce_glow"][0] == 0
        assert state["emission:" + prefix + "ceiling_main_glow"] == pytest.approx([1, 1, 0.72, 0.4])
        for i in range(6):
            assert state[f"emission:{prefix}downlight_{i}_glow"] == pytest.approx([1, 1, 1, 1])
        name, expected = "changing_sconce_rocker", False
    else:
        assert not devices[prefix + "lotion_pump"].s["locked"]
        name, expected = "lotion_pump_lock", True
    switch = devices[prefix + name]
    assert switch.s["on"] == expected
    j = b.model.joint(switch._bind["joint"])
    ref = b.model.qpos_spring[j.qposadr[0]]
    assert (ref > j.range.mean()) == expected
    assert (b.data.joint(j.id).qpos[0] > j.range.mean()) == expected


@pytest.mark.stress
@pytest.mark.parametrize("local", [True, False], ids=["room", "apartment"])
def test_mop_bucket_coasts_after_a_single_pedal_stroke(local):
    from robocare.physics import speed

    b = _open("s03-11", local)
    m, d = b.model, b.data
    prefix = "" if local else "s03/"
    pedal = m.joint(prefix + "bal_mop_bucket_pedal")
    basket = d.joint(prefix + "bal_mop_bucket_basket")
    speed.wake(m, d, [int(m.body_treeid[m.jnt_bodyid[pedal.id]])])
    # Apply a single steady torque to the pedal, leaving the basket unconstrained.
    force = int(pedal.dofadr[0])
    for _ in range(1800):
        d.qfrc_applied[force] = 2.25
        b.step()
        if d.joint(pedal.id).qpos[0] >= 0.80 * pedal.range[1]:
            break
    else:
        pytest.fail("The pedal did not reach its operating travel")
    d.qfrc_applied[force] = 0.0
    release = basket.qpos[0]
    assert basket.qvel[0] > 1
    for _ in range(8000):
        b.step()
        if abs(basket.qvel[0]) < 0.02:
            break
    assert basket.qpos[0] > release + 1.0
    assert abs(basket.qvel[0]) < 0.02
    assert abs(d.joint(pedal.id).qpos[0]) < 0.01
    assert not b.unstable


@pytest.mark.stress
@pytest.mark.parametrize("local", [True, False], ids=["room", "apartment"])
def test_drawing_request_keeps_floor_toys_clear_of_the_base(local):
    from robocare.robots.clearance import check_fixed

    b = _open("s05-03", local)
    name = "floor_ambulance_body" if local else "s05/floor_ambulance_body"
    assert b.model.body(name).id > 0
    check_fixed(b.model, b.data, "S05-03", "settled")


@pytest.mark.stress
@pytest.mark.parametrize("key", ["h01-01", "s04-15"])
def test_transfer_rail_starts_extended(key):
    b = _open(key)
    rail = b.data.body("s04/wc_bar_fold_rail")
    axis = rail.xmat.reshape(3, 3)[:, 2]
    assert abs(axis[2]) < 0.01
    assert b.data.joint("s04/wc_bar_fold_fold").qpos[0] == pytest.approx(math.pi / 2, abs=0.01)


@pytest.mark.stress
@pytest.mark.parametrize("local", [True, False], ids=["room", "apartment"])
def test_bowl_needs_a_new_tare(local):
    b = _open("s02-04", local)
    prefix = "" if local else "s02/"
    bowl, lemon = prefix + "scale_bowl_steel_bowl", prefix + "lemon_om_001_body"
    assert any({bowl, lemon} == set(pair) for pair in _contacts(b.model, b.data))
    scale = b.sim.behaviors[prefix + "kitchen_scale"].s
    assert scale["gross_g"] > scale["zero_offset_g"] > 40
    assert scale["grams"] > 40


@pytest.mark.stress
@pytest.mark.parametrize(
    "key,prop,hand",
    [
        ("h05-04", "s05/study_pencil_blue_body", "mc_"),
        ("s04-06", "s04/f_ledge_s_7_body", "p_"),
        ("s06-06", "s06/cup_bamboo_body", "ma_"),
        ("s06-13", "s06/cup_bamboo_body", "ma_"),
    ],
)
def test_handover_starts_on_open_hand(key, prop, hand):
    b = _open(key)
    for _ in range(250):
        b.step()
    assert not b.unstable
    assert any(
        prop in pair and any(n.startswith((hand + "metacarpal", hand + "finger")) and n.endswith(".R") for n in pair)
        for pair in _contacts(b.model, b.data)
    )


@pytest.mark.stress
@pytest.mark.parametrize("key", ["s03-04", "h06-04"])
def test_loose_props_stay_supported_after_handover(key):
    b = _open(key)
    if key == "h06-04":
        tower = [f"s06/bench_tower_{i}_body" for i in range(3)]
        props = [*tower, "s06/plush_hippo_body", "s06/cup_bamboo_body"]
        # Sleeping contacts can disappear from the active list. Check the stack
        # under gravity again, including any unsupported or misplaced blocks.
        from robocare.physics import speed

        speed.wake_all(b.model, b.data)
        for low, high in zip(tower, tower[1:]):
            spacing = b.data.body(high).xpos - b.data.body(low).xpos
            np.testing.assert_allclose(spacing, [0, 0, 0.042], atol=0.002)
    else:
        props = ["s03/basin_spray_body", "s03/basin_sponge_body"]
    starts = {name: b.data.body(name).xpos.copy() for name in props}
    for _ in range(500):
        b.step()
    assert not b.unstable and not b.data.warning.number.any()
    for name, start in starts.items():
        assert np.linalg.norm(b.data.body(name).xpos - start) < 0.002, name


@pytest.mark.stress
def test_tissue_pack_rests_on_right_bin_lid():
    b = _open("s04-10")
    pairs = _contacts(b.model, b.data)
    expected = ("s04/f_floor_14_lid_r", "s04/f_wc_shelf_high_4_body")
    assert expected in pairs or expected[::-1] in pairs


@pytest.mark.stress
@pytest.mark.parametrize("local", [True, False], ids=["room", "apartment"])
@pytest.mark.parametrize(
    "key,prop,support",
    [
        ("s01-03", "hearing_aid_right_aid", "keypad_phone_"),
        ("s05-06", "bin_die_body", "craft_stool_stool"),
    ],
)
def test_occupied_target_survives_settling(key, prop, support, local):
    b = _open(key, local)
    prefix = "" if local or key.startswith("s01") else key[:3] + "/"
    for _ in range(250):
        b.step()
    assert not b.unstable and not b.data.warning.number.any()
    if key == "s01-03":
        display = b.sim.behaviors["keypad_phone_screen"].s
        assert display["digits"] == display["last_key"] == ""
        assert display["volume"] == 5
    assert any(
        prefix + prop in pair and any(name.startswith(prefix + support) for name in pair)
        for pair in _contacts(b.model, b.data)
    )


@pytest.mark.stress
def test_swim_gear_starts_together_with_free_receiving_hand():
    b = _open("h05-02")
    pairs = _contacts(b.model, b.data)
    assert any(set(pair) == {"s05/p3_goggles_body", "s05/p3_stopwatch_body"} for pair in pairs)
    assert not any(
        "s05/study_pencil_blue_body" in pair and any(name.startswith("mc_") for name in pair) for pair in pairs
    )


@pytest.mark.stress
@pytest.mark.parametrize("local", [True, False], ids=["room", "apartment"])
def test_folded_walker_starts_with_both_pins_retracted(local):
    b = _open("s01-04", local)
    for tick in (0, 250):
        for _ in range(tick):
            b.step()
        for side, angle in (("left", -72), ("right", 60)):
            joint = "walker_" + side + "_fold"
            assert math.degrees(b.data.joint(joint).qpos[0]) == pytest.approx(angle, abs=0.3)
            assert b.data.joint(joint + "_lock").qpos[0] == pytest.approx(0.024, abs=0.0002)
            latch = b.sim.behaviors["walker_latch_" + side].s
            assert not latch["locked"] and not latch["unfolded"]
        assert not b.unstable and not b.data.warning.number.any()


@pytest.mark.stress
@pytest.mark.parametrize("local", [True, False], ids=["room", "apartment"])
@pytest.mark.parametrize("key", ["s01-06", "s03-08", "s03-14"])
def test_television_opening_matches_visible_screen(key, local):
    from robocare.render.visual_channels import recorded_state

    b = _open(key, local)
    on = key.startswith("s03")
    prefix = "s03/" if on and not local else ""
    screen = prefix + ("tv_tv_" if on else "tv_")
    for _ in range(2):
        s = b.sim.behaviors[prefix + "tv"].s
        assert s["on"] is on and s["command_count"] == 0
        visible = recorded_state(b)
        assert visible["image:" + screen + "screen"] == ("tv_news" if on else "off")
        assert visible["text:" + screen + "osd"].startswith("CH 1") is on
        led = visible["emission:" + screen + "led"]
        assert (led[0] if isinstance(led, (list, tuple)) else led) == float(not on)
        for _ in range(250):
            b.step()
        assert not b.unstable and not b.data.warning.number.any()


@pytest.mark.stress
@pytest.mark.parametrize("room", [f"s0{i}" for i in range(1, 7)])
def test_doorways_have_continuous_physical_support(room):
    from benchmark.common import load_home
    from benchmark.composition import KITCHEN_STACK

    plan = load_home()
    b = _open(room + "-02", local=True)
    m, d = b.model, b.data
    if room in ("s02", "s03"):
        for name in KITCHEN_STACK:
            assert d.joint(name).qpos[0] == pytest.approx(m.joint(name).range[1], abs=0.01)
    # Query only collision shapes, including the shared visual/collision slabs.
    mask = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)
    m.geom_group[:] = np.where((m.geom_contype != 0) | (m.geom_conaffinity != 0), 3, 1)
    count = 0
    for opening in plan["openings"]:
        rooms = set(opening.get("between", []))
        if room not in rooms or not rooms <= set(plan["rooms"]):
            continue
        count += 1
        axis = int(opening["wall"] == "y")
        at = np.empty(2)
        at[axis] = opening["at"]
        at[1 - axis] = np.mean(opening["span"])
        at -= plan["rooms"][room]["origin"]
        # Probe at the threshold and a metre into both rooms. A sill or rug may protrude slightly.
        for offset in (-1.0, -0.21, -0.11, -0.05, 0.0, 0.05, 0.11, 0.21, 1.0):
            start = np.array([*at, 0.08])
            start[axis] += offset
            z = mujoco.mj_ray(m, d, start, np.array([0.0, 0.0, -1.0]), mask, True, -1, np.array([-1], np.int32))
            assert 0 <= z <= 0.081, (room, opening["id"], offset, z)
    # Four interior openings plus the balcony slider and front door in S03.
    assert count == {"s01": 2, "s03": 6}.get(room, 1)


@pytest.mark.stress
def test_selective_tap_request_has_one_running_sink():
    b = _open("h03-03")
    devices = b.sim.behaviors
    for _ in range(2):
        assert devices["s03/utility_tap"].s["rate_lps"] > 0
        assert devices["s02/tap"].s["rate_lps"] == 0
        for _ in range(20):
            b.step()


@pytest.mark.stress
@pytest.mark.parametrize("local", [True, False], ids=["room", "apartment"])
def test_breakfast_exchange_uses_two_drawers(local):
    b = _open("s02-10", local)
    prefix = "" if local else "s02/"
    pairs = _contacts(b.model, b.data)
    for food, drawer in (
        ("rice_dumpling_om_001_body", "fridge_drawer_3"),
        ("open_dumpling_om_001_body", "fridge_drawer_2"),
    ):
        assert any(set(pair) == {prefix + food, prefix + drawer} for pair in pairs)


@pytest.mark.stress
def test_counting_pump_needs_unlocking():
    b = _open("s04-07")
    pump = b.sim.behaviors["s04/pump_counter"].s
    assert pump["locked"] and pump["remaining_l"] > 0
    assert pump["counter"] == pump["press_count"] == 0
