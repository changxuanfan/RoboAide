"""Floors and room exits of dropped objects (tests/stress/room.exit_verdict, common.add_catch_ground).

Without these rules s02 gave hundreds of drop findings 24-44 m below the room reported as left_support (info): a room built alone has
only its own floor slab, so objects that left through the kitchen opening or off the exterior window sill fell forever.  A synthetic room: a
4 x 4 m floor slab (top z 0, 0.1 m thick), an east wall at x 4.0-4.1 with a door gap (y 1-2, from the floor) and a window gap
(y 3-3.5, z 1-2), the harness's catch ground 2 mm under the floor.
over_railing: BALCONY is the S03 balcony edge as built (collision boxes from the s03 build: floor, railing
panel shell_railing_panel_c_165 x 4.60-4.72 top 1.10, soffit shell_soffit_balcony_c_120 x 0.5-4.9 z 2.75-2.87, ground plinth at
-0.1; the railing top bar and pickets are look-only), with the two crossings over the rail seen in drop runs (s03 r47 fill_toy_0, r59
notebook_hardcover): info, not a window. The same edge with a look-only glass pane in the gap, and a real window asset under a
wide ceiling, stay windows (severe).
    PYTHONPATH=. .venv/bin/python tests/stress/test_floor_exit.py        (PASS / FAIL lines, exit 1 on a failure)
"""
import os
import sys

sys.path.insert(0, os.getcwd())
import mujoco
import numpy as np

from tests.stress.common import CATCH_NAME, add_catch_ground
from tests.stress.room import (
    exit_verdict,
    floor_geoms,
    open_side_under_roof,
    overhead_block,
    overhead_head,
    release_height,
    supports_inside,
)

XML = """<mujoco><worldbody>
  <geom name="slab" type="box" pos="2 2 -0.05" size="2.1 2.1 0.05"/>
  <geom name="wall_s" type="box" pos="4.05 0.5 1.25" size="0.05 0.5 1.25"/>
  <geom name="wall_m" type="box" pos="4.05 2.5 1.25" size="0.05 0.5 1.25"/>
  <geom name="wall_n" type="box" pos="4.05 3.75 1.25" size="0.05 0.25 1.25"/>
  <geom name="wall_under_window" type="box" pos="4.05 3.25 0.5" size="0.05 0.25 0.5"/>
  <geom name="wall_over_window" type="box" pos="4.05 3.25 2.25" size="0.05 0.25 0.25"/>
  <geom name="wall_over_door" type="box" pos="4.05 1.5 2.25" size="0.05 0.5 0.25"/>
  <geom name="porch" type="box" pos="5 -1 -0.05" size="0.8 0.6 0.05"/>
  <geom name="ceiling" type="box" pos="2 2 2.55" size="2.1 2.1 0.05"/>
  <geom name="worktop" type="box" pos="1 2 0.88" size="0.3 2 0.02"/>
  <geom name="look_wall_east_far" type="box" pos="4.6 0.5 1.25" size="0.05 0.5 1.25" contype="0" conaffinity="0"/>
  <body name="obj" pos="2 2 1"><freejoint/><geom type="box" size=".03 .03 .03" mass=".1"/></body>
</worldbody></mujoco>"""


def _room():
    spec = add_catch_ground(mujoco.MjSpec.from_string(XML))
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d, floor_geoms(m, d), m.body("obj").id


def _v(traj):
    m, d, F, root = _room()
    traj = [np.array(p, float) for p in traj]
    return exit_verdict(m, d, F, root, traj[0], traj)


def test_catch_ground_added_once_and_not_a_room_floor():
    m, d, F, _ = _room()
    g = m.geom(CATCH_NAME).id
    assert abs(float(d.geom_xpos[g][2]) + 0.002) < 1e-9
    assert g in F and not F[g][5], F[g]
    spec = add_catch_ground(add_catch_ground(mujoco.MjSpec.from_string(XML)))
    assert sum(1 for x in spec.worldbody.geoms if x.type == mujoco.mjtGeom.mjGEOM_PLANE) == 1


def test_stays_in_the_room():
    assert _v([[2, 2, 1], [2.5, 2, 0.5], [3, 2, 0.03]]) is None


def test_ends_under_the_floor_is_fell_through_floor():
    r = _v([[2, 2, 1], [2, 2, 0.03], [2, 2, -0.3]])
    assert r["kind"] == "fell_through_floor" and r["severity"] == "severe" and r["floor"] == "slab" and r["under_mm"] > 250, r


def test_ends_inside_the_slab_is_fell_through_floor():
    r = _v([[2, 2, 1], [2, 2, 0.03], [2, 2, -0.07]])
    assert r["kind"] == "fell_through_floor" and r["under_mm"] > 50, r


def test_rests_on_the_floor_is_not_under_it():
    assert _v([[2, 2, 1], [2, 2, -0.02]]) is None                   # 20 mm into the floor: sunk is another rule


def test_on_a_worktop_under_the_ceiling_is_nothing():
    m, d, F, _ = _room()
    assert m.geom("ceiling").id not in F and m.geom("worktop").id not in F
    assert _v([[1, 2, 1.4], [1, 2, 0.92]]) is None                  # on the worktop: the ceiling above is no floor


def test_out_through_the_door_is_left_room_info():
    r = _v([[3.5, 1.5, 0.5], [3.9, 1.5, 0.05], [4.3, 1.5, 0.03], [5.0, 1.5, 0.03]])
    assert r["kind"] == "left_room" and r["severity"] == "info", r


def test_out_through_the_window_gap_is_severe():
    r = _v([[3.5, 3.25, 1.6], [3.95, 3.25, 1.5], [4.3, 3.25, 1.3], [5.0, 3.25, 0.03]])
    assert r["kind"] == "through_window" and r["severity"] == "severe", r


def test_out_through_the_wall_is_through_wall():
    r = _v([[3.5, 0.5, 0.6], [3.95, 0.5, 0.5], [4.3, 0.5, 0.4], [5.0, 0.5, 0.03]])
    assert r["kind"] == "through_wall" and r["severity"] == "severe" and r["wall"] == "wall_s", r


def test_off_the_door_from_high_up_is_still_left_room():
    r = _v([[3.5, 1.5, 1.6], [3.95, 1.5, 1.4], [4.3, 1.5, 1.1], [5.0, 1.5, 0.03]])   # through the door gap 1.2 m up: the gap starts at the floor
    assert r["kind"] == "left_room", r


def test_over_the_wall_top_without_ceiling_is_info():
    r = _v([[3.5, 0.5, 2.6], [3.95, 0.5, 2.7], [4.3, 0.5, 2.7], [5.0, 0.5, 0.03]])    # over wall_s (top 2.5) and the ceiling slab
    assert r["kind"] == "over_wall_top" and r["severity"] == "info", r


def test_ending_against_the_wall_just_past_the_floor_edge_is_inside():
    assert _v([[2, 3.9, 0.5], [2, 4.15, 0.03]]) is None


def test_released_outside_is_dropped_outside_room():
    r = _v([[4.3, 0.5, 0.9], [4.5, 0.5, 0.03]])
    assert r["kind"] == "dropped_outside_room" and r["severity"] == "info", r


def test_supports_outside_the_floors_are_dropped_porch_kept():
    m, d, F, _ = _room()
    sup = [("worktop", 1.0, 2.0, 0.9), ("ext_sill", 4.25, 3.25, 0.9), ("porch_bench", 5.2, -1.0, 0.45), ("far", 9.0, 9.0, 0.5)]
    kept, out = supports_inside(sup, F)
    assert [s[0] for s in kept] == ["worktop", "porch_bench"] and [s[0] for s in out] == ["ext_sill", "far"], (kept, out)


def test_catch_ground_does_not_make_everything_inside():
    m, d, F, _ = _room()
    kept, out = supports_inside([("x", 20.0, 20.0, 0.5)], F)
    assert not kept and out


def test_release_above_the_ceiling_is_blocked_worktop_drop_is_not():
    m, d, F, _ = _room()
    assert overhead_block(m, d, 1.0, 2.0, 0.9, 1.5) is None                   # 2.45 m: under the 2.5 m ceiling
    assert overhead_block(m, d, 2.0, 2.0, 1.5, 1.5) == "ceiling"              # a 1.5 m high support dropped on from 1.5 m
    assert overhead_block(m, d, 4.05, 3.25, 1.0, 1.5) == "wall_over_window"   # the sill of the window gap, under its wall head


def test_release_is_lowered_under_a_head_not_skipped():
    """Release height = min(requested, headroom - object height - 20 mm); skip only under 0.1 m of headroom."""
    m, d, F, _ = _room()
    name, hz = overhead_head(m, d, 2.0, 2.0, 1.5, 3.0)
    assert name == "ceiling" and abs(hz - 2.5) < 1e-3, (name, hz)
    assert overhead_head(m, d, 1.0, 2.0, 0.9, 1.0) is None                  # nothing high within reach
    assert release_height(1.5, None, 0.1) == 1.5                             # open above: as requested
    assert release_height(1.0, 2.5 - 0.9, 0.1) == 1.0                        # fits: as requested
    assert abs(release_height(1.5, hz - 1.5, 0.1) - (1.0 - 0.1 - 0.02)) < 1e-3   # 1.5 m support under a 2.5 m ceiling: 0.88 m
    hw = overhead_head(m, d, 4.05, 3.25, 1.0, 3.0)
    assert hw and hw[0] == "wall_over_window"
    h = release_height(1.5, hw[1] - 1.0, 0.2)
    assert h is not None and 0.0 <= h < 1.5 and 1.0 + h + 0.2 <= hw[1] - 0.02 + 1e-9, (hw, h)   # the top stays 20 mm under the head
    assert release_height(1.5, 0.09, 0.01) is None                           # under 0.1 m of headroom: skipped
    assert release_height(1.5, 0.15, 0.2) is None                            # the object itself does not fit under the head


def test_look_only_geoms_are_not_walls():
    m, d, F, _ = _room()
    r = _v([[4.3, 0.2, 2.6], [4.5, 0.2, 2.0], [5.0, 0.2, 0.03]])          # released outside, through a look-only box
    assert r["kind"] == "dropped_outside_room", r
    from tests.stress.room import ray_colliding
    dist, g = ray_colliding(m, d, [4.3, 0.5, 1.0], [1.0, 0.0, 0.0])
    assert g < 0 or m.geom(g).name != "look_wall_east_far", m.geom(g).name


def test_a_look_skin_around_a_wall_does_not_hide_it():
    m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom name="skin" type="box" size="0.2 1 1" contype="0" conaffinity="0"/>'
                                       '<geom name="wall" type="box" size="0.15 0.9 0.9"/></worldbody></mujoco>')
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    from tests.stress.room import ray_colliding
    dist, g = ray_colliding(m, d, [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    assert m.geom(g).name == "wall" and abs(dist - 0.85) < 1e-6, (dist, g)
    assert list(m.geom_group) == [0, 0]                                       # groups restored


def test_ray_colliding_across_models():
    """ray_colliding on a sequence of models of different sizes (an id(m)-keyed cache once gave a freed model's groups to the next)."""
    import gc

    from tests.stress.room import ray_colliding
    for n in (1, 111, 3, 111, 1) * 3:
        boxes = "".join(f'<geom type="box" size=".1 .1 .1" pos="{2 + i} 0 0"/>' for i in range(n))
        m = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody><geom name="look" type="box" size=".3 .3 .3" pos="1 0 0" contype="0" '
                                           f'conaffinity="0"/>{boxes}</worldbody></mujoco>')
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        g0 = m.geom_group.copy()
        dist, g = ray_colliding(m, d, [0, 0, 0], [1, 0, 0])
        assert g == 1 and abs(dist - 1.9) < 1e-6, (n, dist, g)       # the look box at x 1 is passed, the first colliding box is hit
        assert (m.geom_group == g0).all()
        del m, d
        gc.collect()


BALCONY = """<mujoco><worldbody>
  <geom name="bal_floor" type="box" pos="2.61 4.75 -0.05" size="2.11 0.95 0.05"/>
  <geom name="shell_railing_panel_c_165" type="box" pos="4.66 4.6 0.8" size="0.06 0.8 0.3"/>
  <geom name="shell_railing_top_166" type="box" pos="4.66 4.6 1.095" size="0.02 0.76 0.015" contype="0" conaffinity="0"/>
  <geom name="shell_soffit_balcony_c_120" type="box" pos="2.7 4.75 2.81" size="2.2 0.95 0.06"/>
  <geom name="shell_xground_plinth_c_196" type="box" pos="6 4.75 -0.15" size="1.25 2 0.05"/>
  %s
  <body name="obj" pos="2 4.5 1"><freejoint/><geom type="box" size=".03 .03 .03" mass=".1"/></body>
</worldbody></mujoco>"""
GLASS = '<geom name="c_balcony_glass" type="box" pos="4.66 4.75 1.9" size="0.004 0.95 0.78" contype="0" conaffinity="0" group="0"/>'
TOY = [[4.52, 4.88, 1.45], [4.56, 4.87, 1.42], [4.60, 4.859, 1.374], [4.68, 4.86, 1.33], [4.76, 4.88, 1.25], [5.158, 5.169, -0.064]]
NOTEBOOK = [[4.52, 4.88, 1.45], [4.58, 4.90, 1.30], [4.64, 4.92, 1.19], [4.70, 4.937, 1.145], [4.76, 4.95, 1.10], [5.035, 5.423, -0.092]]


def _balcony(extra=""):
    spec = add_catch_ground(mujoco.MjSpec.from_string(BALCONY % extra))
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d, floor_geoms(m, d), m.body("obj").id


def test_over_the_balcony_rail_under_the_soffit_is_over_railing_info():
    m, d, F, root = _balcony()
    for name, traj in (("s03 r47 fill_toy_0", TOY), ("s03 r59 notebook_hardcover", NOTEBOOK)):
        r = exit_verdict(m, d, F, root, traj[0], traj)
        assert r is not None and r["kind"] == "over_railing" and r["severity"] == "info", (name, r)
        assert abs(r["gap_bottom_m"] - 1.1) < 0.02 and r["above_floor_m"] > 1.1, (name, r)


def test_the_same_edge_with_glass_in_the_gap_is_a_window():
    m, d, F, root = _balcony(GLASS)
    for traj in (TOY, NOTEBOOK):
        r = exit_verdict(m, d, F, root, traj[0], traj)
        assert r["kind"] == "through_window" and r["severity"] == "severe", r


def test_a_real_window_under_a_wide_ceiling_is_not_an_open_side():
    """window_casement_s02w (the pack's asset, closed) with a 2 m deep ceiling slab over it: the crossing over its sill meets the
    glass look / sashes, so it stays a window whatever is overhead."""
    import json as _json

    from roboaide.physics.asset import Asset
    panes = _json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "window_panes.json")))["panes"]
    name = "window_casement_s02w"
    if not os.path.isdir(os.path.join("assets", "objects", name)):
        print(f"SKIP {name}: no asset pack in this checkout")
        return
    a = Asset(name)
    lo, hi = np.asarray(panes[name][0]["box"][0], float), np.asarray(panes[name][0]["box"][1], float)
    ceil = f'<geom name="ceiling" type="box" pos="0 0 {hi[2] + 0.3:.3f}" size="2 1 0.05"/>'
    m = mujoco.MjModel.from_xml_string(f'<mujoco><compiler angle="degree"/><asset>{a.asset_xml}</asset><worldbody>'
                                       f'{a.body_xml(fixed=True)}{ceil}</worldbody></mujoco>')
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    c = (lo + hi) / 2
    ax = int(np.argmin(hi - lo))
    seg = np.zeros(3)
    seg[ax] = 1.0
    mid = c.copy()
    mid[2] = lo[2] + 0.05
    assert not open_side_under_roof(m, d, -1, mid, seg, float(lo[2]))
    assert open_side_under_roof(*_open_twin(hi), seg, float(lo[2]))      # control: the same place without the window is open


def _open_twin(hi):
    m = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody><geom name="ceiling" type="box" pos="0 0 {hi[2] + 0.3:.3f}" size="2 1 0.05"/>'
                                       f'<body name="obj" pos="0 0 -5"><freejoint/><geom type="box" size=".03 .03 .03" mass=".1"/></body>'
                                       f'</worldbody></mujoco>')
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d, m.body("obj").id, np.array([0.0, 0.0, 0.5])


if __name__ == "__main__":
    bad = 0
    for name, f in sorted(globals().items()):
        if not (name.startswith("test_") and callable(f)):
            continue
        try:
            f()
            print(f"PASS {name}")
        except Exception as e:
            bad += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}"[:400])
    print("== all passed" if not bad else f"== {bad} failed")
    sys.exit(1 if bad else 0)
