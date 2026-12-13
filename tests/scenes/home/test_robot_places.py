"""Every named robot place (each scene's ROBOT_PLACES) is a valid start for every lineup robot: roboaide.robots.clearance.spawn_pose
finds a pose CLEAR_M clear of everything (the scene's floors and rugs aside) within SPAWN_REACH_M of the named point, with the same
heading. One build per (scene, robot); the places are tried in that build."""
import importlib
import math
import os

import mujoco
import pytest

from roboaide.robots import clearance

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SCENES = {"s01": "asleep-tv-ac-ceiling", "s02": "clear-breakfast", "s03": "tap-left-running", "s05": "desk-lamp-homework",
          "s06": "clear-sleeping-crib"}
ROBOTS = ("tiago_dual", "rby1a", "stretch3", "g1")


def _interface(o, depth=0):
    """The robots.interface object under the backend's tool-layer robot (the one with place())."""
    if hasattr(o, "place") and hasattr(o, "driver"):
        return o
    if depth > 2 or not hasattr(o, "__dict__"):
        return None
    for v in vars(o).values():
        if hasattr(v, "__dict__") and not isinstance(v, type):
            r = _interface(v, depth + 1)
            if r is not None:
                return r
    return None


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("scene", sorted(SCENES))
def test_named_places_clear(scene, robot):
    from roboaide.harness import runner
    from roboaide.harness.task import Task
    os.chdir(ROOT)
    ad = importlib.import_module(f"benchmark.{scene}.adapter")
    t = Task(f"benchmark/{scene}/tasks/{SCENES[scene]}")
    b = runner.build_backend(t, runner.realize(t, 0), runner.scene_options(t, dict(robot=robot, images="mujoco")))
    b = b[0] if isinstance(b, tuple) else b
    m, d, rob = b.model, b.data, _interface(b.robot)
    mujoco.mj_forward(m, d)
    floors = getattr(ad, "spawn_floors", clearance.floor_geoms)(m, d)      # a scene with its own floors (S02's slab) names them
    q0, v0 = d.qpos.copy(), d.qvel.copy()
    bad = []
    for name, p in sorted(ad.ROBOT_PLACES.items()):
        d.qpos[:], d.qvel[:] = q0, v0
        try:
            pose, c = clearance.spawn_pose(rob, m, d, p, floors, name)
        except RuntimeError as e:
            bad.append(str(e))
            continue
        shift = math.hypot(pose[0] - p[0], pose[1] - p[1])
        if not (c[0] >= clearance.CLEAR_M and shift <= clearance.SPAWN_REACH_M + 1e-9 and pose[2] == p[2]):
            bad.append(f"{name}: {pose} clearance {c} shift {shift:.3f}")
        print(f"{scene} {robot} {name}: {tuple(p)} -> {pose} shift {shift:.3f} clear {c[0]:.3f}")
    assert not bad, "\n".join(bad)


S02_STATES = ("empty", "old_person_table", "old_person_table_rx", "old_person_table_both", "old_person_table_bow", "old_person_window",
              "old_person_window_dress", "old_person_fridge", "old_person_slider", "old_person_entry", "old_person_peninsula",
              "breakfast")


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("state", S02_STATES)
def test_s02_default_start_every_opening(state, robot):
    """S02's default start (entry) builds in every opening: the old person sits near the entry in some of them."""
    from benchmark.s02 import adapter as ad
    assert set(S02_STATES) == set(ad.SCENE_STATES)
    os.chdir(ROOT)
    b = ad.build(state, options=dict(robot=robot, images="mujoco"))
    p = ad.ROBOT_PLACES[ad.DEFAULT_PLACE.get(state, "entry")]
    pose = b.info["robot_pose"]
    assert math.hypot(pose[0] - p[0], pose[1] - p[1]) <= clearance.SPAWN_REACH_M + 1e-9
    assert b.info["robot_clear"][0] >= clearance.CLEAR_M
