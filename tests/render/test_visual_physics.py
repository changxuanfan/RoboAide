"""Regressions for the observation and scene audit. No external assets or editor required."""

from fractions import Fraction
from types import SimpleNamespace as NS

import numpy as np
import pytest

from robocare.behaviors.fields import LiquidField
from robocare.harness import device_events, retention
from robocare.harness.agent_python import Sources
from robocare.render.lumen_scene import fluid_layers
from robocare.robots import depth
from tools.motion_preview import _inside_reach, _room_rectangles
from tools.trim_views import cuts


class Table:
    visible = True

    def raycast_down(self, pos, exclude=None):
        if self.visible and pos[2] >= 0.45 and max(abs(pos[0]), abs(pos[1])) <= 0.15:
            return 0.45, "top"
        return 0.0, "floor"


def test_edge_flow_conserves_contents_on_repeated_pours_and_unsupported_films_fall():
    world = Table()
    field = LiquidField({}, world)
    for _ in range(100):
        field.spill([0, 0, 1], 0.01, mix={"tea": 0.6, "water": 0.4}, attrs={"steep_s": 12})
    top = field.wet_at([0, 0, 0.45])
    assert 0.14 < top["r"] <= 0.15
    assert not field.wet_at([0.35, 0, 0.45])
    assert field.wet_at([0.35, 0, 0])
    world.visible = False
    field.step(0.1, 0.01)
    assert not field.wet_at([0, 0, 0.45])
    assert field.s["spilled_l"] == pytest.approx(1.0)
    assert sum(p["l"] for p in field.s["patches"]) == pytest.approx(1.0)
    assert sum(p["mix"]["tea"] for p in field.s["patches"]) == pytest.approx(0.6)
    assert all(p["attrs"]["steep_s"] == pytest.approx(12.0) for p in field.s["patches"])


def test_runoff_past_thin_seat_lands_on_tray():
    class Seat(Table):
        def raycast_down(self, pos, exclude=None):
            if pos[2] >= 0.45:
                return super().raycast_down(pos, exclude)
            if pos[2] >= 0.428:
                return 0.428, "top"
            if pos[2] >= 0.23:
                return 0.23, "tray"
            return 0.0, "floor"

    field = LiquidField({}, Seat())
    field.spill((0.0, 0.0, 1.0), 0.15, kind="tea")
    patches = field.s["patches"]
    assert [p["surface"] for p in patches] == ["top", "tray"]
    assert all(p["l"] > 0 for p in patches)
    assert sum(p["mix"]["tea"] for p in patches) == pytest.approx(0.15)
    assert field.s["spilled_l"] == 0.15


def test_grid_mesh_leaves_dry_gap_and_preserves_elevation():
    field = LiquidField({}, None)
    field._g = NS(
        h=np.array([[0.001, 0.0, 0.001, 0.001]]),
        wet_eps=1e-5,
        lab=np.array([[1, 0, 1, 1]]),
        z=np.array([[0.0, 0.0, 0.01, 0.01]]),
        nx=4,
        x0=0.0,
        y0=0.0,
        dx=0.01,
    )
    spans = field._floor_spans()[1]
    assert spans == [[0.0, 0.01, 0.0, 0.0], [0.02, 0.04, 0.0, 0.01]]
    vertices, normals, _, faces = fluid_layers([dict(shape="patch", spans=spans, dx=0.01)], [], {}, {})["Water"][0]
    assert len(faces) == 4
    assert (normals[:, 2] > 0.99).all()
    assert all(np.ptp(vertices[face, 0]) <= 2.0 for face in faces)
    assert np.allclose(np.unique(vertices[:, 2]), [0.1, 1.1])
    # Older recordings have only a radius.
    assert fluid_layers([dict(shape="patch", radius=0.05, center=[0.0, 0.0, 0.0])], [], {}, {})["Water"]


def test_depth_range_before_and_after_noise(monkeypatch):
    camera = "head_depth"
    m = NS(opt=NS(timestep=0.001), cam_fovy=[45.0])
    d = NS(cam_xmat=np.eye(3).reshape(1, 9), cam_xpos=np.zeros((1, 3)), time=1.0)
    monkeypatch.setattr(depth, "housing", lambda *args: -1)
    monkeypatch.setattr(depth.CAM, "depth_table", lambda robot: {camera: (3, 1, 0.2, 50.0, "", 45.0)})
    monkeypatch.setattr(depth, "cast_rays", lambda *args: np.array([350.0, 40.0, 1.0]))
    monkeypatch.setattr(depth.CAM, "depth_error", lambda *args: 0.01)
    monkeypatch.setattr(np.random, "default_rng", lambda *args: NS(standard_normal=lambda shape: -np.ones(shape)))
    z = depth.depth_image(m, d, 0, "tiago_dual", camera)
    assert np.isnan(z[0, :2]).all()
    assert 0.2 <= z[0, 2] <= 1.0


def test_device_event_records_partial_delivery_without_aliases():
    device = type("S05TwoBayFeeder", (), {})()
    device.s = dict(presses=0, strokes=0, crossed=[False] * 3, arrived=[False] * 3, portions=0)
    fast, _ = device_events.bind(NS(behaviors={"s05/feeder": device}))
    prior, events = {}, []
    for i in range(4):
        if i == 1:
            device.s["crossed"][0] = True
        device_events.sample(fast, prior, i * 0.001, events.append)
    assert [e["state"]["crossed"] for e in events] == [0, 1]
    assert events[1]["t"] == 0.001 and events[1]["state"]["portions"] == 0


def test_failed_batch_keeps_stop_reason_without_response():
    row = dict(
        k="call",
        tool="robot",
        args={},
        response=dict(
            result=dict(ok=False, execution_status="failed", member_records=[dict(stop_reason="tool_timeout")])
        ),
    )
    projected = retention.project(row, Sources())
    assert projected["error"] == "tool_timeout"
    assert "response" not in projected
    assert retention._failure(dict(stop_reason="sk-" + "x" * 50), None) == "redacted_failure"


def test_boom_clips_open_door_and_crosses_connected_interior():
    assert 0 < _inside_reach(_room_rectangles("s02"), [4.5, 1.0, 1.0], [1.0, 0.0, 0.2]) < 0.5
    assert _inside_reach(_room_rectangles("s03"), [4.0, 1.0, 1.0], [2.0, 0.0, 0.0]) == 1
    assert _inside_reach(_room_rectangles("home"), [4.5, 1.0, 1.0], [1.0, 0.0, 0.2]) == 1


def test_shared_cuts_round_up_merge_and_reject_invalid_ranges():
    assert cuts([["3", "6"], ["2.01", "4"]], Fraction(30), 900) == [[61, 180]]
    with pytest.raises(ValueError):
        cuts([["0", "31"]], Fraction(30), 900)


def test_live_pacing_never_changes_physics_step_or_replay(monkeypatch):
    from robocare.harness import episode

    clock = NS(now=10.0)
    monkeypatch.setattr(episode.time, "perf_counter", lambda: clock.now)

    def sleep(seconds):
        clock.now += seconds

    monkeypatch.setattr(episode.time, "sleep", sleep)
    ep = episode.Episode.__new__(episode.Episode)
    ep.b = NS(t=0.0, unstable=False)

    def step():
        ep.b.t += 0.001
        clock.now += 0.0002

    ep.b.step = step
    ep.clock = episode.TaskClock(5)
    ep.s = dict(over=None, steps=0, t0=0.0, next_input=1.0)
    ep.wall = {"step": 0.0, "loop": 0.0}
    ep._step_us = episode.Counter()
    ep.log = NS(mute=True)
    ep.continuous, ep.step_wall_us = True, 2500
    ep._advance(0.005)
    assert ep.b.t == pytest.approx(0.005)
    assert clock.now == pytest.approx(10.0125)
    ep._replaying = True
    ep._advance(0.005)
    assert ep.b.t == pytest.approx(0.01)
    assert clock.now == pytest.approx(10.0135)
    assert ep._step_us == {200: 5}  # Replay must not add timing samples.


def test_wet_patch_tessellation_does_not_change_static_pack_selection():
    from robocare.render.lumen_assets import _same_liquid_bindings

    tank = dict(shape="body", name="tank", kind="water")
    old = [tank, dict(shape="patch", radius=0.3)]
    new = [dict(shape="patch", spans=[[0.0, 0.02, 0.03, 0.0]], dx=0.01), tank]
    assert _same_liquid_bindings(old, new)
    assert not _same_liquid_bindings(old, [dict(tank, name="other")])
    assert not _same_liquid_bindings(old, new[:-1])


def test_pacing_override_is_only_a_development_option():
    from robocare.harness.runner import _check_live_images

    options = dict(images="lumen", step_wall_us=2500)
    _check_live_images("s01", options, False)
    with pytest.raises(ValueError, match="step_wall_us"):
        _check_live_images("s01", options, True)
    for value in (True, 999, 100001, 2500.1):
        with pytest.raises(ValueError, match="step_wall_us"):
            _check_live_images("s01", dict(options, step_wall_us=value), False)


def test_alternate_layout_pose_is_explicit_and_does_not_edit_task(monkeypatch):
    from benchmark.home import adapter
    from tools import home_layout

    options = dict(robot="g1", robot_pose=[5.85, 3.77, -20])
    monkeypatch.setattr(home_layout, "layout", lambda task: ({}, options.copy()))
    monkeypatch.setattr(adapter, "build_layout", lambda scene, cast, opt: opt["robot_pose"])
    task = NS(scene="s03")
    assert home_layout.build(task, offset=(0.0, -0.5)) == pytest.approx([5.85, 3.27, -20])
    assert home_layout.build(task) == options["robot_pose"] == [5.85, 3.77, -20]


def test_default_clock_counts_slow_work_without_catch_up(monkeypatch):
    from robocare.harness import episode, review

    clock = NS(now=0.0)
    monkeypatch.setattr(episode.time, "perf_counter", lambda: clock.now)
    monkeypatch.setattr(episode.time, "sleep", lambda dt: setattr(clock, "now", clock.now + dt))
    ep = episode.Episode.__new__(episode.Episode)
    durations = iter([0.0003, 0.0012, 0.0004, 0.0003, 0.0001])

    def step():
        ep.b.t += 0.001
        clock.now += next(durations)

    ep.b = NS(t=0.0, unstable=False, step=step)
    ep.clock = episode.TaskClock(5)
    ep.s = dict(over=None, steps=0, t0=0.0, next_input=1.0)
    ep.wall = {"step": 0.0, "loop": 0.0}
    ep._step_us = episode.Counter()
    ep.log = NS(mute=True)
    ep.cameras = NS(wall=[], images=None)
    ep._stream = None
    ep.continuous = True
    ep.step_wall_us = 1000
    ep._advance(0.003)
    assert clock.now == pytest.approx(0.0032)
    clock.now += 1.0
    ep._advance(0.001)
    assert clock.now == pytest.approx(1.0042)
    ep._replaying = True
    ep._advance(0.001)
    assert clock.now == pytest.approx(1.0043)
    perf = ep._performance()
    assert perf["target_wall_us_per_step"] == 1000
    assert perf["pacing"] == dict(live_s=0.0042, sleep_s=0.002, slow_s=0.0012, excess_s=0.0002, realtime_factor=0.95238)
    receipt = dict(
        perf=perf, efficiency=dict(sim_time_s=0.005, model_time_s=0, elapsed_s=1), terminated="done", images_taken=0
    )
    review._check_metrics(receipt, True)
    perf["pacing"]["excess_s"] = 1
    with pytest.raises(ValueError, match="pacing"):
        review._check_metrics(receipt, True)
