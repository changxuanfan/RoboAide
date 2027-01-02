"""Apartment presets and live garment regression tests."""

import json
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from benchmark.home.openings.starts import xyz
from benchmark.home.transfer import layout
from benchmark.objects.lounge import flexcloth
from robocare.harness import offline, runner
from robocare.harness.task import Task
from robocare.render.lumen import PoseExporter
from robocare.render.lumen_scene import _garment


def test_fixed_suite_layout_preserves_heading_and_identity():
    for room in range(1, 7):
        for item in range(1, 16):
            request = f"S{room:02}-{item:02}"
            task = Task(offline._opening(request, None)[0])
            cast, options = layout(task)
            original = task.meta["scene_options"]
            assert options["robot"] == original["robot"] and cast
            assert options["robot_pose"] == xyz(task.scene, original["robot_pose"])
            assert options["robot_pose"][2] == original["robot_pose"][2]


def test_new_fixed_requests_use_home_without_rewriting_legacy_recordings():
    from robocare import catalog

    rows = list(catalog.requests())
    assert len(rows) == 120
    for row in rows:
        task = Task(offline._opening(row["id"], None)[0])
        opts = runner._online_options(task, formal=True)
        assert opts["images"] == "lumen"
        if task.scene == "home":
            assert "full_home" not in opts
        else:
            assert opts["full_home"] is True
            assert runner._online_options(task, {"full_home": False})["full_home"] is False
            legacy = dict(opts)
            del legacy["full_home"]
            manifest = dict(scene=dict(id=task.scene, options=legacy), formal=True)
            runner._check_recorded_images(manifest)
            assert "full_home" not in runner._render_options(manifest, False)


def test_apartment_options_are_typed_and_standalone_is_development_only():
    opts = dict(images="lumen", full_home=True)
    runner._check_live_images("s03", opts, False)
    runner._check_live_images("s03", opts, True)
    with pytest.raises(ValueError):
        runner._check_live_images("s03", dict(opts, full_home=False), True)
    with pytest.raises(ValueError):
        runner._check_live_images("s03", dict(opts, full_home=1), False)


@pytest.mark.parametrize("home", [True, False])
def test_garment_has_live_vertices_and_keeps_the_original_mesh(tmp_path, home):
    model = mujoco.MjModel.from_xml_string("<mujoco><worldbody>" + flexcloth.xml() + "</worldbody></mujoco>")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    labels = [["Shirt", "asset_pouf_shirt_body"]]
    if home:
        labels.append(["Part1", "asset_towel_hung_blue_towel"])
    (tmp_path / "lumen-meta.json").write_text(json.dumps({"actors": labels}))
    base = dict(objects={k: None for k, _ in labels}, instances={"Part1": "Part0"} if home else {})
    actor, section, faces = _garment(base, model, tmp_path)
    assert base["instances"][actor] == ("Part0" if home else "Shirt")
    assert all(key in base["objects"] for key, _ in labels)
    assert faces.shape == (140, 3)
    assert len(np.unique(faces)) == 88
    snapshot = PoseExporter.snapshot(SimpleNamespace(model=model, data=data))
    assert np.array_equal(snapshot[-1][section], data.flexvert_xpos)
    data.flexvert_xpos[0, 0] += 0.5
    assert not np.array_equal(snapshot[-1][section], data.flexvert_xpos)


def test_door_viewer_tracks_the_leaf_without_changing_its_source():
    from robocare.render.lumen_scene import DoorViewer

    base = {"objects": {"metal": None, "glass": None}, "instances": {}, "translucent": ["glass"]}
    viewer = DoorViewer(base, 0, "metal", "glass")
    frame = dict(bhide=np.array([False]), bpos=np.zeros((1, 3)), bmat=np.eye(3).reshape(1, -1))
    updates = {}
    viewer.update(frame, updates)
    assert set(updates) == {"EntryRim", "EntryBacking", "EntryLens"}
    front, back = viewer.meshes["EntryLens"]
    assert front[0][:, 1].min() > 0.004 and back[0][:, 1].max() < -0.059
    assert all(np.isfinite(xyz).all() for parts in updates.values() for xyz, *_ in parts)
    same = {}
    viewer.update(frame, same)
    assert not same
    frame["bpos"][0, 0] += 0.1
    viewer.update(frame, same)
    assert set(same) == set(updates)
    assert np.allclose(same["EntryLens"][0][0][:, 0] - updates["EntryLens"][0][0][:, 0], 10)
    frame["bhide"][0] = True
    viewer.update(frame, same)
    assert all(not v for v in same.values())
