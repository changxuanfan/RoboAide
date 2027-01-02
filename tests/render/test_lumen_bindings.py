"""Regression tests for display values and rigid attachments in the shared scene graph."""

import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from robocare.render.lumen_scene import Scene


def _frame():
    return dict(
        bpos=np.zeros((1, 3)),
        bmat=np.eye(3).reshape(1, 9),
        bhide=np.zeros(1, bool),
        pos=np.empty((0, 3)),
        mat=np.empty((0, 9)),
        vis=np.zeros(0, bool),
    )


def _scene(folder, *, channels=None, scale=1, defaults=None, opening=None, skins=None, model=None, spec=None):
    base = dict(
        objects={"lens": [0] * 9, "hair": [0] * 9, "unrelated": [1] * 9},
        lights=[["lamp", "AREA", [], [], 0, 1]],
        materials={},
    )
    (folder / "lumen.json").write_text(json.dumps(base))
    graph = {"water": ["body", 0, np.diag([1.0, 1.0, scale, 1.0]).tolist(), None, False]}
    bindings = dict(
        graph=graph,
        channels=channels or {},
        slots=[],
        skins=skins or {},
        liquids={},
        light_parents={},
        defaults=defaults,
        initial={},
    )
    (folder / "bindings.json").write_text(json.dumps(bindings))
    actors = [["lens", "guest_skin_lens"], ["hair", "guest_skin_hair"], ["unrelated", "lens"]]
    (folder / "lumen-meta.json").write_text(json.dumps({"actors": actors}))
    if not (folder / "heads.npz").exists():
        np.savez(folder / "heads.npz")
    return Scene(folder, spec or dict(look=dict(assets=[]), skins=[]), model or NS(), opening or {})


@pytest.mark.parametrize("baked", [1.0e-7, 0.00016, 0.6, 1])
def test_empty_fill_and_unbaked_display_values(tmp_path, baked):
    channels = dict(
        fill=[dict(kind="object", ref="water", value="scale_z")], bulb=[dict(kind="light", ref="lamp", watts=12.0)]
    )
    scene = _scene(
        tmp_path,
        scale=baked,
        channels=channels,
        defaults={"value:fill": 0},
        opening={"value:fill": 0.25, "emission:bulb": 0.5},
    )
    frame = _frame()
    first = scene.packet(frame, {"emission:bulb": 0.5})
    assert first["lights"][0][4] == 6.0
    assert first["objects"]["water"] is None
    for depth in (0.25, 0.8, 1.0):
        assert scene.packet(frame, {"value:fill": depth})["objects"]["water"][-1] == pytest.approx(depth)
    assert scene.packet(frame, {})["objects"]["water"] is None


def test_rigid_lenses_and_hair_follow_skin_and_skip_unchanged_frame(tmp_path):
    rest = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    empty = np.empty(0, int)
    np.savez(
        tmp_path / "heads.npz",
        **{
            "0_ai": np.arange(4),
            "0_ar": rest,
            "0_ei": empty,
            "0_ed": np.empty((0, 3)),
            "0_bi": empty,
            "0_bd": np.empty((0, 3)),
        },
    )
    spec = dict(look=dict(assets=[]), skins=[dict(name="guest_skin")])
    model = NS(skin_faceadr=[0], skin_facenum=[1], skin_face=np.array([[0, 1, 2]]), skin_vertadr=[0], skin_vertnum=[4])
    scene = _scene(tmp_path, skins={"face": 0}, model=model, spec=spec)
    frame = dict(_frame(), skin=rest)
    packet = scene.packet(frame, {})
    np.testing.assert_allclose(packet["objects"]["lens"], [0] * 6 + [1] * 3, atol=1e-10)
    assert packet["objects"]["unrelated"] == [1] * 9
    assert scene.packet(frame, {})["objects"] == {}
    frame["skin"] = rest @ np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]) + [2.0, 3.0, 4.0]
    delta = scene.packet(frame, {})["objects"]
    assert delta.keys() == {"lens", "hair"}
    assert delta["hair"] == delta["lens"]
    np.testing.assert_allclose(delta["lens"], [200.0, -300.0, 400.0, 0.0, -90.0, 0.0, 1.0, 1.0, 1.0], atol=1e-10)


def test_opaque_eye_layer_omits_only_transparent_cornea(tmp_path):
    uv = tmp_path / "eyes.npy"
    np.save(uv, [[0.94, 0.08], [0.93, 0.09], [0.89, 0.02], [0.3, 0.3], [0.4, 0.4], [0.3, 0.5]])
    spec = dict(look=dict(assets=[], skins={"eyes": dict(uv=uv, cornea=True)}), skins=[dict(name="eyes")])
    model = NS(
        skin_faceadr=[0], skin_facenum=[2], skin_face=np.arange(6).reshape(-1, 3), skin_vertadr=[0], skin_vertnum=[6]
    )
    scene = _scene(tmp_path, skins={"eyes": 0}, model=model, spec=spec)
    np.testing.assert_array_equal(scene.triangles[0], [[3, 4, 5]])


def test_uv_seams_keep_both_texture_islands_and_smooth_normals():
    from robocare.render.lumen_scene import _skin_uv, mesh_data

    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    uv = np.array([[0.1, 0.2], [0.1, 0.3], [0.2, 0.3], [0.8, 0.9], [0.2, 0.3], [0.3, 0.4]])
    tex, split = _skin_uv(faces, uv, len(vertices))
    xyz, normals, tex, tri = mesh_data(vertices, faces, tex, split)
    corners = tex[tri.ravel()]
    np.testing.assert_allclose(corners[:, 0], uv[:, 0])
    np.testing.assert_allclose(corners[:, 1], 1 - uv[:, 1])
    seam = tri[:, 0]
    assert seam[0] != seam[1]
    np.testing.assert_allclose(xyz[seam[0]], xyz[seam[1]])
    np.testing.assert_allclose(normals[seam[0]], normals[seam[1]])
    np.testing.assert_equal(faces, [[0, 1, 2], [0, 2, 3]])


def test_live_and_replayed_screen_and_lamp_match(tmp_path, monkeypatch):
    from tools.motion_preview import _VisualPlayback

    channels = dict(
        bulb=[dict(kind="light", ref="lamp", watts=12.0)],
        clock=[dict(kind="object", ref="water", surfaces=[["display", [1.0, 1.0, 1.0], 1.0, False, None]])],
    )
    online, offline = tmp_path / "online", tmp_path / "offline"
    online.mkdir()
    offline.mkdir()
    live = _scene(online, channels=channels)
    replay = _scene(offline, channels=channels)
    for scene in (live, replay):
        scene.base["materials"]["display"] = [[1.0] * 3, [1.0] * 3, None]
    original = {"text:clock": "00:00", "emission:bulb": 0.0}
    active = {"text:clock": "12:34", "emission:bulb": 0.5}
    rows = [(1.0, original), (1.05, active), (1.1, original)]
    events = ({"t": t, "state": state | {"temperature:oven": 80.0}} for t, state in rows)
    monkeypatch.setattr(_VisualPlayback, "_read", staticmethod(lambda _source: events))
    playback = _VisualPlayback(NS(visual_state={}), "unused")
    textures = []
    for t, state in rows:
        playback.advance(t)
        assert playback.visual_state == state
        packet = replay.packet(_frame(), playback.visual_state)
        assert packet == live.packet(_frame(), state)
        assert packet["lights"][0][4] == 12 * state["emission:bulb"]
        texture = packet["materials"]["display"][2]
        assert (online / f"{texture}.png").read_bytes() == (offline / f"{texture}.png").read_bytes()
        textures.append(texture)
    assert textures[0] == textures[2] != textures[1]
    playback.close()


def test_text_covers_the_atlas_rectangle_and_separates_the_panel(tmp_path):
    from PIL import Image

    from robocare.render.standard import _display_windows

    scene = _scene(tmp_path)
    target = dict(kind="object", ref="water", surfaces=[["display", [1.0, 1.0, 1.0], 1.0, False, None]])
    table = scene.table
    table["channels"]["clock"] = [target]
    materials = {"display": [[1.0] * 3, [1.0] * 3, "initial"]}
    lookup = {"water": ["model", "panel", "water", ["display"]]}
    uv = np.array([[0.0, 0.25], [0.5, 0.25], [0.5, 0.75], [0.0, 0.75]], dtype="<f4")
    normal = np.array([[0.0, 1.0, 0.0]] * 4, dtype="<f4")
    source = NS(doc={"accessors": [{"bufferView": 0}, {"bufferView": 1}]}, view=lambda i: (uv, normal)[i])
    mesh = dict(primitives=[dict(attributes=dict(TEXCOORD_0=0, NORMAL=1))])
    _display_windows(table, materials, lookup, lambda owner, label: (source, mesh))
    assert target["text"]["window"] == [0.0, 0.25, 0.5, 0.75]
    assert table["graph"]["water"][2][2][3] == pytest.approx(0.0003)
    plain = scene.picture("text", "18:30", {}, None)
    atlas = scene.picture("text", "18:30", target, None)
    assert plain != atlas
    with Image.open(tmp_path / (plain + ".png")) as text, Image.open(tmp_path / (atlas + ".png")) as screen:
        w, h = text.size
        assert (2 * w, 2 * h) == screen.size
        np.testing.assert_array_equal(screen.crop((0, h // 2, w, h + h // 2)), text)
    assert scene.picture("text", "18:31", target, None) != atlas


def test_untextured_power_indicator_returns_to_its_tinted_opening(tmp_path):
    surface = ["lens", [1.0, 0.5, 0.125], 20.0, False, None]
    scene = _scene(tmp_path, channels={"led": [dict(kind="object", ref="water", surfaces=[surface])]})
    scene.opening["emission:led"] = 1.0
    scene.base["materials"]["lens"] = [[1.0, 0.5, 0.2], [1.0, 1.0, 1.0], None]
    first, off, again = [
        scene.packet(_frame(), {"emission:led": power})["materials"]["lens"] for power in (1.0, 0.0, 1.0)
    ]
    assert first == again
    assert first[1] == [8.0, 4.0, 1.0]
    assert off[1] == [0.0, 0.0, 0.0]
    np.testing.assert_allclose(off[0], [0.2, 0.1, 0.04])
    assert scene.base["materials"]["lens"][0] == [1.0, 0.5, 0.2]


def test_shared_display_slots_resolve_per_actor_in_live_and_replay(tmp_path, monkeypatch):
    import runpy
    import socket
    import sys
    from unittest.mock import MagicMock

    from tools.motion_preview import _VisualPlayback

    channels = {}
    for actor in ("lens", "hair"):
        for name, power in (("screen", 1), ("led", 0.5), ("lamp", 10)):
            channels[f"{actor}_{name}"] = [
                dict(kind="object", ref=actor, surfaces=[[name, [1.0, 0.5, 0.125], power, False, None]])
            ]
    _scene(tmp_path, channels=channels)
    (tmp_path / "lumen-meta.json").write_text(json.dumps(dict(actors=[], materials={})))
    base = json.loads((tmp_path / "lumen.json").read_bytes())
    base["materials"] = {k: [[1.0] * 3, [0.0] * 3, None] for k in ("screen", "led", "lamp")}
    (tmp_path / "lumen.json").write_text(json.dumps(base))
    bindings = json.loads((tmp_path / "bindings.json").read_bytes())
    bindings["initial"] = {"emission:lens_led": 0.0, "emission:hair_led": 1.0}
    (tmp_path / "bindings.json").write_text(json.dumps(bindings))

    def scene():
        return Scene(tmp_path, dict(look=dict(assets=[]), skins=[]), NS(), {})

    live, replay = scene(), scene()
    start = {
        **bindings["initial"],
        "text:lens_screen": "10",
        "text:hair_screen": "20",
        "emission:lens_lamp": 0.0,
        "emission:hair_lamp": 1.0,
    }
    change = {**start, "emission:lens_led": 1.0, "text:lens_screen": "30"}
    rows = [(1.0, start), (1.05, change), (1.1, start)]
    events = (dict(t=t, state=dict(reversed(list(state.items())))) for t, state in rows)
    monkeypatch.setattr(_VisualPlayback, "_read", staticmethod(lambda _source: events))
    playback = _VisualPlayback(NS(visual_state={}), "unused")

    ue = MagicMock()
    ue.SystemLibrary.get_engine_version.return_value = "test"
    ue.LinearColor.side_effect = lambda *rgba: rgba
    ue.RenderingLibrary.import_file_as_texture2d.side_effect = lambda world, path: path
    monkeypatch.setitem(sys.modules, "unreal", ue)
    monkeypatch.setattr(socket, "socket", MagicMock())
    monkeypatch.setenv("ROBOCARE_FRAME_DIR", str(tmp_path))
    monkeypatch.setenv("ROBOCARE_SOCKET", "test")
    (tmp_path / "meshes.json").write_text(
        json.dumps(dict(lens="mesh1", hair="mesh2", unrelated="mesh3", water="mesh4"))
    )
    (tmp_path / "aliases.json").write_text(json.dumps(dict(hair={"native": "screen"})))
    thin, thick = MagicMock(), MagicMock()
    thin.get_bounding_box.return_value.max.__sub__.return_value = NS(x=20.0, y=0.25, z=14.0)
    thick.get_bounding_box.return_value.max.__sub__.return_value = NS(x=20.0, y=12.0, z=14.0)
    ue.load_asset.side_effect = lambda path: thin if path == "mesh1" else thick
    actors = [MagicMock() for _ in range(4)]
    ue.RoboCareCapture.place_meshes.return_value = actors
    outputs = {}
    for j, actor in enumerate(actors):
        mesh = actor.get_component_by_class.return_value
        mesh.get_num_materials.return_value = 3 if j < 2 else 0
        slots = []
        instances = []
        for name in ("screen", "led", "lamp"):
            slot = MagicMock()
            slot.get_name.return_value = "native" if j == 1 and name == "screen" else name
            slots.append(slot)
            instances.append(MagicMock())
            outputs[j, name] = instances[-1]
        mesh.get_material.side_effect = slots.__getitem__
        mesh.create_dynamic_material_instance.side_effect = instances.__getitem__
    worker = runpy.run_module("robocare.render.lumen_editor")["renderer"]
    for t, state in rows:
        playback.advance(t)
        packet = live.packet(_frame(), state)
        assert packet == replay.packet(_frame(), playback.visual_state)
        if t == 1.0:
            worker.setup(dict(packet, translucent=[]))
            first, second = [a.get_component_by_class.return_value for a in actors[:2]]
            first.set_editor_property.assert_any_call("disallow_nanite", True)
            second.set_editor_property.assert_not_called()
        worker.displays(packet["materials"])
        for j, name in enumerate(("lens", "hair")):
            screen = outputs[j, "screen"].set_texture_parameter_value.call_args.args[1]
            assert screen.endswith(live.picture("text", state[f"text:{name}_screen"], {}, None) + ".png")
            led = outputs[j, "led"].set_vector_parameter_value.call_args.args[1]
            assert led[0] == 0.5 * state[f"emission:{name}_led"]
            lamp = outputs[j, "lamp"].set_vector_parameter_value.call_args_list
            assert lamp[0].args[1][0] == 0.2
            assert lamp[1].args[1][0] == 8 * state[f"emission:{name}_lamp"]
    assert outputs[1, "screen"].set_texture_parameter_value.call_count == 2
    cleared = dict(start)
    del cleared["text:lens_screen"]
    worker.displays(live.packet(_frame(), cleared)["materials"])
    panel = outputs[0, "screen"]
    for call in panel.set_texture_parameter_value.call_args_list[-2:]:
        assert call.args[1] is panel.get_texture_parameter_value.return_value
    assert outputs[1, "screen"].set_texture_parameter_value.call_count == 2
    playback.close()


def test_equal_display_bytes_keep_their_aspect_ratio(tmp_path):
    from PIL import Image

    scene = _scene(tmp_path)
    tokens = []
    for w, h in ((8, 4), (4, 8)):
        path = tmp_path / f"{w}.png"
        Image.new("RGB", (w, h), "green").save(path)
        token = scene.picture("image", path.name, {"images": {path.name: str(path)}}, None)
        tokens.append(token)
        with Image.open(tmp_path / (token + ".png")) as image:
            assert image.size == (w, h)
    assert len(set(tokens)) == 2


@pytest.mark.parametrize("name", ["reading", "s06/changing_sconce"])
def test_movable_lamp_tracks_its_own_asset_row(name):
    from robocare.render.lumen_scene import bind_movable_fixtures

    table = dict(light_parents={})
    look = dict(assets=[{}, dict(object="lamp_wall", part="arm", body=name + "_arm")], lights=[dict(name=name)])
    bind_movable_fixtures(table, look)
    kind, index, local = table["light_parents"][name]
    assert (kind, index) == ("body", 1)
    np.testing.assert_allclose(np.array(local)[:3, 3], [0.33, 0.0, -0.08])


def test_temporal_cache_keeps_visibility_and_lamp_pose_live(tmp_path):
    scene = _scene(tmp_path)
    scene.table["light_parents"] = {"lamp": ["body", 0, np.eye(4).tolist()]}
    frame = _frame()
    initial = scene.packet(frame, {})
    frame["bpos"][0, 0] = 1.0
    frame["bhide"][0] = True
    second = scene.packet(frame, {})
    assert second["objects"]["water"] is None
    assert initial["lights"][0][2] != second["lights"][0][2]


def test_independent_bedside_lights_with_shared_mesh_and_surface(tmp_path):
    _scene(tmp_path)
    bodies = ["bedside_base", "s05/bedside_base"]
    lights = ["bedside", "s05/other_recipe"]
    graph, channels = {}, {}
    for i, (body, light) in enumerate(zip(bodies, lights)):
        graph[str(i)] = ["body", i, np.eye(4).tolist(), None, False]
        channels[body] = [
            dict(kind="light", ref=light, watts=0.25),
            dict(kind="material", body=body, surfaces=[["shared", [1, 0.8, 0.4], 0.4, False, None]]),
        ]
    bindings = tmp_path / "bindings.json"
    table = json.loads(bindings.read_bytes())
    initial = {"emission:" + body: float(i) for i, body in enumerate(bodies)}
    channels["unbound"] = [dict(kind="light", ref="unbound", watts=0.25)]
    table.update(graph=graph, channels=channels, initial=initial)
    bindings.write_text(json.dumps(table))
    base = dict(
        objects={},
        materials=dict(shared=[[1, 1, 1], [0, 0, 0], None]),
        lights=[[name, "POINT", [], [], 1, 0.1] for name in [*lights, "unbound", "ceiling"]],
    )
    (tmp_path / "lumen.json").write_text(json.dumps(base))
    look = dict(
        assets=[dict(body=body, object="lamp_bedside") for body in bodies],
        lights=[dict(name=n) for n in lights] + [dict(name="unbound", parent=bodies[1]), dict(name="ceiling")],
    )
    scene = Scene(tmp_path, dict(look=look, skins=[]), NS(), initial)
    frame = {key: np.repeat(val, 2, axis=0) for key, val in _frame().items()}
    first = scene.packet(frame, initial)
    a, b, ceiling = first["lights"]
    assert [a[0], b[0], ceiling[0]] == [*lights, "ceiling"]
    assert a[4] == 0 < b[4] and ceiling[4] == 1
    assert first["materials"]["0:shared"][1][0] == 0 < first["materials"]["1:shared"][1][0]
    frame["bpos"][1, 0] += 0.4
    change = scene.packet(frame, {key: 1 - val for key, val in initial.items()})
    a2, b2, _ = change["lights"]
    assert b2[4] == 0 < a2[4] and a2[2] == a[2]
    assert b2[2][0] - b[2][0] == pytest.approx(40.0)
    assert change["materials"]["1:shared"][1][0] == 0 < change["materials"]["0:shared"][1][0]
    restored = scene.packet(frame, initial)
    assert restored["materials"] == first["materials"]


def test_moving_wall_lamp_resolves_renamed_light_via_emitter():
    from robocare.render.lumen_scene import bind_movable_fixtures

    body = "s05/bed_wall_lamp_arm"
    light = "s05/bed_wall_light"
    look = dict(assets=[{}, dict(object="lamp_wall", body=body)], lights=[dict(name=light)])
    table = dict(
        light_parents={},
        channels={
            "bulb": [
                dict(kind="object", body=body, surfaces=[["bulb"]]),
                dict(kind="light", ref=light),
            ]
        },
    )
    bind_movable_fixtures(table, look)
    kind, row, local = table["light_parents"][light]
    assert (kind, row) == ("body", 1)
    np.testing.assert_allclose(np.array(local)[:3, 3], [0.33, 0.0, -0.08])


@pytest.mark.parametrize(
    "model,offset", [("night_light_moon", [0.034, 0.0, 0.0]), ("lamp_night", [0.008, 0.0, -0.012])]
)
def test_night_lights_use_the_fixture_frame_without_replacing_authored_parents(model, offset):
    from robocare.render.lumen_scene import bind_movable_fixtures

    look = dict(assets=[dict(object=model, body="local")], lights=[dict(name="lamp", pos=[9.0, 8.0, 7.0])])
    table = dict(
        light_parents={},
        channels={
            "glow": [
                dict(kind="material", body="local", surfaces=[["lens"]]),
                dict(kind="light", ref="lamp"),
            ]
        },
    )
    bind_movable_fixtures(table, look)
    assert table["light_parents"]["lamp"][:2] == ["body", 0]
    np.testing.assert_allclose(np.array(table["light_parents"]["lamp"][2])[:3, 3], offset)
    local = np.eye(4)
    local[:3, 3] = [0.04, 0, 0.1]
    table["light_parents"]["lamp"][2] = local.tolist()
    bind_movable_fixtures(table, look)
    np.testing.assert_allclose(table["light_parents"]["lamp"][2], local)


def test_legacy_lights_recover_geometry_without_changing_switches():
    from robocare.render.lumen_scene import bind_movable_fixtures

    def row(name, kind):
        return [name, kind, [0.0] * 6, [1.0] * 3, 0.0, 0.12]

    lamps = [row("spot", "SPOT"), row("strip", "AREA"), row("custom", "SPOT"), row("unknown", "POINT")]
    lamps[2].append(dict(spot=35, blend=0.2))
    look = dict(
        lights=[
            dict(name="spot", type="SPOT", spot=110, blend=0.5),
            dict(name="strip", type="AREA", size=[0.12, 0.02]),
            dict(name="custom", type="SPOT", spot=90),
        ]
    )
    for _ in range(2):
        bind_movable_fixtures(dict(light_parents={}, channels={}), look, dict(lights=lamps))
    assert [lamp[6:] for lamp in lamps] == [
        [dict(spot=110, blend=0.5)],
        [dict(height=0.02)],
        [dict(spot=35, blend=0.2)],
        [],
    ]
    assert all(lamp[4] == 0 for lamp in lamps)
