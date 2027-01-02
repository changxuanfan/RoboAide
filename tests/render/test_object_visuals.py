"""Portable object authoring and device signals, without a renderer or installed pack."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from robocare.render.lumen_scene import Scene
from robocare.render.object_visuals import local_targets, object_lights
from robocare.render.standard import _append, _loader
from robocare.render.visual_channels import _installed, _liquid_ports
from tools.object_visuals import check_bindings, generate


def test_episode_resolves_umbrella_once_and_reads_live_switches(monkeypatch):
    from robocare.behaviors.library.entry_and_porch import UmbrellaState, bindings_umbrella
    from robocare.render.visual_channels import _plan, physical_state

    spec = bindings_umbrella("room/stand")[0]
    device = UmbrellaState("umbrella", spec["params"])
    device._bind = spec["bind"]
    device.s.update(_ring=True, _pan=False)
    world = SimpleNamespace(fields={}, behaviors={"umbrella": device})
    look = dict(
        assets=[dict(body="room/stand_" + part, object="stick_umbrella_tartan") for part in ("shaft", "strap")],
        targets={"room/stand_panel2": {}},
    )
    backend = SimpleNamespace(sim=world, scene_look=look)
    calls = []

    def description(name):
        calls.append(name)
        states = [
            dict(body=b, joint=j, values=list(range(n)), collections=list(range(n)))
            for b, j, n in (("shaft", "runner", 8), ("strap", "strap", 2))
        ]
        bodies = {f"panel{i}": dict(visual=False) for i in range(8)}
        return dict(states=states, bodies=dict(bodies, strap_ring=dict(visual=False)))

    monkeypatch.setattr("robocare.physics.asset.description", description)
    plan = _plan(backend)
    state = {
        "visible:room/stand_panel0": False,
        "visible:room/stand_panel2": False,
        "visible:room/stand_strap_ring": True,
    }
    assert physical_state(backend, state, plan=plan) == {"visible:room/stand_panel2": False}
    device.s.update(_ring=False, _pan=True)
    assert physical_state(backend, state, plan=plan) == state
    assert calls == ["stick_umbrella_tartan"]


def _appliance():
    desc = dict(
        bodies={"panel": {"parent": None}, "lever": {"parent": "panel"}},
        targets={
            "led": dict(kind="emission", object="led", body="panel", note="indicator"),
            "display": dict(kind="text", object="readout", text=dict(size=[96, 32])),
            "mist": dict(kind="visible", object="steam", body="panel"),
            "water": dict(kind="value", object="level", body="panel", value="scale_z"),
        },
    )
    doc = dict(
        meshes=[
            dict(name="panel", primitives=[dict(material=0), dict(material=1)]),
            dict(name="readout", primitives=[dict(material=0)]),
            dict(name="steam", primitives=[dict(material=0)]),
            dict(name="level", primitives=[dict(material=0)]),
            dict(name="lever", primitives=[dict(material=0)]),
        ],
        materials=[
            dict(pbrMetallicRoughness={}),
            dict(pbrMetallicRoughness=dict(baseColorFactor=[0.5, 0.2, 0.1, 1.0])),
        ],
    )
    picks = {"led": dict(mesh="panel", primitive=1)}
    return desc, doc, picks


def test_local_target_names_keep_room_and_body():
    desc, _, _ = _appliance()
    row = dict(body="s03/spare_panel", part="panel")
    targets = dict(local_targets(row, desc))
    assert targets["s03/spare_led"] == dict(kind_hint="emission", object="led", body=row["body"])
    assert "s03/spare_display" in targets
    assert not list(local_targets(dict(body="s03/spare_lever", part="lever"), desc))
    assert "other_led" in dict(local_targets(dict(body="other", part="panel"), desc))


def _mount(root, rows, load):
    spec = dict(look=dict(assets=[dict(body=b, object=o, part=p) for b, o, p, _ in rows]))
    table = dict(channels={}, graph={}, slots=[], light_parents={})
    scene = dict(materials={}, lights=[], objects={}, translucent=[])
    recipe = dict(scene=scene, bindings=table, bodies=rows, meta=dict(actors=[], materials={}), groups=[[]], aux={})

    _append(recipe, spec, load, root, list(range(len(rows))), {})
    view = Scene.__new__(Scene)
    view.targets, view.table, view.opening = table["channels"], table, {}
    view.ids = {name: i for i, name in enumerate(table["graph"])}
    return view, scene


def test_generate_and_mount_independent_devices(tmp_path):
    desc, doc, picks = _appliance()
    info = generate(desc, doc, picks)
    assert info["panel"]["defaults"] == {"visible:mist": False, "value:water": 0.0}
    assert info["panel"]["meshes"][0]["slots"] == [0, 1]
    folder = tmp_path / "objects" / "test"
    folder.mkdir(parents=True)
    (folder / "object.json").write_text(json.dumps(desc))
    (folder / "visual.json").write_text(json.dumps(info))
    rows = [["s03/one_panel", "test", "panel", ""], ["s05/one_panel", "test", "panel", ""]]

    def load(_, label):
        return SimpleNamespace(doc=doc), next(m for m in doc["meshes"] if m["name"] == label)

    view, scene = _mount(tmp_path, rows, load)
    table = view.table
    local = np.array([row[2] for row in table["graph"].values()], float)
    hidden = np.zeros(len(local), bool)
    materials = deepcopy(scene["materials"])
    state = {"visible:s03/one_mist": True, "value:s03/one_water": 0.25, "emission:s03/one_led": 1.0}
    view.channels(state, {}, materials, local, hidden, None)

    def index(channel):
        return view.ids[view.targets[channel][0]["ref"]]

    assert not hidden[index("s03/one_mist")]
    assert hidden[index("s05/one_mist")]
    assert local[index("s03/one_water"), 2, 2] == pytest.approx(0.25)
    assert hidden[index("s05/one_water")]
    assert materials["Extra0_slot1"][1] == [0.5, 0.2, 0.1]
    assert materials["Extra1_slot1"][1] == [0.0] * 3
    assert len(state) == 3


@pytest.mark.parametrize(
    "fault", ["missing", "body", "slot", "material", "hidden", "default", "actor", "scale", "absolute"]
)
def test_invalid_binding_is_rejected(fault):
    desc, doc, picks = _appliance()
    parts = generate(desc, doc, picks)
    panel = parts["panel"]
    channels = panel["channels"]
    if fault == "missing":
        del channels["led"]
    elif fault == "body":
        desc["targets"]["led"]["body"] = "lever"
    elif fault == "slot":
        channels["led"][0]["surfaces"][0][0] = 2
    elif fault == "material":
        del panel["materials"]["1"]
    elif fault == "hidden":
        panel["meshes"][channels["mist"][0]["ref"]]["hidden"] = True
    elif fault == "default":
        panel["defaults"]["visible:mist"] = 0
    elif fault == "actor":
        channels["mist"][0]["ref"] = -1
    elif fault == "scale":
        channels["water"][0]["value"] = "unknown"
    elif fault == "absolute":
        channels["display"][0]["text"]["font"] = "/local/font.ttf"
    with pytest.raises(ValueError):
        check_bindings(desc, {m["name"]: len(m["primitives"]) for m in doc["meshes"]}, parts)


def test_generator_refuses_ambiguous_mesh_and_duplicate_drivers():
    desc, doc, picks = _appliance()
    picks["led"].pop("primitive")
    with pytest.raises(ValueError, match="primitive"):
        generate(desc, doc, picks)
    picks["led"]["primitive"] = 0
    desc["targets"]["led2"] = dict(desc["targets"]["led"])
    picks["led2"] = dict(picks["led"])
    with pytest.raises(ValueError, match="Two independent targets"):
        generate(desc, doc, picks)


def test_rated_light_follows_the_controlled_surface():
    desc, doc, picks = _appliance()
    row = dict(part="panel", body="s04/mobile_panel")
    assert not object_lights(row, desc)
    desc["kit"] = dict(
        light_rows=[dict(target="led", pos=[0.1, 0, 0.8], lm=500, kind="spot", kelvin=2700, spot_deg=75)]
    )
    info = generate(desc, doc, picks)["panel"]
    assert object_lights(row, desc, info)[0]["channel"] == "s04/mobile_led"
    assert not object_lights(dict(part="lever", body="s04/mobile_lever"), desc)
    info["channels"]["glow"] = info["channels"]["display"]
    assert object_lights(row, desc, info)[0]["channel"] == "s04/mobile_led"
    info["channels"]["glow"] = info["channels"]["led"]
    (light,) = object_lights(row, desc, info)
    assert light["parent"] == row["body"]
    assert light["channel"] == "s04/mobile_glow"
    assert light["spot"] == 75
    assert light["power"] > 0


@pytest.mark.parametrize("owner", ["aquarium_tank", "kettle", "lidded_cup"])
def test_renamed_vessel_uses_measured_water_and_heat(owner):
    class LiquidContainer:
        pass

    name = "s04/second"
    device = LiquidContainer()
    water, steam = name + "_water", name + "_steam"
    body = name + ("_tank" if owner == "aquarium_tank" else "_cup")
    device._bind = dict(level=water, steam=steam, opening="mouth")
    device.p, device.s = dict(steam_c=70), dict(closed=False)
    world = SimpleNamespace(frames={"mouth": {"body": body}})
    field = SimpleNamespace(
        static={name: dict(r=0.03, drain=False)},
        s={"c": {name: dict(V=0.1, pos=[0.1, 0.2, 0.3])}},
        temp=lambda _: 88,
    )
    shapes = [dict(name=name, target=water, shape="body", radius=0.03, height=0.07)]
    frame = {"value:" + water: 0.5, "visible:" + steam: True}
    projected = dict(_liquid_ports(world, name, device, field, shapes, frame, {body: owner}))
    assert "visible:" + steam in projected
    assert shapes[-1] == dict(name=name, shape="vapour", top=[0.1, 0.2, 0.3], radius=0.03)
    if owner == "aquarium_tank":
        assert "value:" + water not in projected
        assert frame["value:" + water] == 0.07
    else:
        assert "value:" + water in projected
    assert not dict(_liquid_ports(world, name, device, field, shapes, frame, {body: "other"}))
    assert not dict(_liquid_ports(world, name, device, field, [], frame, {body: owner}))


def test_renamed_radiator_requires_a_real_valve_and_thermal_node():
    class Heater:
        pass

    name = "s05/second"
    device = Heater()
    device._bind = dict(glow=name + "_glow", valve=name + "_radiator_valve")
    device.p = dict(node="room_air")
    assets = {name + "_radiator": "radiator"}
    key = "emission:" + name + "_glow"
    assert key in dict(_installed(None, name, device, {}, assets, {}))
    device.p["node"] = "pan"
    assert key not in dict(_installed(None, name, device, {}, assets, {}))


@pytest.mark.stress
def test_installed_device_signals(tmp_path):
    """Exercise actual installed surface slots without a resident, robot or GPU."""
    from robocare import paths

    root = Path(paths.ASSETS)
    if not (root / "objects").exists():
        pytest.skip("requires the installed object pack")
    rows, ports = [], {}
    for i, file in enumerate(sorted((root / "objects").glob("*/object.json"))):
        desc = json.loads(file.read_bytes())
        if not desc.get("targets"):
            continue
        for part in desc["bodies"]:
            body = f"s03/copy{i}_{part}"
            targets = dict(local_targets(dict(body=body, part=part), desc))
            if targets:
                rows.append([body, file.parent.name, part, ""])
                ports.update({k: v["kind_hint"] for k, v in targets.items()})
    assert ports
    view, scene = _mount(root, rows, _loader(root))
    view.folder, view.picture_cache, view.files = tmp_path, {}, set()
    view.table.update(images={}, image_dirs=[])
    assert ports.keys() <= view.targets.keys()
    # A liquid can have independent level and visibility inputs. Keep
    # both active while toggling just the signal under test.
    support = {
        kind + ":" + k: True if kind == "visible" else 1.0 for k, kind in ports.items() if kind in ("visible", "value")
    }

    def project(key, value):
        local = np.array([row[2] for row in view.table["graph"].values()], float)
        hidden = np.zeros(len(local), bool)
        materials = deepcopy(scene["materials"])
        lights = {row[0]: deepcopy(row) for row in scene["lights"]}
        view.channels({**support, key: value}, lights, materials, local, hidden, None)
        return local, hidden, materials, lights

    changes = {
        "text": ("42", "78"),
        "image": ("off", str(root / "prints/tv_news.png")),
        "visible": (False, True),
        "emission": (0.0, [1.0, 1.0, 0.8, 0.2]),
        "value": (0.25, 1.0),
    }
    for name, kind in ports.items():
        key = kind + ":" + name
        a, b = changes[kind]
        before, hidden0, materials0, _ = project(key, a)
        after, hidden1, materials1, _ = project(key, b)
        for entry in view.targets[name]:
            if entry["kind"] == "light":
                continue
            if kind == "visible":
                i = view.ids[entry["ref"]]
                assert hidden0[i] and not hidden1[i], key
            elif kind == "value":
                i = view.ids[entry["ref"]]
                assert not np.allclose(before[i], after[i]), key
            else:
                assert any(materials0[s[0]] != materials1[s[0]] for s in entry["surfaces"]), key
    for name, links in view.targets.items():
        for entry in links:
            if entry["kind"] == "light":
                key = "emission:" + name
                assert project(key, 0)[3][entry["ref"]][4] == 0
                assert project(key, 1)[3][entry["ref"]][4] > 0
