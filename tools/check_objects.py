"""Exercise portable objects in isolated models, or in a specified room.

Run python -m tools.check_objects --help from the source tree with the asset pack installed.
"""

import argparse
import json
from pathlib import Path

ROOMS = tuple(f"s0{i}" for i in range(1, 7))


def isolated(files):
    import mujoco
    import numpy as np

    from benchmark.objects import bind, place
    from robocare.behaviors import World
    from robocare.physics.model import build
    from robocare.render.gl_devices import Registry

    total = active = 0
    for path in files:
        for fixed in (False, True):
            name = path.parent.name
            try:
                scene = dict(world="", assets="", look=dict(assets=[]))
                place(scene, [dict(object=name, name="probe", fixed=fixed)])
                model, data = build(scene)
                rows, frames, fields = bind(scene, ([], {}, {}))
                world = World(model, data, rows, frames, fields)
                Registry(model, scene["look"].get("object_displays", {}), {})
                for part in scene["look"]["assets"]:
                    model.body(part["body"])
                    if not Path(part.get("blend") or part["file"]).is_file():
                        raise FileNotFoundError(part)
                # Exercise the real solver away from room fixtures. No floor is assumed.
                for _ in range(12):
                    mujoco.mj_step(model, data)
                    world.step()
                if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                    raise ArithmeticError("Non-finite pose or velocity")
                for code in ("BADQPOS", "BADQVEL", "BADQACC"):
                    if data.warning[getattr(mujoco.mjtWarning, "mjWARN_" + code)].number:
                        raise ArithmeticError(code)
                total += 1
                active += bool(rows)
            except Exception as exc:
                raise RuntimeError(f"{name} fixed={fixed}") from exc
    return dict(models=total, with_devices=active)


def transfer(scene, engine):
    from benchmark.scene import build
    from robocare.render.gl_devices import prepare

    # Keep fixtures isolated from the task opening. A separate interaction
    # test moves the door, including in every room of the connected model.
    rooms = ROOMS if scene == "home" else (scene,)
    assets = (
        "fridge_freezer_integrated",
        "microwave_builtin",
        "radio",
        "overbed_table",
        "kitchen_scale_dial",
        "kettle",
        "oven_builtin",
        "tv_wall_55",
        "remote_tv",
        "bottle_warmer",
        "ac_tower_round",
        "remote_ac_wall",
        "dishwasher_integrated",
        "rice_bin_lever",
        "steriliser",
        "cool_mist_humidifier",
        "desk_lamp",
        "rice_cooker_cream",
        "rice_cooker_pot",
        "water_bottle",
        "wet_wipes",
        "tissue_box",
        "intercom_monitor",
        "nursing_glider",
        "filter_jug",
        "forehead_thermometer",
        "fan_heater",
        "watering_can_plastic_3l",
        "lamp_bedside",
        "night_light_moon",
        "wheelchair",
        "lamp_floor",
        "apple",
    )
    links = {
        "remote_tv": {"pair": "probe_tv_wall_55"},
        "remote_ac_wall": {"pair": "probe_ac_tower_round"},
        "rice_cooker_cream": {"pot": "probe_rice_cooker_pot"},
    }
    objects = [
        dict(
            object=asset, name="probe_" + asset, fixed=True, xy=[3 * i, 20.0 + 5 * j], room=room, **links.get(asset, {})
        )
        for j, room in enumerate(rooms)
        for i, asset in enumerate(assets)
    ]
    b = build(scene, engine=engine, objects=objects, options={"threads": 4, "images": "mujoco"})
    worlds = b.sim.rooms if scene == "home" else {scene: b.sim}
    reg = prepare(b.model, scene, {"object_displays": b.scene_look["object_displays"]})
    for room, w in worlds.items():
        if room not in rooms:
            continue
        prefix = (room + "/" if scene == "home" and room != "s01" else "") + "probe_"
        fridge = prefix + "fridge_freezer_integrated"
        assert fridge in w.behaviors
        assert fridge + "_display" in b.scene_look["targets"]
        assert any(key == "text:" + fridge + "_display" for key, *_ in reg.mounts)
        assert any(part["body"] == fridge + "_housing" for part in b.scene_look["assets"])
        assert (
            w.behaviors[prefix + "remote_ac_wall_remote"].p["channel"]
            == w.behaviors[prefix + "ac_tower_round_ac"].p["channel"]
        )
        assert w.behaviors[prefix + "remote_tv"].p["channel"] == w.behaviors[prefix + "tv_wall_55"].p["channel"]
        assert b.model.actuator(prefix + "overbed_table_table_lift_hold").id >= 0
        b.data.joint(fridge + "_door_l").qpos[0] = 0.25
    import mujoco

    mujoco.mj_forward(b.model, b.data)
    for _ in range(12):
        b.step()
    for room in rooms:
        fridge = (room + "/" if scene == "home" and room != "s01" else "") + "probe_fridge_freezer_integrated"
        assert worlds[room].behaviors[fridge].s["light"]
        assert "text:" + fridge + "_display" in worlds[room].visual_state
    assert not b.unstable
    return dict(scene=scene, rooms=len(rooms), instances=len(objects))


def catalogue(scene, engine):
    """Stress name scoping with one instance of every asset in the same model."""
    import numpy as np

    from benchmark.scene import build
    from robocare import paths

    files = sorted(Path(paths.OBJECTS).glob("*/object.json"))
    if not files:
        raise ValueError("Install the asset pack first")
    # Large external test grid, deliberately separate from residents and fixtures.
    placements = [
        dict(
            object=f.parent.name,
            name=f"check{i}",
            fixed=True,
            z=2.0,
            xy=[40.0 + (i % 45) * 17.0, 40.0 + (i // 45) * 17.0],
            room=ROOMS[i % len(ROOMS)] if scene == "home" else scene,
        )
        for i, f in enumerate(files)
    ]
    backend = build(scene, engine=engine, objects=placements, options={"threads": 4, "images": "mujoco"})
    visible = {part["body"] for part in backend.scene_look["assets"]}
    for item, file in zip(placements, files, strict=True):
        prefix = item["room"] + "/" if scene == "home" and item["room"] != "s01" else ""
        for key, part in json.loads(file.read_bytes())["bodies"].items():
            name = prefix + item["name"] + "_" + key
            backend.model.body(name)
            if part.get("visual") and name not in visible:
                raise ValueError(f"Missing look for {name} in {file.parent.name}")
    for _ in range(12):
        backend.step()
        if backend.unstable or not all(np.isfinite(a).all() for a in (backend.data.qpos, backend.data.qvel)):
            raise ArithmeticError("Unstable scene")
    return dict(
        scene=scene,
        instances=len(files),
        bodies=backend.model.nbody,
        geoms=backend.model.ngeom,
        state_hash=backend.state_hash(),
    )


def main():
    from robocare import acceleration, paths

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=acceleration.ENGINES, default="rm")
    parser.add_argument("--scene", choices=(*ROOMS, "home"), help="Run a transfer test instead of isolated models")
    parser.add_argument("--catalogue", action="store_true", help="Add every installed asset to the specified scene")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Shard index must be in [0, shards)")
    acceleration.configure(args.engine)
    if args.catalogue and not args.scene:
        parser.error("--catalogue requires --scene")
    if args.scene:
        check = catalogue if args.catalogue else transfer
        result = check(args.scene, args.engine)
    else:
        files = sorted(Path(paths.OBJECTS).glob("*/object.json"))[args.shard :: args.shards]
        if not files:
            parser.error("No matching objects. Check the installed pack and shard count.")
        result = isolated(files)
    print(json.dumps(dict(engine=args.engine, **result)))


if __name__ == "__main__":
    main()
