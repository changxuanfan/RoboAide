"""Shared scene export and display inputs for the two camera backends."""
from . import DEFAULT_RENDER_CACHE
from .export import Exporter


def screen_images(state):
    """Resolve recorded device image keys without changing literal text or the caller's state."""
    from .device_screens import resolve_screen
    return {k: resolve_screen(v) if k.startswith("image:") and isinstance(v, str) else v for k, v in state.items()}


def daylight_scene(look):
    from roboaide.render.presets import daylight
    look = daylight(look or {})
    if look.get("state0"):
        look = dict(look, state0=screen_images(look["state0"]))
    return look


def prepare_scene(model, folder, look):
    exp = Exporter(model)
    look = daylight_scene(look)                            # daytime: the physical sun and sky of one site and time (presets.daylight)
    try:                                              # bodies on a free joint (they can be carried): the render process gives their
        import mujoco  # linked models shadow twins up front (blender_worker.force_instancing)
        free = {int(model.jnt_bodyid[j]) for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}
        moving = set()
        for b in range(1, model.nbody):                # a free body and everything attached below it (parts that move with it)
            p = b
            while p > 0 and p not in free:
                p = int(model.body_parentid[p])
            if p > 0:
                moving.add(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "")
        look = dict(look, free_bodies=sorted(moving))
    except Exception:
        pass
    # Workers and their shard builders need the same library directory until this client exits.
    machine = dict(look.get("machine") or {})
    machine["cache_dir"] = machine.get("cache_dir") or str(DEFAULT_RENDER_CACHE)
    exp.write_static(folder, dict(look, machine=machine))
    return exp, machine
