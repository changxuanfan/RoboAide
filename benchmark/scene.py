"""Build a stand-alone room or HOME with the same object declarations as scene_options.objects."""

LINEUP_ROBOTS = ("stretch3", "tiago_dual", "rby1a", "g1")


def world_pose(backend, pose):
    """Map an absolute room position or free pose once. Displacements are already in world axes."""
    origin = getattr(backend, "room_origin", None)
    if origin is None:
        return pose
    x, y, *rest = pose
    return (x + origin[0], y + origin[1], *rest)


def scene_options(scene, options, *, prefixes=None):
    """Normalize shared options before constructing a room, including direct adapter calls."""
    from robocare.harness.config import IMAGE_MODES, PROXY_SCENES
    from robocare.layout.placements import placement_names

    opt = dict(options or {})
    if "objects" in opt:
        placement_names(scene, opt["objects"], prefixes)
    mode = opt.get("images")
    if mode is None:
        opt.pop("images", None)
    elif mode not in IMAGE_MODES or mode == "mujoco_proxy" and scene not in PROXY_SCENES:
        raise ValueError(f"Unknown image backend {mode!r} for {scene}")
    if "lighting_time" in opt:
        if "time" in opt and opt["time"] != opt["lighting_time"]:
            raise ValueError("Conflicting time and lighting_time")
        opt["time"] = opt.pop("lighting_time")
    return opt


def build(scene, *, objects=(), scene_state=None, persona=None, options=None, engine="rm"):
    """Build a live backend. Pass a local room ID on each HOME object."""
    from robocare import acceleration

    acceleration.configure(engine)
    from robocare.harness.task import scene_module

    params = dict(options or {})
    params.setdefault("robot", "standin")
    if objects:
        if "objects" in params:
            raise ValueError("Supply objects only once")
        params["objects"] = objects
    state = {} if scene_state is None else {"scene_state": scene_state}
    return scene_module(scene).build(persona=persona, options=params, **state)
