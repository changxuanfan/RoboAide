"""Build a stand-alone room or HOME with the same object declarations as scene_options.objects."""

LINEUP_ROBOTS = ("stretch3", "tiago_dual", "rby1a", "g1")
# Options of every scene. The runner applies the second line itself. resident_asleep follows from the role card.
COMMON_OPTIONS = frozenset(
    "robot robot_pose sleep threads depth_threads images objects time lighting_time render_device render_cache".split()
    + "full_home realtime step_wall_us render_cache_gb resident_asleep".split()
)
# lights works in the connected home and in the standalone rooms named here. The others follow the time of day.
SCENE_OPTIONS = dict(
    s01="lite extras speculative walker_docked walker_folded worn_cannula wheelchair_transfer_start mobility_stool_at "
    "overbed_table_setup glasses_setup bedside_setup water_service spilled_tea",
    s02="lights massing gate settled people_snapshot",
    s03="lights resident raining wet_garment joints parcel_service materials_root hdri_file meta_equality",
    s04="lights setup",
    s05="s05_child s05_child_place s05_open_hand",
    s06="setup nursery_service",
    home="lights practice",
)


def check_options(scene, options, *, connected=False):
    """Reject a misspelled or misplaced option before it silently leaves the default in force."""
    known = COMMON_OPTIONS | set(SCENE_OPTIONS[scene].split()) | ({"lights"} if connected else set())
    if unknown := sorted(set(options or {}) - known):
        raise ValueError(f"Unknown options for {scene}: {unknown}; known: {sorted(known)}")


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
    check_options(scene, opt)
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
