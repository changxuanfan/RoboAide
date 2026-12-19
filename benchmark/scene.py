"""Build a stand-alone room or HOME with the same object declarations as scene_options.objects."""


LINEUP_ROBOTS = ("stretch3", "tiago_dual", "rby1a", "g1")


def build(scene, *, objects=(), scene_state=None, persona=None, options=None, engine="rm"):
    """Build a live backend. Pass a local room ID on each HOME object."""
    from roboaide import acceleration
    acceleration.configure(engine)
    from roboaide.harness.task import scene_module

    params = dict(options or {})
    params.setdefault("robot", "standin")
    if objects:
        if "objects" in params:
            raise ValueError("Supply objects only once")
        params["objects"] = objects
    if scene != "home":
        for row in params.get("objects", ()):
            if row.get("room", scene) != scene:
                raise ValueError(f"Object belongs to another room: {row.get('room')!r}")
    state = {} if scene_state is None else {"scene_state": scene_state}
    return scene_module(scene).build(persona=persona, options=params, **state)
