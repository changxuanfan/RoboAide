"""Run a room opening directly on the apartment model, before its only settling pass."""

import mujoco
import numpy as np


def layout(task):
    from benchmark.home import people
    from benchmark.home.openings.starts import xyz

    room = task.scene
    options = task.meta["scene_options"]
    posture = task.role["posture"]
    if room in ("s01", "s02", "s04"):
        cast = {"old_person": f"{room}/{posture}"}
    elif room == "s03":
        who, key = options["resident"].split("/", 1)
        cast = {who: f"{room}/{key}"}
    elif room == "s05":
        place = options["s05_child_place"]
        gesture = "stand_rx" if options.get("s05_open_hand") else "stand"
        gesture = people.CHILD_SUPPORTS.get(place, (gesture,))[0]
        cast = {"child": f"s05/{gesture}@{place}"}
    elif room == "s06":
        from benchmark.s06.family import cast as family

        members = family(options["nursery_service"], posture, options["setup"], {"id": "mother"})
        cast = {"mother": "s06/" + posture.removeprefix("nursery_")}
        if "baby" in members:
            cast["baby"] = "s06/changing" if posture.endswith("changing_rx") else "s06/crib"
    else:
        raise ValueError("Expected a single-room request")
    people.resolve(cast)
    return cast, dict(robot=options["robot"], robot_pose=xyz(room, options["robot_pose"]))


class RoomOpening:
    """A short-lived view of the live apartment for room-local service hooks."""

    def __init__(self, backend, room):
        from types import SimpleNamespace

        from benchmark.shared.care import ResidentPort
        from robocare.room_view import RoomView

        from .adapter import ROOM_PREFIXES
        from .bindings import shared_fixtures
        from .openings.starts import ROOMS

        self.home = backend
        self.scene_id = room
        self.room_origin = ROOMS[room]["origin"]
        prefix = self.prefix = ROOM_PREFIXES[room]
        self.model, self.data = backend.model, backend.data
        if prefix:
            shared = (*shared_fixtures(room), "wheelchair", "p", "mc", "ma", "mb")
            self.model = RoomView(backend.model, prefix, shared)
            self.data = self.model.data_view(backend.data)
        self.resident = ResidentPort(backend.resident)
        self.objects = {k.removeprefix(prefix): v for k, v in backend.objects.items() if k.startswith(prefix)}
        self.aabb = backend.aabb  # bedroom uses the apartment frame
        self.sim = SimpleNamespace(
            behaviors={k.removeprefix(prefix): v for k, v in backend.sim.behaviors.items() if k.startswith(prefix)}
        )
        if room == "s06":
            from benchmark.s06.adapter import _carried_rows

            self.cargo = {host: (host, *_carried_rows({}, host)) for host in ("laundry_hamper", "care_cart")}

    def layout_joints(self):
        for name, joint in self.home.layout_joints():
            if name.startswith(self.prefix):
                yield name.removeprefix(self.prefix), joint

    def set_switch(self, name, state):
        self.home.set_switch(self.prefix + name, state)


def build(task, options):
    from benchmark.scene import check_options
    from robocare.resident.body_model import anny_session

    from . import adapter

    room = task.scene
    check_options(room, options, connected=True)
    cast, home_options = layout(task)
    home_options["robot"] = options.get("robot", home_options["robot"])
    openings = {room: {k: options[k] for k in ("wet_garment", "walker_folded") if k in options}}
    home_options.update(
        {k: options[k] for k in ("threads", "depth_threads", "images", "sleep", "time", "lights") if k in options}
    )
    with anny_session():
        b = adapter.build_layout(room, cast, home_options, openings=openings, local_start=True)
    if options.get("wet_garment"):
        from benchmark.objects.lounge import flexcloth

        if not flexcloth.after_compile(b.model, "s03/"):
            raise ValueError("Missing wet flex")
    if options.get("walker_folded"):
        from benchmark.s01.adapter import fold_walker

        fold_walker(b.model, b.data)
        b.info["walker_folded"] = True
    b.room_setup = room
    return b


def stage(b, init, realized, C, before_settle=None):
    from robocare.harness import service

    from . import adapter
    from . import room as home

    m, d = b.model, b.data
    room = b.room_setup
    view = RoomOpening(b, room)
    initial = d.qpos.copy()
    policies = m.tree_sleep_policy.copy()
    settings = dict(init)
    hat = settings.pop("worn_hat", None)
    for section in ("switches", "behaviours", "liquids"):
        if section in settings:
            settings[section] = {view.prefix + key: value for key, value in settings[section].items()}
    if b.light_time in ("day", "morning"):
        b.lamps_on_by_day(settings.get("switches", {}), room=room)
    b._apply_settings(settings, realized, C, keep_lighting=True)
    if hat is not None:
        view.resident.wear_hat_now(hat)
    mujoco.mj_forward(m, d)
    setup = service.prepare(view, init, realized)
    if "offered_pose" in setup:
        b.home["people"]["old_person"]["body"] = b.resident.body
    # Moved roots must settle under gravity. All edits above already address the final model.
    changed = np.flatnonzero(np.logical_or.reduceat(d.qpos != initial, m.jnt_qposadr))
    keep = [m.body(m.jnt_bodyid[j]).name for j in changed]
    keep.extend(
        m.body(int(np.flatnonzero(m.body_treeid == tree)[0])).name
        for tree in np.flatnonzero(m.tree_sleep_policy != policies)
    )
    if "walker_folded" in b.info:
        keep.append("walker_cross_frame")
    mujoco.mj_forward(m, d)
    if before_settle is not None:
        before_settle(b)
    b.sleep = b.sleep_on_start
    b.info["sleeping"] = (
        home.asleep_except(m, d, [], keep_awake=adapter.awake(b.home["people"], setup) + keep) if b.sleep else 0
    )
    b.info["sleep"] = b.sleep
    duration = float(setup.get("settle_s", C.get("settle_s")))
    for _ in range(round(duration / b.dt)):
        b.step()
    b.resident.mark_start()
    for member in b.members:
        member.R.mark_start()
    b.mark_initial()
    opening = service.resolve(room, init["service"])
    if opening.calibrate_hand:
        service.warm_g1(b)
    if opening.begin_capture is not None:
        opening.begin_capture(b, setup)
    b.drain_events()
    b.info["local_service"] = init["service"]
