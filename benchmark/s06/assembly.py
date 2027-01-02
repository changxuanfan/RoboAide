"""Assemble s06 in local coordinates for the connected apartment."""

import json
import os

from benchmark.composition import (
    ENCLOSURE_STEPS,
    _add,
    _scene,
    _shell_owned,
    _sky_free,
    lights_check,
)


def compose(time="day", **opening):
    from . import room as m

    op = dict(m.DEFAULT_OPENING, time=time, **opening)
    S = m.Scene(op)
    from benchmark.objects.nursery import common  # room.build: spring columns per opening

    common.COLUMNS = op.get("columns", "on") == "on"
    skipped = []
    rows = list(m.layout(**op))
    if hasattr(S, "light_rows"):  # room.build: rows whose values follow a light ("if_lit": the lamp glows)
        S.light_rows = {r["light"]: r for r in rows if "light" in r}
    for row in rows:
        if row.get("step") in ENCLOSURE_STEPS:
            skipped.append(row["step"])
            continue
        if _shell_owned(row):
            skipped.append(f"object {row['name']} ({row['object']}): the shell places the kit fixture of this opening")
            continue
        _add(S, row, skipped)
    S.world, S.attached = m.attach_static(
        S.world, enabled=op.get("soft_decor", "on") == "on"
    )  # room.build: soft goods static on their supports
    look = dict(
        assets=S.looks,
        lights=_sky_free(S.lights),
        textures={k: v for k, v in S.textures.items() if not k.startswith("s06_shell")},
    )
    if getattr(S, "targets", None):  # room.build: the lamp shades' glow targets (emission:<light>_glow)
        look["targets"] = dict(S.targets)
    st = {}
    sf = os.path.join(m.DATA, "room_state.json")
    if op.get("roomstate", "settled") == "settled" and os.path.exists(
        sf
    ):  # adapter.apply_room_state: the room's settled poses (default opening)
        st = {jn: q for jn, q in json.load(open(sf)).get("default", {}).items() if len(q) in (1, 7)}
    return dict(
        reserved_instances=set(getattr(S, "used", {})),
        scene=_scene(S),
        look=look,
        qinit=dict(S.qinit),
        gaps=[],
        skipped=skipped,
        cameras=S.cameras,
        settled=st,
        devices=dict(S.devices),
        device_module="benchmark.objects.nursery",
        lights=lights_check("s06", look, op.get("lights")),
        bindings=list(S.bindings),
        frames=dict(S.frames),  # bindings.make(model, data, scene) reads these
        light_rows=sorted(getattr(S, "light_rows", {}) or {}),
    )
