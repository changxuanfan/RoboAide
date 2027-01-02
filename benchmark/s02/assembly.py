"""Assemble s02 in local coordinates for the connected apartment."""

import json
import os

from benchmark.composition import (
    ENCLOSURE_STEPS,
    _add,
    _force_on,
    _scene,
    _shell_owned,
    _sky_free,
    lights_check,
    spec_lights,
)


def compose(time="day", opening="empty", lights=None, drop_objects=()):
    """drop_objects: layout objects left out (the old person's one chair is S01's: S02's chair rows of his openings)."""
    from . import room as m

    S = m.Scene()
    skipped = []
    for row in m.layout(opening=opening, massing=False, gate=False):
        if row.get("step") in ENCLOSURE_STEPS:
            skipped.append(row["step"])
            continue
        if _shell_owned(row):
            skipped.append(f"object {row['name']} ({row['object']}): the shell places the kit fixture of this opening")
            continue
        if row.get("object") in drop_objects:
            skipped.append(
                f"object {row.get('name') or row['object']}: the old person's one wheelchair is S01's (moved here)"
            )
            continue
        _add(S, row, skipped)
    if lights == "all_on":
        _force_on(S.lights, spec_lights("s02"))
    look = m.make_look(S, time)
    look = dict(
        assets=look["assets"],
        lights=_sky_free(look["lights"]),
        targets=look.get("targets", {}),
        state0=look.get("state0", {}),
    )
    st = {}
    sf = getattr(m, "SETTLED_FILE", None)
    if sf and os.path.exists(sf):  # the room's settled poses of this opening ({joint: [qpos0 then, settled qpos]})
        st = json.load(open(sf, encoding="utf-8")).get(opening, {})
    return dict(
        reserved_instances=set(getattr(S, "used", {})),
        scene=_scene(S),
        look=look,
        qinit={},
        gaps=[],
        skipped=skipped,
        cameras=S.cameras,
        settled=st,
        lights=lights_check("s02", look, lights),
        light_names=[L.get("name") for L in S.lights if isinstance(L, dict)],
    )
