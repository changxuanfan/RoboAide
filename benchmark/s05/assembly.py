"""Assemble s05 in local coordinates for the connected apartment."""

from benchmark.composition import (
    ENCLOSURE_STEPS,
    _add,
    _force_on,
    _scene,
    _shell_owned,
    lamp_row,
    lights_check,
    spec_lights,
)


def compose(time="day", posture="absent", adult=False, lights=None):
    from . import room as m

    S = m.Scene()
    S.posture = posture  # room.build: the opening's posture
    skipped = []
    for row in m.layout(posture=posture, time=time, adult=adult):
        if row.get("step") in ENCLOSURE_STEPS:
            skipped.append(row["step"])
            continue
        if _shell_owned(row):
            skipped.append(f"object {row['name']} ({row['object']}): the shell places the kit fixture of this opening")
            continue
        _add(S, row, skipped)
    if lights == "all_on":
        _force_on(S.lights, spec_lights("s05"))
    look = dict(assets=S.looks, lights=[L for L in (lamp_row(r, time) for r in S.lights) if L])
    if hasattr(m, "lamp_targets"):  # room.build: each lamp's glow targets (the Lamp behaviours drive them)
        look["targets"] = m.lamp_targets({r.get("name") for r in m.layout(posture=posture, time=time, adult=adult)})
    return dict(
        reserved_instances=set(getattr(S, "used", {})),
        scene=_scene(S),
        look=look,
        qinit=dict(S.qinit),
        gaps=[],
        skipped=skipped,
        cameras=S.cameras,
        lights=lights_check("s05", look, lights),
        bindings=list(S.bindings),
        frames=dict(S.frames),
    )  # the adapter's World rows (benchmark/home/bindings.py)
