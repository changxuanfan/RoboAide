"""Assemble s04 in local coordinates for the connected apartment."""
import json
import os
import re

from benchmark.composition import (
    HOME_SHELL,
    LEGACY_BATH_DOOR,
    _add,
    _scene,
    _shell_owned,
    _sky_free,
    bath_door_owner,
    home_shell_available,
    lights_check,
)
from roboaide import paths

S04_DROP_OBJECTS = {"room_shell_shower", "room_shell", LEGACY_BATH_DOOR}


# The old person is one person with one wheelchair: S04's layout places its own empty chair and cushion in every
# opening (zone resident); the home drops them until S04 gates them by opening and the home wires him into S04 (people.py).
S04_HOME_SKIP = ("wheelchair_pad_offset", "wheelchair_cushion")


def compose(time="day", opening="wheelchair", lights=None, plan_cut=None):
    from . import room as m
    S = m.Scene(meta_equality=True)
    S.state = "wheelchair"
    skipped, gaps = [], []
    door_owner, door_obj = bath_door_owner()
    for row in m.layout()["rows"]:
        if row.get("name") == "bath_door" and row.get("object") and door_owner != "s04":
            skipped.append(f"object bath_door ({row['object']}): the bath door is S01's {door_obj} in home mode")
            continue
        if row.get("object") in S04_DROP_OBJECTS:
            skipped.append(f"object {row.get('name') or row['object']} ({row['object']}): S01's room_shell and bath door are S01's, placed by S01")
            continue
        if "xml" in row and 'name="floor' in row["xml"] and not home_shell_available():
            skipped.append("xml floor boxes (S01's floor plane is the floor in home mode)")
            continue
        if _shell_owned(row):
            skipped.append(f"object {row['name']} ({row['object']}): the shell places the kit fixture of this opening")
            continue
        if row.get("object") in S04_HOME_SKIP and "resident_only" not in row:     # fallback until S04's resident_only flag is merged
            skipped.append(f"object {row.get('name') or row['object']} ({row['object']}): the old person's one wheelchair is S01's; "
                           "S04's copy is dropped in home mode (home skip list, until S04 gates it by opening)")
            continue
        _add(S, row, skipped)
    for prefix, a in S.used.items():                     # room.build: published actuators (the folding reacher's magnet)
        if a.name in getattr(m, "META_ACTUATED", ()) and a.meta.get("actuator"):
            S.actuator += a.meta["actuator"].replace("{P}", prefix + "_")
    S.world, S.softfix_attached = m.attach_static(S.world)   # room.build: soft goods static on their supports (data/soft.json)
    n_ctx = len(re.findall(r'<geom\b[^>]*\bname="shell_ctx_[^"]*"[^>]*/>', S.world))
    if n_ctx:                                            # shell_standin's "S01 beyond the slider" context box (render-only floor, walls,
        # wainscot, ceiling at S04-local x 3.7..6.1): in the home it stands inside S01 and the living room (S03's diag_sw camera saw
        # only its wall); S04's own floor boxes, walls and wall niche stay (the home shell builds no floor or niche for S04)
        S.world = re.sub(r'<geom\b[^>]*\bname="shell_ctx_[^"]*"[^>]*/>', "", S.world)
        skipped.append(f"{n_ctx} shell_standin context geoms (S01 beyond the slider): the home has S01 itself")
    # S04's own enclosure (shell_standin, from S04's shell.json) is the bath's interior in home mode, clipped to the bath layer box
    # (benchmark/home/shell/bath.py); room_shell_home is cut back by the same box
    from benchmark.home.shell import bath
    box = bath.layer_box()
    S.world, clip = bath.clip_standin(S.world, box, plan_cut=plan_cut)
    skipped.append(f"S04 standin clipped to the bath layer box {box['depth']}: {clip['clipped']} clipped, {clip['dropped']} dropped, "
                   f"{clip['kept']} unchanged")
    if clip.get("missing_body"):
        gaps.append("S04's standin body room_shell not found: the bath interior surfaces are missing in home mode")
    if home_shell_available():
        why = bath.stale(json.load(open(os.path.join(paths.object_dir(HOME_SHELL), "object.json"), encoding="utf-8")), box)
        if why:
            gaps.append(why + " (the room's home shell must be rebuilt)")
    for entry in S.looks:
        if entry["body"] == getattr(m, "CEILING_BASE", None):
            from roboaide.physics.asset import Asset
            entry.update(Asset("ceiling_lamp_diffuser").look_entry(m.CEILING_BASE, entry["part"]))
    try:
        from roboaide.physics import selfcollide
        params = selfcollide._geom_params(S.world)
        S.contact += m._pair(params, *m.SOAP_PAIR)
    except Exception as e:
        gaps.append(f"soap pair contact not added: {e}")
    look = m.lighting(S.looks, time, lights) if lights else m.lighting(S.looks, time)
    look = dict(assets=look["assets"], lights=_sky_free(look["lights"]), targets=look.get("targets", {}), state0=look.get("state0", {}))
    if getattr(S, "shell_finishes", None):               # room.build: the standin's kit finishes (travertine, marble, limestone, glass)
        from benchmark.s04.devices import shell_standin
        try:
            look["textures"] = shell_standin.textures(S.shell_finishes)
        except (OSError, KeyError) as e:
            gaps.append(f"S04 shell finish textures not bound: {e}")
    st = {}
    try:
        st = (json.load(open(m.SETTLED)) if os.path.exists(m.SETTLED) else {}).get(opening, {})
    except Exception:
        pass
    if not home_shell_available():
        gaps.append("S04 is built on room_shell_shower (its variant of S01's room_shell with the shower slot); home mode places S01's own "
                    "room_shell, so the variant's differences (drain slot, its floor boxes) are not in the home; S01's floor plane closes the slot")
    return dict(scene=_scene(S), look=look, qinit={}, gaps=gaps, skipped=skipped, cameras={}, settled=st, lights=lights_check("s04", look, lights))
