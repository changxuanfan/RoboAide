"""Assemble s01 in local coordinates for the connected apartment."""
import os
import re

from benchmark.composition import HOME_SHELL, S01_HOME_DROP, bath_door_owner, home_shell_available, lights_check
from roboaide import paths


def compose(time="day", state="lying", lights=None, plan_cut=None):
    """S01 as its build() makes it (default opening: lying, lite off, TV on), row for row, with one exception: the `corridor` row, the
    stand-in corridor that S01's single-room mode puts outside its north wall, lies in the home's living room and kitchen; in home
    mode the shell builds what is outside S01's walls, so that row is left out. Nothing inside S01 changes."""

    from benchmark.s01 import room
    from roboaide.render import presets
    S = room.Scene(meta_equality=True)
    preset = lights                                       # the task-opening light preset (the name `lights` is reused below)
    S.state, S.lite = state, False
    skipped = []
    variant = home_shell_available()
    door_owner, door_obj = bath_door_owner()
    for row in room.layout(state=state, lite=False, tv_on=True, walker_folded=False, worn_cannula=False):
        if row.get("object") in S01_HOME_DROP:
            skipped.append(f"object {row['object']}: S01's single-room corridor (outside its walls; the shell builds the living room)")
            continue
        if door_owner != "s01" and row.get("name") == "bath_door" and row.get("object"):
            skipped.append(f"object bath_door ({row['object']}): the bath door is {door_owner.upper()}'s {door_obj} in home mode")
            continue
        if door_owner != "s01" and "xml" in row and '"bath_door_' in row["xml"]:
            # S01's xml rows naming its slider (the pull/damper actuators beside the entry door's closer): those elements only
            xml, n = re.subn(r'<[a-z]+\b[^<>]*"bath_door_[^"]*"[^<>]*/>', "", row["xml"])
            skipped.append(f"{n} xml element(s) of S01's bath slider ({row.get('into', 'xml')}): the bath door is {door_owner.upper()}'s")
            if not xml.strip():
                continue
            row = dict(row, xml=xml)
        if variant and row.get("object") == "room_shell":
            plan = plan_cut and os.path.exists(os.path.join(paths.object_dir(HOME_SHELL + "_plan"), "object.json"))
            row = dict(row, object=HOME_SHELL + "_plan" if plan else HOME_SHELL)       # plan renders: walls cut at the plan height
            skipped.append(f"room_shell -> {HOME_SHELL} (home mode: the bath window cut, the S04 floor look)")
        if variant and "xml" in row and 'name="floor"' in row["xml"] and 'type="plane"' in row["xml"]:
            # the infinite plane would close S04's drain slot: the same geom (name, group, friction, top at z 0) as a box over S01's own
            # room (x -2.0..2.2, y -2.9..2.9); the bath's floor is S04's floor boxes (x -5.5..-2.0) with the slot
            xml = re.sub(r'type="plane" pos="[^"]*" size="[^"]*"', 'type="box" pos="0.1 0 -0.05" size="2.1 2.9 0.05"', row["xml"])
            assert 'type="box"' in xml, row["xml"]
            row = dict(row, xml=xml)
            skipped.append("S01's floor plane -> the same geom as a box over S01's room (the S04 drain slot stays open)")
        S.add(row)
    decor_textures = {}
    try:                                                 # S01's decor (benchmark/s01/decor.py), as room.build_room adds it:
        from benchmark.s01 import (
            decor as s01_decor,  # code-built mural, wainscot, rail, pinboard, painting + their textures
        )
    except ImportError:
        s01_decor = None
    if s01_decor is not None:
        d_assets, d_world = s01_decor.xml()
        S.mesh += d_assets
        S.world += d_world
        decor_textures = s01_decor.textures()
        skipped.append(f"S01 decor added as build_room adds it ({len(decor_textures)} textures)")
    lights = [dict(pos=(x, y, room.H - 0.06), size=(0.3, 0.3), power=p, color=(1.0, 0.95, 0.88)) for (x, y), p in zip(room.LAMPS, (55, 40))]
    look = dict(lights=lights, ambient=0.0, assets=S.looks, exposure=0.8, hidden=room.quilt_hidden(state, room.STATES[state][1]))
    look["sun"] = dict(dir=(0.35, 0.80, -0.48), strength=4.0, color=(1.0, 0.93, 0.82), angle=1.0)
    look = presets.s01_look(look, "standard", time=time)
    look.pop("backdrop", None)                           # no projected backdrop in the home
    if decor_textures:
        look.setdefault("textures", {}).update(decor_textures)
    if preset == "all_on":
        from benchmark.s01.devices import lights as s01_lights
        look.setdefault("state0", {}).update(s01_lights.visual_state("all_on"))
    return dict(scene=dict(assets=S.mesh, world=S.world, contact=S.contact, equality=S.equality, actuator=S.actuator),
                look=look, qinit={}, gaps=[], skipped=skipped, cameras={}, build=dict(info=S.info, used=S.used), lights=lights_check("s01", look, preset))
