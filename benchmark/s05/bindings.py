"""Child room devices and calibration."""


def bind(m, d, loc, ctx):
    """S05's Scene bindings plus what its room.build adds with the shell: room.wiring_bindings (a BistableRocker per shell rocker, a
    Lamp per light, the bed wall lamp's own rocker), checked against the joints the room sees."""
    from copy import deepcopy

    from roboaide.room_view import HIDDEN

    from . import room
    B = list(loc.get("bindings", []))
    if not ctx.get("home"):
        from benchmark.common import device_rows
        from roboaide.behaviors.devices import bindings_window
        if loc.get("shell") is not None:
            B += [row for row, _ in bindings_window(m, "shell_win_s05_s", name="win_s05_s")]
        return device_rows(B), loc.get("frames", {}), {}
    if hasattr(room, "wiring_bindings"):
        seen = "".join(f'name="{m.joint(i).name}"' for i in range(m.njnt) if not m.joint(i).name.startswith(HIDDEN))
        B += room.wiring_bindings(ctx.get("wiring"), seen)
    # The room applies its calibration after adding wiring. Adopt the small rocker
    # forces, radio listener and dial without retuning unrelated keys, bolts or detents.
    tuned = room.tune_bindings(deepcopy(B))
    fixes = {row["name"]: row for row in tuned if row["name"] in room.ROCKER_TORQUE}
    original = {row["name"] for row in B}
    B = [fixes.get(row["name"], row) for row in B]
    additions = {("S05Radio", "radio"), ("CoupledJoints", "radio_dial")}
    B.extend(row for row in tuned if (row["type"], row["name"]) in additions and row["name"] not in original)
    from benchmark.common import device_rows
    return device_rows(B), dict(loc.get("frames", {})), {}
