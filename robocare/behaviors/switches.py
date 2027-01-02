"""Wall rockers and the lamps they switch, at the start of a scene.

A Lamp is lit when its rocker switches are on (several combine by XOR, two-way switching). The look a scene is built with says which
lamps start lit (by day every lamp; at night the room's presets; lights=all_on every light). The rockers must start on the side that
gives that state, so the visible switch, the lamp the behaviours compute and the picture agree.

    put_rocker(model, data, rocker, on)             one rocker to its on / off side (joint at that limit, spring and state with it)
    lamp_rockers(sim, lamp)                         names of the rockers a Lamp follows ([] when it is not switched by rockers only)
    lamps_follow(sim, model, data, want, skip=())   turn rockers so each Lamp's state is want(lamp) (None: leave it); returns the changes
    look_lamp_state(look, lamp)                     whether a look starts a Lamp's light lit (None: the look does not say)
"""

from robocare.physics import materials
from robocare.physics import speed as _speed


def put_rocker(model, data, rocker, on):
    """Puts a BistableRocker behaviour on its on (True) or off side: the joint goes to the limit on that side, and the behaviour's state
    and the spring's rest point change with it (as after being pressed over)."""
    j = model.joint(rocker._bind["joint"]).id
    hi = bool(on) == (rocker.p["on_side"] == "hi")
    data.qpos[int(model.jnt_qposadr[j])] = model.jnt_range[j][1 if hi else 0]
    data.qvel[int(model.jnt_dofadr[j])] = 0.0
    materials.spring_writer(model, j)(rocker._spring(hi))  # damping follows the spring (materials.spring_damping)
    rocker.s.update(on=bool(on), _hi=hi, _armed=True)
    _speed.wake(model, data, [int(model.body_treeid[model.jnt_bodyid[j]])])


def lamp_rockers(sim, lamp):
    """The rockers (BistableRocker behaviour names) a Lamp's switch input reads, in binding order; [] when it has none or reads
    anything else too (a door contact of a cabinet light)."""
    sw = lamp._bind.get("switch") or []
    srcs = [
        s.rsplit(".", 1)[0]
        for s in ([sw] if isinstance(sw, str) else (list(sw.values()) if isinstance(sw, dict) else sw))
    ]
    rockers = [r for r in srcs if type(sim.behaviors.get(r)).__name__ == "BistableRocker"]
    return rockers if rockers and len(rockers) == len(srcs) else []


def rockers_on(sim, rockers):
    """The lamp state the rockers give (XOR of their on states)."""
    return sum(bool(sim.behaviors[r].s.get("on")) for r in rockers) % 2 == 1


def lamps_follow(sim, model, data, want, skip=()):
    """Turns rockers so that every rocker-switched Lamp's state is want(lamp) (True / False; None leaves the lamp as it is). A lamp whose
    state differs has its first rocker turned over (two-way pairs: one side). Lamps whose rockers are in skip are left. Lamps sharing a
    rocker are taken in order, each checked after the earlier ones. Returns [(rocker, new on state, old on state)] in the order made."""
    out = []
    for lamp in [b for b in sim.behaviors.values() if type(b).__name__ == "Lamp"]:
        w = want(lamp)
        rockers = lamp_rockers(sim, lamp)
        if w is None or not rockers or any(r in skip for r in rockers):
            continue
        if rockers_on(sim, rockers) != bool(w):
            r = rockers[0]
            old = bool(sim.behaviors[r].s.get("on"))
            put_rocker(model, data, sim.behaviors[r], not old)
            out.append((r, not old, old))
    return out


def look_lamp_state(look, lamp):
    """Whether the look starts the light a Lamp drives lit: its emission target's state0 value, else a light object of that name (power
    and on above zero). None when the look names neither."""
    target = lamp._bind.get("light") or lamp.name
    st = (look or {}).get("state0") or {}
    if f"emission:{target}" in st:
        return float(st[f"emission:{target}"]) > 0
    for L in (look or {}).get("lights", ()):
        if L.get("name") == target:
            return float(L.get("power", 1.0) or 0.0) > 0 and float(L.get("on", 1.0)) > 0
    return None
