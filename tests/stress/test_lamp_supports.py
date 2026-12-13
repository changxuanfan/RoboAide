"""Light fixtures are no drop supports (S03's pendant_lantern_lamp, a fixed lantern hanging at
about 1.4 m, must not become a support). Room.find_supports leaves out the bodies tests/stress/room.fixture_bodies finds by mechanism,
not by name: the emitting body of every layout light row (glow / glow2 / targets body, parent; any time of day), plus from the
build's look a body a lit light hangs from or the body of an emission target a light switches. The emitting body only (not
its children: a light set in furniture leaves the furniture's drawers supports).

Unit (toy model, no room):
1. no look: the hanging lamp is a support (the old behaviour);
2. a target {light} + {body: lamp}: the lamp is left out, the table stays;
3. a look light with parent=lamp: left out;
4. a Lamp binding whose light names the target (the target itself without a {light} entry, as S02's lights that start off): left out;
5. a target nobody switches (a device's indicator glow): the body stays a support;
6. a layout row's emitting body, no look at all: left out;
7. the emitting body is the lamp's child: the lamp itself stays a support;
8. the real layout rows: S03 pendant_lantern_lamp is an emitting body, S04 vanity_top is not.
Room (--room R: s01..s06 or home): the built room's supports hold no fixture body; in s03 / home pendant_lantern_lamp is none.

    python3 tests/stress/test_lamp_supports.py [--room s03]
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import mujoco

from tests.helpers import Check

TOY = """<mujoco><worldbody>
<geom name="floor" type="plane" size="3 3 0.1"/>
<geom name="corner_lo" type="sphere" size="0.01" pos="-1 -1 0.01" contype="0" conaffinity="0"/>
<geom name="corner_hi" type="sphere" size="0.01" pos="2.5 1.5 0.01" contype="0" conaffinity="0"/>
<body name="table" pos="0 0 0.375"><geom type="box" size="0.4 0.4 0.375"/></body>
<body name="lamp" pos="1.2 0 1.45"><geom type="box" size="0.15 0.15 0.05"/>
  <body name="lamp_shade" pos="0 0 -0.1"><geom type="box" size="0.12 0.12 0.02"/></body></body>
</worldbody></mujoco>"""


class _B:
    def __init__(self, look=None, bindings=None):
        self.look, self.bindings = look, bindings


class _Toy:
    def __init__(self, look=None, bindings=None):
        self.m = mujoco.MjModel.from_xml_string(TOY)
        self.d = mujoco.MjData(self.m)
        self.free = set()
        self.B = _B(look, bindings)


def supports(look=None, bindings=None, rows=None):
    from tests.stress import room
    keep = room.layout_light_bodies
    room.layout_light_bodies = lambda *a, **k: dict(rows or {})      # the toy has no layout rows unless a check gives some
    try:
        return {n for n, *_ in room.Room.find_supports(_Toy(look, bindings))}
    finally:
        room.layout_light_bodies = keep


def unit(c):
    from tests.stress import room
    s = supports()
    c.ok("1 no look: the lamp is a support", "lamp" in s and "table" in s, sorted(s))
    s = supports(dict(targets={"pendant": [dict(light="pendant"), dict(body="lamp", object="shade", look_only="camera")]}))
    c.ok("2 target with {light}: lamp out, table stays", "lamp" not in s and "table" in s, sorted(s))
    s = supports(dict(lights=[dict(name="pendant", type="POINT", parent="lamp", pos=(0, 0, -0.1))]))
    c.ok("3 light with parent: lamp out", "lamp" not in s and "table" in s, sorted(s))
    s = supports(dict(targets={"pendant": [dict(body="lamp", object="shade")]}),
                 [dict(name="pendant", type="Lamp", bind=dict(switch=["sw.on"], light="pendant"), params={})])
    c.ok("4 Lamp binding names the target: lamp out", "lamp" not in s and "table" in s, sorted(s))
    s = supports(dict(targets={"standby": [dict(body="lamp", object="led")]}),
                 [dict(name="tv", type="OnOffAppliance", bind=dict(lamp="standby"), params={})])
    c.ok("5 a target nobody's light switches: the body stays", "lamp" in s, sorted(s))
    s = supports(rows={"s03": {"lamp"}})
    c.ok("6 a layout light row's emitting body (no look, any time of day): lamp out", "lamp" not in s and "table" in s, sorted(s))
    s = supports(rows={"s04": {"lamp_shade"}})
    c.ok("7 the emitting body only: a parent of the emitting body stays a support", "lamp" in s, sorted(s))
    L = room.layout_light_bodies()
    c.ok("8 layout rows: S03's pendant_lantern_lamp emits (pendant_main's glow), S04's vanity_top does not (only its toekick's fixture)",
         "pendant_lantern_lamp" in L["s03"] and "vanity_top" not in L["s04"], {k: len(v) for k, v in L.items()})


def room_check(c, rname):
    from tests.stress import room
    room.ROOM, room.STATE = rname, None                     # as the drops build it
    rm = room.Room(rname if rname != "home" else None)
    m = rm.m
    fx = room.fixture_bodies(m, rm.B.look, rm.B.bindings)
    names = {n for n, *_ in rm.supports}
    hit = sorted(n for n in names if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) in fx)
    keep = room.fixture_bodies
    room.fixture_bodies = lambda *a, **k: set()          # the support set without the rule, for the record
    try:
        old = room.Room.find_supports(rm)
    finally:
        room.fixture_bodies = keep
    gone = sorted({n for n, *_ in old} - names)
    print(f"{rname}: {len(rm.supports)} support points on {len(names)} bodies (without the rule {len(old)}); fixture bodies {len(fx)}; "
          f"no longer supports: {gone}")
    c.ok(f"{rname}: no fixture body is a support", not hit, hit)
    if rname in ("s03", "home"):
        pn = "pendant_lantern_lamp" if rname == "s03" else "s03/pendant_lantern_lamp"
        c.ok(f"{rname}: {pn} is a fixture and no support",
             mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pn) in fx and pn not in names, sorted(names))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--room", default=None, help="also build this room and check its supports (s03: the pendant lantern)")
    a = ap.parse_args()
    c = Check("light fixtures are no drop supports")
    unit(c)
    if a.room:
        room_check(c, a.room)
    c.done()
