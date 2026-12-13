"""Physics rule switches (roboaide/physics/table_rules.py): off touches nothing; each switch does what it says on a small model.
The room-scale proof (S01 and the home: all 486 model arrays and a 150-step trajectory
bit-identical with the switches off) is made outside the tests."""
import mujoco
import pytest

from roboaide.physics import materials as MT
from roboaide.physics import table_rules as table_rules

XML = ('<mujoco><worldbody><body name="a"><freejoint/><geom size="0.1" condim="3"/><body name="b"><joint type="hinge"/>'
       '<geom size="0.1" condim="3"/></body></body><body name="c"><geom size="0.1" condim="3"/></body></worldbody>'
       '<equality><weld body1="a" body2="c"/><weld body1="b" body2="c" solref="0.002 1"/></equality></mujoco>')   # 0.002 1: the constraint class at 1 ms


def _spec():
    return mujoco.MjSpec.from_string(XML)


def test_off_touches_nothing():
    table_rules.set_switches(())
    s = _spec()
    assert table_rules.apply_spec(s) == {}
    assert [int(g.condim) for g in s.geoms] == [3, 3, 3]
    assert [list(e.solref) for e in s.equalities] == [[0.02, 1.0], [0.002, 1.0]]
    assert MT.friction("rubber")[0] == MT.MATERIALS["rubber"]["mu"]


def test_eq_and_condim():
    table_rules.set_switches(("eq", "condim"))
    try:
        s = _spec()
        n = table_rules.apply_spec(s)
        assert n == {"eq": 1, "condim": 2}
        assert [int(g.condim) for g in s.geoms] == [4, 4, 3]          # the fixed body keeps 3
        assert [list(e.solref) for e in s.equalities] == [[MT.constraint_tc(), 1.0], [MT.constraint_tc(), 1.0]]
    finally:
        table_rules.set_switches(())


def test_mu():
    table_rules.set_switches(("mu",))
    try:
        assert MT.friction("rubber")[0] == 0.8
    finally:
        table_rules.set_switches(())
    assert MT.friction("rubber")[0] == 0.9
    assert abs(MT.joint_dynamics("drawer", "slide", 2.0)["frictionloss"] - (1.0 + 0.4 * 2.0)) < 1e-9
    with pytest.raises(ValueError):
        table_rules.set_switches(("roles",))                          # the former switch: the role band is always on


def test_room_scope():
    """Per room: scoped() turns a room's switches on only while its scene is made; apply_spec(names=...) touches only the room's own
    elements; a room without "physics_rules" gets none (S01 today)."""
    table_rules.set_switches(())
    assert table_rules.room_rules("no_such_room") == []
    with table_rules.scoped(("mu",)):
        assert MT.friction("rubber")[0] == 0.8
    assert MT.friction("rubber")[0] == 0.9 and not table_rules.any_on()
    scene = table_rules.tag_scene(dict(world='<body name="b"><joint name="jb" type="hinge"/><geom name="gb" size="0.1"/></body>'), ["eq", "condim"])
    assert scene["physics_rules_names"] == ["b", "gb", "jb"]
    with table_rules.scoped(("eq", "condim")):
        s = _spec()
        n = table_rules.apply_spec(s, names=["b", "c"])
    assert n == {"eq": 1, "condim": 1}                               # body a's geom and the weld a|c stay; b's geom and nothing else
    assert [int(g.condim) for g in s.geoms] == [3, 4, 3] and not table_rules.any_on()


def test_band_reaches_stored_joints():
    """A published joint whose rule values are stored in its description is placed inside its role's band too (always on, no switch):
    a drawer stored at 1.64 N starts at the band floor x BAND_MARGIN."""
    j = dict(name="d", type="slide", range=[-0.3, 0.0], I_eff=1.6, G_max=0.0, auto=True, role="drawer", damping=6.4, frictionloss=1.64,
             armature=0.0)
    assert MT.tuned_joint(None, j)["frictionloss"] == pytest.approx(MT.ROLES["drawer"]["band"][0] * MT.BAND_MARGIN)


def test_room_build_decorator():
    """A room without the key builds unchanged (the function's own result, no tag)."""
    @table_rules.room_build("no_such_room")
    def build():
        return dict(world='<body name="x"/>', on=table_rules.any_on())
    out = build()
    assert out == dict(world='<body name="x"/>', on=False)


if __name__ == "__main__":
    test_off_touches_nothing()
    print("PASS  switches off: the spec, the friction table and the role rules are untouched")
    test_eq_and_condim()
    print("PASS  eq: equalities to the constraint class; condim: movable geoms 3 -> 4, fixed geoms keep 3")
    test_mu()
    print("PASS  mu: rubber 0.8 with the switch, 0.9 without; the drawer rule 1 N + 0.4 N/kg; the former roles switch is refused")
    test_room_scope()
    print("PASS  per room: scoped() only while the room is made, apply_spec on the room's own elements, no entry = no switch")
    test_band_reaches_stored_joints()
    print("PASS  bands: a published drawer's stored rule value is placed inside its role's band (always on)")
    test_room_build_decorator()
    print("PASS  room_build decorator: a room without physics_rules builds unchanged")
