"""Passive-joint armature and light-part limits (roboaide/physics/materials.py): every passive joint gets armature_rule (the I_MIN floor,
serial chains of light links and its role's own armature); an armature written in a description is not used; a default joint limit stiffens
continuously on parts lighter than LIGHT_MASS (limit_tc). The behaviour of the changed joints (single-asset slam, heavy-on-light
presses, robot-finger presses) is measured outside the tests."""
import math

import pytest

from roboaide.physics import materials as MT


def test_rule():
    assert MT.armature_rule("hinge", 0.0) == MT.I_MIN["hinge"]
    assert MT.armature_rule("slide", 0.002) == MT.I_MIN["slide"] - 0.002
    assert MT.armature_rule("hinge", 1e-3) == 0.0                        # heavy enough: no armature
    assert MT.armature_rule("ball", 0.0) == 0.0                          # ball joints have no floor
    assert MT.armature_rule("slide", 0.004) == pytest.approx(MT.I_MIN["slide"] - 0.004)   # a stiff latch spring's 4 g tip: no spring share
    assert not hasattr(MT, "spring_armature") and not hasattr(MT, "SPRING_OMEGA_DT")


def test_spring_damping():
    """A joint spring's written damping is the asked damping less the k·dt the discrete step adds, not below 0."""
    dt = 0.001
    assert MT.spring_damping(0.05, 10.0, dt) == pytest.approx(0.04)
    assert MT.spring_damping(0.005, 10.0, dt) == 0.0                     # the step's own damping is already more than asked
    assert MT.spring_damping(0.05, 0.0, dt) == 0.05


def test_role_armature():
    """A role with its own armature (light_flap; knob and cap: the fingers on a near-massless part, so its dry friction holds; geared:
    the reflected rotor inertia of a small gear motor) adds it on top of the rule; other roles add nothing."""
    extra = MT.ROLES["light_flap"]["armature"]
    assert extra > 0 and MT.armature_rule("hinge", 1e-3, role="light_flap") == extra
    assert MT.armature_rule("hinge", 0.0, role="light_flap") == pytest.approx(MT.I_MIN["hinge"] + extra)
    assert MT.armature_rule("hinge", 0.0, role="lid_hold") == MT.armature_rule("hinge", 0.0)
    assert sorted(r for r, v in MT.ROLES.items() if "armature" in v) == ["cap", "geared", "knob", "light_flap"]
    assert MT.armature_rule("hinge", 0.0, role="cap") == pytest.approx(MT.I_MIN["hinge"] + MT.ROLES["cap"]["armature"])


def test_chain():
    """Light links in series: CHAIN_MIN_LINKS or more get CHAIN_ARMATURE, by structure (not by name or role)."""
    def link(parent, mass=0.005):
        return dict(parent=parent, mass=mass, joint=dict(name="j", type="hinge"))
    B = dict(base=dict(parent=None, mass=0.2), a=link("base"), b=link("a"), c=link("b"))
    assert [MT.chain_links(B, k) for k in ("base", "a", "b", "c")] == [0, 3, 3, 3]
    B2 = dict(B, c=link("b", mass=0.05))                                       # a heavy link ends the run
    assert MT.chain_links(B2, "a") == 2 and MT.chain_links(B2, "c") == 0
    B3 = dict(B, d=link("a"))                                                  # a branch ends the run below "a"
    assert MT.chain_links(B3, "a") == 1 and MT.chain_links(B3, "c") == 3
    n = MT.CHAIN_MIN_LINKS
    assert MT.armature_rule("hinge", 1e-3, chain=n) == MT.CHAIN_ARMATURE
    assert MT.armature_rule("hinge", 1e-3, chain=n - 1) == 0.0


def test_description_armature_not_used():
    j = dict(name="j", type="hinge", role="lid", damping=0.01, frictionloss=0.01, armature=1.0, I_eff=1e-7)
    assert MT._armature(None, j, dict(j))["armature"] == MT.armature_rule("hinge", 1e-7)


def test_limit_tc():
    """5 ms at and above LIGHT_MASS, sqrt(mass) below it, floored at LIMIT_TC_MIN_STEPS timesteps: continuous, no step anywhere."""
    dt = 0.001
    tc0 = float(MT.LIMIT_SOLREF.split()[0])
    lo = MT.LIMIT_TC_MIN_STEPS * dt
    assert lo >= 2 * dt
    assert MT.limit_tc(None, dt) == tc0
    assert MT.limit_tc(MT.LIGHT_MASS, dt) == tc0 and MT.limit_tc(1.0, dt) == tc0
    assert MT.limit_tc(MT.LIGHT_MASS * (1 - 1e-9), dt) == pytest.approx(tc0, rel=1e-6)          # both sides of LIGHT_MASS
    m_floor = MT.LIGHT_MASS * (lo / tc0) ** 2                                                    # where the floor takes over
    assert MT.limit_tc(m_floor * (1 + 1e-9), dt) == pytest.approx(lo, rel=1e-6)
    assert MT.limit_tc(m_floor * (1 - 1e-9), dt) == lo and MT.limit_tc(0.0, dt) == lo
    m = 0.02
    assert MT.limit_tc(m, dt) == pytest.approx(tc0 * math.sqrt(m / MT.LIGHT_MASS))
    ms = [i * 1e-4 for i in range(1, 600)]                                                       # monotone, small steps
    tcs = [MT.limit_tc(x, dt) for x in ms]
    assert all(b >= a for a, b in zip(tcs, tcs[1:])) and max(b - a for a, b in zip(tcs, tcs[1:])) < 1e-4


def test_limit_attr():
    j = dict(name="j", type="hinge", range=[0, 90])
    ratio = MT.LIMIT_SOLREF.split()[1]
    assert MT.limit_attr(j)[0] == MT.LIMITS["default"]["solreflimit"]                          # no mass given: as written
    assert MT.limit_attr(j, mass=0.5)[0] == MT.LIMITS["default"]["solreflimit"]
    ref = MT.limit_attr(j, mass=0.002)[0].split()
    assert float(ref[0]) == pytest.approx(MT.limit_tc(0.002)) and ref[1] == ratio
    assert MT.limit_attr(dict(j, limit_solref="0.01 1"), mass=0.002)[0] == "0.01 1"            # a written limit wins


def test_constraint_class_and_floor():
    """Constraint class: 2 timesteps (limit_thread, equalities without their own solref: model.head's default); light-part floor 3
    timesteps on every limit and equality whose moving side is under LIGHT_MASS (constraint_floor), authored values included."""
    import mujoco

    from roboaide.physics import model as W
    dt = MT.timestep()
    assert MT.constraint_tc() == pytest.approx(MT.CONSTRAINT_STEPS * dt) and MT.constraint_solref(4) == f"{2 * dt:g} 4"
    assert MT.limit_attr(dict(limit_class="limit_thread"))[0] == MT.constraint_solref()
    lo = MT.LIMIT_TC_MIN_STEPS * dt
    xml = (W.head() + '<worldbody><body name="h"><joint name="jh" type="slide" range="0 0.1" solreflimit="0.002 1"/><geom size="0.05" mass="1"/></body>'
           '<body name="l" pos="1 0 0"><joint name="jl" type="slide" range="0 0.1" solreflimit="0.002 1"/><geom size="0.01" mass="0.01"/></body>'
           '<body name="a" pos="2 0 0"><joint name="ja" type="slide" range="0 0.1" solreflimit="0.0025 1.5"/><geom size="0.01" mass="0.02"/></body>'
           '<body name="d" pos="3 0 0"><joint name="jd" type="slide" range="0 0.1" solreflimit="-5000 -100"/><geom size="0.01" mass="0.01"/></body>'
           '</worldbody><equality><weld name="eh" body1="h" body2="a"/><weld name="el" body1="l"/><weld name="ek" body1="h" body2="l" solref="0.01 1"/>'
           '</equality></mujoco>')
    m = mujoco.MjModel.from_xml_string(xml)
    assert m.eq_solref[0][0] == pytest.approx(MT.constraint_tc())                  # the default equality: the constraint class
    n = MT.constraint_floor(m)
    assert n == dict(joint=2, tendon=0, equality=2)
    assert m.jnt_solref[0][0] == pytest.approx(0.002)                              # heavy: 2 steps kept
    assert m.jnt_solref[1][0] == pytest.approx(lo) and m.jnt_solref[2][0] == pytest.approx(lo)   # light, class and authored: floor
    assert m.jnt_solref[2][1] == 1.5 and list(m.jnt_solref[3]) == [-5000, -100]     # damping ratio kept; direct form untouched
    assert m.eq_solref[0][0] == pytest.approx(lo) and m.eq_solref[1][0] == pytest.approx(lo)    # lighter non-world body under 35 g
    assert m.eq_solref[2][0] == pytest.approx(0.01)                                # authored above the floor: kept
