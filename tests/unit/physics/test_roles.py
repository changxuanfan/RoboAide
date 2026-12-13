"""Joint roles (roboaide/physics/materials.py ROLES): every joint of every published object names an explicit role of ROLES (there are
no aliases and no guessing from the joint's name), and the role band (role_band / fit_band) is continuous in the part's physics and
places a joint's dynamics inside it. Whether the built parts then pass the band is measured by the workshop bench."""
import glob
import json
import math
import os

import pytest

from roboaide import paths
from roboaide.physics import materials as MT


def _joints():
    for f in sorted(glob.glob(os.path.join(paths.OBJECTS, "*", "object.json"))):
        meta = json.load(open(f, encoding="utf-8"))
        for b in meta.get("bodies", {}).values():
            if b.get("joint"):
                yield os.path.basename(os.path.dirname(f)), b["joint"]


@pytest.mark.skipif(not os.path.isdir(paths.OBJECTS), reason="asset pack not fetched")
def test_every_joint_has_an_explicit_role():
    bad = [f"{a}:{j.get('name')} role={j.get('role')!r}" for a, j in _joints() if j.get("role") not in MT.ROLES]
    assert not bad, f"{len(bad)} joints without an explicit role of materials.ROLES: {bad[:20]}"


def test_no_aliases():
    assert not hasattr(MT, "ROLE_ALIASES")
    with pytest.raises(KeyError):
        MT.role_spec("slide")                                   # a joint type is not a role


def test_band_roles_complete():
    for r, v in MT.ROLES.items():
        if "band" in v:
            lo, hi, unit = v["band"]
            assert 0 < lo < hi and unit in ("N", "N m") and v.get("kind") in ("hold", "return", "fall"), r
        else:
            assert "kind" not in v, r


@pytest.mark.parametrize("role", ["lid_hold", "curtain", "knob"])
def test_band_continuous(role):
    """No threshold cliffs: the band moves by less than 1 % for a 0.1 % change of mass or reach, everywhere on a fine sweep."""
    prev = None
    for i in range(400):
        x = 0.001 * 1.02 ** i
        meas = dict(mass=x, reach=min(x, 0.2), G=0.0, against0=0.0)
        lo, hi, _ = MT.role_band(role, "hinge", meas)
        meas2 = dict(meas, mass=x * 1.001, reach=min(x * 1.001, 0.2))
        lo2, hi2, _ = MT.role_band(role, "hinge", meas2)
        assert abs(lo2 - lo) <= 0.01 * lo and abs(hi2 - hi) <= 0.01 * hi, (role, x)
        prev = (lo, hi)
    assert prev


def test_fit_band_hold():
    """A drawer's dry friction outside the band is moved inside it; one inside is kept."""
    meas = dict(I=2.0, mass=2.0, G=0.0, against0=0.0)
    lo, hi, _ = MT.role_band("drawer", "slide", meas)
    j = dict(name="d", type="slide", role="drawer", range=[0.0, 0.4])
    assert MT.fit_band(j, dict(damping=8.0, frictionloss=0.3), meas)["frictionloss"] == pytest.approx(lo * MT.BAND_MARGIN, rel=1e-3)
    assert MT.fit_band(j, dict(damping=8.0, frictionloss=500.0), meas)["frictionloss"] == pytest.approx(hi / MT.BAND_MARGIN, rel=1e-3)
    assert MT.fit_band(j, dict(damping=8.0, frictionloss=6.0), meas)["frictionloss"] == 6.0


def test_fit_band_return_adds_spring():
    """A button without a return spring gets one: the spring alone at full travel gives the band's geometric middle; it is preloaded
    past the rest end by BAND_MARGIN x friction / k, and the force at full travel with the preload stays in the band."""
    meas = dict(I=0.002, mass=0.002, G=0.0, against0=0.0)
    j = dict(name="b", type="slide", role="button", range=[0.0, 0.002])
    out = MT.fit_band(j, dict(damping=0.1, frictionloss=0.05), meas)
    lo, hi, _ = MT.ROLES["button"]["band"]
    k, f = out["stiffness"], out["frictionloss"]
    assert k * 0.002 + f == pytest.approx(math.sqrt(lo * MT.BAND_MARGIN * hi / MT.BAND_MARGIN), rel=1e-3)
    assert -out["springref"] == pytest.approx(MT.BAND_MARGIN * f / k, rel=1e-3)
    assert k * (0.002 - out["springref"]) + f <= hi / MT.BAND_MARGIN
    assert out["damping"] >= 2 * math.sqrt(k * MT.I_MIN["slide"]) * 0.999


def test_fit_band_cap_seat():
    """Screw caps: T = mu x CAP_SEAT_FORCE_N x seat radius, inside the re-closed band."""
    meas = dict(I=1e-6, mass=0.01, reach=0.02, mu=0.3, G=0.0, against0=0.0)
    j = dict(name="c", type="hinge", role="cap", range=None, seat_radius=0.015)
    assert MT.fit_band(j, dict(damping=0.01, frictionloss=0.05), meas)["frictionloss"] == pytest.approx(0.3 * MT.CAP_SEAT_FORCE_N * 0.015, rel=1e-3)


def _sprung_hold_joints():
    """(asset, joint) of every hold / fall joint whose own spring rests it at the end of the range it starts at (springref on that side)."""
    out = []
    for a, j in _joints():
        if not j.get("stiffness") or not j.get("range") or MT.ROLES.get(j.get("role"), {}).get("kind") not in ("hold", "fall"):
            continue
        lo, hi = min(j["range"]), max(j["range"])
        q0 = min(max(float(j.get("ref") or 0.0), lo), hi)
        far = hi if hi - q0 >= q0 - lo else lo
        sr = float(j.get("springref", 0.0))
        if abs(sr - q0) < abs(sr - far) or (sr - q0) * (far - q0) < 0:
            out.append((a, j["name"]))
    return out


@pytest.mark.skipif(not os.path.isdir(paths.OBJECTS), reason="asset pack not fetched")
def test_spring_return_is_a_return_role():
    """A joint that its own spring brings back from the far end of its range is a return part (OPV C1: a clothespin jaw, a reacher
    trigger and a jug flap were lever / lid_hold, and their "stays open" target could never hold). The object stands alone as a room
    places it; the joint is set at its far end and released for 1 s: back by 90 % of its travel or more is a spring return."""
    import mujoco

    from roboaide.physics import step

    from .test_asset_rest_contacts import rest_scene
    bad = []
    for a, jn in _sprung_hold_joints():
        m, d = rest_scene(a)
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "o_" + jn)
        qa = int(m.jnt_qposadr[j])
        lo, hi = m.jnt_range[j]
        q0 = float(m.qpos0[qa])
        far = hi if hi - q0 >= q0 - lo else lo
        d.qpos[qa] = far
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        step.step(m, d, int(round(1.0 / m.opt.timestep)))
        back = (far - float(d.qpos[qa])) / (far - q0)
        if back >= 0.9:
            bad.append(f"{a}:{jn} back {back:.2f}")
    assert not bad, f"spring-return joints with a hold / fall role (give them a return role): {bad}"


def test_fit_band_fall_part_falls():
    """A fall part's friction stays under half its largest gravity torque even where the band's floor asks for more (a 1 g mop strand:
    the floor of the start force had placed 0.024 N m of friction on a strand that gravity turns with 0.006 N m, and it hung stiff)."""
    meas = dict(I=1e-6, mass=0.011, G=0.0059, against0=0.0, reach=0.11)
    j = dict(name="s", type="hinge", role="lid_fall", range=[-10.0, 86.0])
    out = MT.fit_band(j, dict(damping=0.0004, frictionloss=0.00015), meas)
    assert out["frictionloss"] <= 0.5 * meas["G"] + 1e-12


def test_fit_band_return_spring_preload():
    """A return spring referenced at its rest end is preloaded past it so that at rest it still holds its friction and the load towards
    the travel (a stapler's press handle stopped 16 % short of its rest and hung 0.7 deg under its own weight), and the force at the
    end of the travel stays in the band."""
    meas = dict(I=1e-5, mass=0.05, G=0.08, against0=-0.07, reach=0.12)
    j = dict(name="p", type="hinge", role="lever_spring", range=[0.0, 3.15])
    out = MT.fit_band(j, dict(damping=0.01, frictionloss=0.01, stiffness=8.182, springref=0.0), meas)
    k, f, deg = out["stiffness"], out["frictionloss"], math.radians(1.0)
    pre = -out["springref"] * deg
    assert pre * k >= MT.BAND_MARGIN * (f + 0.07) * (1 - 1e-3)
    lo, hi, unit = MT.role_band("lever_spring", "hinge", meas)
    assert (k * (3.15 * deg + pre) + f) / MT.hand_lever("hinge", unit, meas["reach"]) <= hi / MT.BAND_MARGIN + 1e-9
