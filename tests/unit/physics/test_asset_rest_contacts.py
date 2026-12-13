"""Every multi-body object at rest, alone: no two of its own parts interpenetrate (contact distance below -1 mm) or press on each other
(contact normal force above 200 N). Such a pair is an asset bug: a joint driven against a part it overlaps jams (a wheelchair X-brace
at -12.6 mm held 175 kN; a commode pin 7 mm in its frame; zip lips pressed into each other). The fix lives in the asset's own
object.json (collide_exclude, or a corrected collision piece).

The object stands as a room places it (free root, the heaviest root welded to the world where it stands, a loose lid free, the asset's own excludes and the
self-collision table's rules) and is scanned at rest, after 0.1 s."""
import glob
import json
import os
import warnings

import numpy as np
import pytest

from roboaide import paths

DIST_MIN = -0.001           # m
FORCE_MAX = 200.0           # N
SETTLE = 100                # steps (0.1 s): a part authored a few mm into a sprung contact (a crib tongue on its stile) settles in
                            # milliseconds at a few newtons; what is left after that is a jam


def _multibody():
    out = []
    for f in sorted(glob.glob(os.path.join(paths.OBJECTS, "*", "object.json"))):
        if len(json.load(open(f, encoding="utf-8")).get("bodies", {})) >= 2:
            out.append(os.path.basename(os.path.dirname(f)))
    return out


def rest_scene(name):
    """(model, data) of the object standing alone as a room places it, in its rest pose."""
    import mujoco

    from roboaide.physics import model as PM
    from roboaide.physics import selfcollide
    from roboaide.physics.asset import Asset
    a = Asset(name)
    B = a.meta["bodies"]
    weld = '<weld body1="o_%s"/>' % max((k for k in B if not B[k]["parent"]), key=lambda k: B[k]["mass"])   # a loose lid stays free
    bx = a.placed((0.0, 0.0), 0.0, z=0.002, fixed=False, prefix="o")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cx = a.contact_xml() + selfcollide.contact_xml(a, "o", fixed=False, body_xml=bx)
    eq = a.meta.get("equality") or ""
    eq = eq.replace("{P}", "o_") if "{P}" in eq else eq
    act = (a.meta.get("actuator") or "").replace("{P}", "o_")       # a door closer, as rooms add it
    xml = (PM.head() + f"<asset>{a.asset_xml}</asset><worldbody>{bx}</worldbody><contact>{cx}</contact>"
           f"<equality>{eq}{weld}</equality><actuator>{act}</actuator></mujoco>")
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    from roboaide.behaviors.core import park_body
    for b in a.meta.get("bindings") or []:                    # screw-cap stand-ins are parked as the room parks them
        twin = b["bind"].get("free_collide") if b.get("type") == "ThreadedCap" else None
        if twin:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, twin.replace("{P}", "o_"))
            cap = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b["bind"]["cap"].replace("{P}", "o_"))
            if bid >= 0:
                park_body(m, d, m.body(bid).name, qpos=np.concatenate([d.xpos[cap], d.xquat[cap]]) if cap >= 0 else None)
    mujoco.mj_forward(m, d)
    return m, d


def rest_contacts(name):
    """{"body|body": (deepest contact distance m, largest normal force N)} of the object's own bad contacts at rest."""
    import mujoco

    from roboaide.physics import step
    m, d = rest_scene(name)
    bad = {}
    f6 = np.zeros(6)
    step.step(m, d, SETTLE)
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if b1 == 0 or b2 == 0 or c.exclude:
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        if c.dist < DIST_MIN or abs(f6[0]) > FORCE_MAX:
            k = "|".join(sorted((m.body(b1).name[2:], m.body(b2).name[2:])))
            d0, f0 = bad.get(k, (0.0, 0.0))
            bad[k] = (min(d0, float(c.dist)), max(f0, float(abs(f6[0]))))
    return bad


@pytest.mark.skipif(not os.path.isdir(paths.OBJECTS), reason="asset pack not fetched")
@pytest.mark.parametrize("name", _multibody() if os.path.isdir(paths.OBJECTS) else [])
def test_no_jam_at_rest(name):
    bad = rest_contacts(name)
    assert not bad, {k: (round(1000 * v[0], 2), round(v[1], 1)) for k, v in bad.items()}
