"""A piece-specific contact class changes only that piece's response."""

import xml.etree.ElementTree as ET

import numpy as np

from robocare.physics import asset, materials


def test_contact_class_per_piece(monkeypatch):
    b = dict(
        parent=None,
        T_world=np.eye(4),
        T_parent=np.eye(4),
        mass=1.0,
        density=1000.0,
        material="wood_finished",
        contact_class="soft",
        collision=["cover", "side"],
        geom_material={"cover": "painted_steel"},
        prims=[dict(type="box", size=[0.2, 0.1, 0.009], pos=[0, 0, 0], material="silicone")],
    )
    monkeypatch.setattr(asset, "folder", lambda name: "")
    monkeypatch.setattr(asset, "description", lambda name: {"bodies": {"panel": b}})
    item = asset.Asset("fixture")

    def geoms():
        return {g.get("name"): dict(g.attrib) for g in ET.fromstring(item.body_xml(prefix="instance")).findall("geom")}

    before = geoms()
    b["geom_contact_class"] = {"cover": "thin_rigid_panel", "panel_prim0": "backed_silicone_liner"}
    after = geoms()
    assert before["instance_side"] == after["instance_side"]
    for piece, cls in b["geom_contact_class"].items():
        key = "instance_" + piece
        expected = dict(before[key], **materials.contact_class(cls))
        assert after[key] == expected


def test_damping_starts_only_near_panel_midplane():
    import mujoco

    from robocare.physics import model, step

    def reference(user, speed, radius=0.01, extra=""):
        world = (
            f'<geom type="box" pos="0 0 -.008" size=".2 .2 .008" user="{user}"/>'
            f'<body pos="0 0 {radius - 0.001}"><freejoint/>'
            f'<geom type="sphere" size="{radius}" mass=".02"/>{extra}</body>'
        )
        m = mujoco.MjModel.from_xml_string(model.head() + "<worldbody>" + world + "</worldbody></mujoco>")
        d = mujoco.MjData(m)
        d.qvel[2] = -speed
        mujoco.mj_step1(m, d)
        assert d.ncon == 1
        original = d.contact[0].solref.copy()
        step._damp_panel(m, d)
        return original, d.contact[0].solref.copy()

    tag = materials.contact_class("thin_rigid_panel")["user"]
    for user, speed in ((tag, 1.0), ("1 2", 4.0)):
        low, result = reference(user, speed)
        np.testing.assert_array_equal(low, result)
    low, full = reference(tag, 4.0)
    _, middle = reference(tag, 3.0)
    assert 0 < full[0] < middle[0] < low[0]
    np.testing.assert_allclose([np.prod(middle), np.prod(full)], np.prod(low), rtol=1e-12)

    # Equal local contact, but the second body has a larger structure attached.
    base, thin = reference(tag, 2.0, radius=0.002)
    assert thin[0] < base[0]
    np.testing.assert_allclose(np.prod(thin), np.prod(base), rtol=1e-12)
    base, compound = reference(tag, 2.0, radius=0.002, extra='<geom pos="0 0 .04" size=".03"/>')
    np.testing.assert_array_equal(compound, base)
