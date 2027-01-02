"""Isolated collision regressions using the installed contact classes.

Run from a matching checkout with the simulation dependencies and asset pack.
The ladle begins at a recovered contact state. The other releases start clear.
Check complete hull transit, sustained or extreme opposing loads, and passive
energy gain. These are diagnostic thresholds for the selected fixtures only.
"""

import argparse
import itertools
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from robocare import acceleration, paths

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=acceleration.ENGINES, default="official")
    acceleration.configure(parser.parse_args().engine)

import mujoco as mj

from robocare.physics import asset, materials, model, restitution, selfcollide, step, table_rules
from robocare.physics.asset import Asset
from tools.validation.tools.panel_crossings import analyze

DRAWER_GAIN_MJ = (
    0.01  # mJ: free energy a dropped nut may gain from the drawer, the supports' 1e-5 J. Both engines give 0.
)
# One tilted orientation; use the same transform for every drop and gravity only on the nut.
POSE = np.array(
    [
        0.9795549531878459,
        0.1498935469570068,
        0.13417905300681185,
        -0.10230239488788632,
        0.9454389568406549,
        -0.3093208672046835,
        -0.1732233058377544,
        0.2892699491283221,
        0.9414438819419552,
    ]
)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def build_drawer():
    fridge, nut = "fridge_freezer_integrated", "pistachio_om_001"
    rules = table_rules.room_rules("s02")
    require(set(rules) == set(table_rules.ALL), "Expected S02 contact rules")
    with table_rules.scoped(rules):
        cabinet, item = Asset(fridge), Asset(nut)
        row = selfcollide.table()["assets"][fridge]
        require(row["signature"] == selfcollide.signature(cabinet.meta), "Stale fridge contact table")
        body = cabinet.body_xml(fixed=True, prefix="cab")
        contacts = selfcollide.contact_xml(cabinet, "cab", fixed=True, body_xml=body)
        world = body + item.body_xml(fixed=False, prefix="o")
        scene = dict(world=world, assets=cabinet.asset_xml + item.asset_xml, contact=contacts)
    m, _ = model.build(table_rules.tag_scene(scene, rules))
    require(m.nu == 0 and m.opt.timestep == 0.001 and m.opt.integrator == step.DISCRETE, "Wrong rig")
    m.opt.enableflags |= int(mj.mjtEnableBit.mjENBL_ENERGY)
    return m


def drop(m, height_mm, drive):
    d = mj.MjData(m)
    joint = m.joint("cab_drawer_3")
    a, u = joint.qposadr[0], joint.dofadr[0]
    q = m.joint("o_body_free").qposadr[0]
    panel, nut = m.geom("cab_drawer_3_prim1").id, m.geom("o_body_c0").id
    half = m.geom_size[panel]
    require(np.allclose(half, [0.383, 0.255, 0.009]), "Wrong drawer floor")
    mesh = m.geom_dataid[nut]
    require(mesh >= 0 and m.mesh_graphadr[mesh] >= 0, "Missing hull")
    graph = m.mesh_graph[m.mesh_graphadr[mesh] :]
    count = int(graph[0])
    require(count == 64, "Unexpected collision hull")
    verts = m.mesh_vert[m.mesh_vertadr[mesh] + graph[2 + count : 2 + 2 * count]].astype(float)
    d.qpos[a] = 0.34
    d.qpos[q : q + 3] = [-0.3063437, 0.83, 0.665 + height_mm / 1000]
    mj.mju_mat2Quat(d.qpos[q + 3 : q + 7], POSE)
    mj.mj_forward(m, d)
    d.qpos[q + 2] -= (verts @ d.geom_xmat[nut].reshape(3, 3).T)[:, 2].min() + d.geom_xpos[nut, 2] - d.qpos[q + 2]
    mj.mj_forward(m, d)
    gap = mj.mj_geomDistance(m, d, nut, panel, 2.0, None)
    require(abs(gap - height_mm / 1000) < 1e-6 and not d.ncon, "Bad initial clearance")
    restitution.install(m, d, geom_material={panel: "silicone", nut: "fruit_skin"})
    rows, force = [], np.empty(6)
    peak_row = peak_sum = depth = work = max_gain = max_drive = 0.0
    over_five = 0
    origin = sum(d.energy)
    n = int(1000 * math.sqrt(2 * height_mm / 9810)) + 90
    try:
        for tick in range(n):
            before = float(d.qpos[a])
            applied = min(8.0, max(0.0, 8.0 - 30.0 * d.qvel[u])) if drive and before < 0.39 else 0.0
            d.qfrc_applied[u] = applied
            max_drive = max(max_drive, applied)
            step.step(m, d)
            require(not d.warning.number.any() and np.isfinite(d.qvel).all(), "Solver warning or non-finite speed")
            require(joint.range[0] <= d.qpos[a] <= joint.range[1], "Drawer exceeded its travel")
            # MuJoCo returns the just-solved contact geometry at time k, qpos at k+1.
            max_gain = max(max_gain, sum(d.energy) - origin - work)
            work += applied * (d.qpos[a] - before)
            points = verts @ d.geom_xmat[nut].reshape(3, 3).T + d.geom_xpos[nut]
            local = (points - d.geom_xpos[panel]) @ d.geom_xmat[panel].reshape(3, 3)
            require((np.abs(local[:, :2]) < half[:2]).all(), "Edge case, not a panel transit")
            z = (local[:, 2] - half[2]) * 1000
            rows.append(dict(time_ms=tick, low_mm=z.min(), high_mm=z.max(), inside="1"))
            overlap = -1000 * mj.mj_geomDistance(m, d, nut, panel, 2.0, None)
            depth = max(depth, overlap)
            over_five += int(overlap > 5.0)
            total = 0.0
            for i, c in enumerate(d.contact):
                if nut not in c.geom:
                    continue
                require(panel in c.geom, "Another surface touched the nut")
                if c.efc_address >= 0:
                    mj.mj_contactForce(m, d, i, force)
                    total += force[0]
                    peak_row = max(peak_row, force[0])
            peak_sum = max(peak_sum, total)
    finally:
        restitution.uninstall(m, d)
    require(peak_sum > 0 and math.isclose(d.time, n * 0.001), "Missing impact or truncated run")
    return dict(
        gap_mm=height_mm,
        drawer_force_peak_N=max_drive,
        drawer_travel_mm=1000 * (d.qpos[a] - 0.34),
        drive_work_J=work,
        max_sampled_net_energy_rise_mJ=max_gain * 1000,
        peak_row_N=peak_row,
        peak_simultaneous_N=peak_sum,
        depth_mm=depth,
        samples_over_5mm=over_five,
        **analyze(rows, half[2] * 2000),
    )


# A movable washer and the mesh bag in their saved poses. The calculator is normally in the foyer.
OBJECTS = {
    "bal_washer": "washer_front_load",
    "laundry_bag_mesh": "laundry_bag_mesh",
    "f_calculator_0": "fill_calculator_0",
}
# Frozen stress and control releases: position, wxyz quaternion, translation velocity (zero initial spin).
RELEASES = {
    "slow": (
        [1.2303361598489324, 5.202276427227246, 0.8555631393914921],
        [0.38973220717198453, -0.5593243034504675, 0.32210511977821127, 0.6568968123496772],
        [-2.069724240711451e-08, 4.547023049493552e-10, -0.23999999999999908],
    ),
    "edge": (
        [1.1804491047560322, 5.392000418295159, 0.8605320671217657],
        [-0.17369992782461058, 0.710456258163096, -0.18726546372388417, -0.6557529156678572],
        [-1.5522931805335882e-07, 3.4102672871201643e-09, -1.7999999999999932],
    ),
    "fast": (
        [1.1817907333633693, 5.225965357401497, 0.8657364303690791],
        [0.5315884315006933, 0.46977236693672564, 0.5739468270765385, -0.4090387542104939],
        [-5.063606684709652e-07, 1.1124349735127027e-08, -5.871630531382162],
    ),
}


def build_washer():
    rows = json.loads(Path(paths.room_data("s03", "layout.json")).read_bytes())["rows"]
    meshes, world, contacts = [], [], []
    for name, obj in OBJECTS.items():
        (row,) = [r for r in rows if r.get("name") == name and r.get("object") == obj]
        asset = Asset(obj)
        meshes.append(asset.asset_xml)
        world.append(asset.body_xml(pos=[*row["xy"], row["z"]], yaw=row["yaw"], fixed=False, prefix=name))
        contacts.append(asset.contact_xml())
    floor = (
        '<geom name="ground" type="box" pos="1 5 -0.1" size="2 2 0.1" ' + materials.geom_attr(materials.FLOOR) + "/>"
    )
    xml = (
        model.HEAD
        + "<asset>"
        + "".join(meshes)
        + "</asset><worldbody>"
        + floor
        + "".join(world)
        + "</worldbody><contact>"
        + "".join(contacts)
        + "</contact></mujoco>"
    )
    m = mj.MjModel.from_xml_string(xml)
    materials.constraint_floor(m)
    m.opt.enableflags |= int(mj.mjtEnableBit.mjENBL_ENERGY)
    if m.opt.timestep != 0.001 or m.body_dofnum[m.body("bal_washer_body").id] != 6:
        raise ValueError("Expected a 1 ms step and a free washer")
    return m


def measure(m, release):
    d = mj.MjData(m)
    saved = json.loads(Path(paths.room_data("s03", "room_state.json")).read_bytes())[
        "empty|dry|old_person/sofa@sofa_seat_0"
    ]
    for j in range(m.njnt):
        name = m.joint(j).name
        if name in saved and name.startswith(("bal_washer_", "laundry_bag_mesh_")):
            d.joint(j).qpos[:] = saved[name]
    xyz, quat, velocity = release
    item = d.joint("f_calculator_0_body_free")
    item.qpos[:] = [*xyz, *quat]
    item.qvel[:3] = velocity
    g = m.geom("f_calculator_0_body_v2_0").id
    backing, cover = [m.geom("bal_washer_body_c" + i).id for i in ("2", "9")]
    mj.mj_forward(m, d)
    gap = min(mj.mj_geomDistance(m, d, g, other, 0.4, None) for other in range(m.ngeom) if other != g)
    if gap <= 0:
        raise ValueError("The release is not clear of the fixture")
    restitution.install(m, d)
    force = np.empty(6)
    opposed = 0
    peak = net_at_peak = 0.0
    other_parts = set()
    try:
        for _ in range(100):
            step.step(m, d)
            if d.warning.number.any() or not np.isfinite(d.qvel).all() or not np.isfinite(d.qpos).all():
                raise RuntimeError("Invalid integration")
            axis = d.body("bal_washer_body").xmat.reshape(3, 3)[:, 2]
            up = down = False
            total, net = 0.0, np.zeros(3)
            for j, c in enumerate(d.contact):
                if c.efc_address < 0 or g not in c.geom:
                    continue
                mj.mj_contactForce(m, d, j, force)
                if force[0] <= 0:
                    continue
                sign, other = (1, c.geom1) if c.geom2 == g else (-1, c.geom2)
                if other not in (backing, cover):
                    other_parts.add(m.geom(other).name)
                    continue
                direction = sign * (c.frame[:3] @ axis)
                up |= other == backing and direction > 0.9
                down |= other == cover and direction < -0.9
                total += force[0]
                net += sign * (force[:3] @ c.frame.reshape(3, 3))
            opposed += int(up and down)
            if total > peak:
                peak, net_at_peak = total, float(np.linalg.norm(net))
    finally:
        restitution.uninstall(m, d)
    return dict(
        opposed_steps=opposed,
        gap_mm=1000 * gap,
        peak_normal_sum_N=peak,
        net_at_peak_N=net_at_peak,
        other_parts=sorted(other_parts),
    )


# Diagnostic fixture: free joint position, quaternion (wxyz), translation
# velocity, local angular velocity, and previously averaged friction capacity.
# The support pose and all collision surfaces come from the installed pack.
Q = [
    0.45102477372730626,
    1.779258266007487,
    0.9278843548536609,
    0.8764516239344585,
    0.029354672314057792,
    -0.4683432821176983,
    -0.1078212604786602,
]
V = [
    0.19075959226292502,
    -0.6921039948776363,
    -1.3466192629380878,
    -17.659024412462006,
    -18.402383090076714,
    24.572294110833525,
]
CAP_N = 13.005351131827052


def build_ladle():
    rows = json.loads(Path(paths.room_data("s02", "layout.json")).read_text())["rows"]
    west, towel = [next(r for r in rows if r.get("name") == name) for name in ("west", "towel_west")]
    counter = asset.Asset(west["object"])
    cloth = asset.Asset(towel["object"])
    ladle = asset.Asset("ladle_nv_a01")
    support = ET.fromstring(counter.placed(west["xy"], west["yaw"], prefix=west["name"]))
    mount = towel["attach"]
    if support.get("name") != mount["support"]:
        raise ValueError("Unexpected support")
    # Retain the fixed countertop but not articulated cabinetry.
    for child in list(support):
        if child.tag != "geom":
            support.remove(child)
    fabric = ET.fromstring(cloth.body_xml(fixed=True, prefix=towel["name"]))
    for key in ("pos", "quat"):
        fabric.set(key, " ".join(map(str, mount[key])))
    support.append(fabric)
    xml = (
        model.head()
        + "<asset>"
        + cloth.asset_xml
        + ladle.asset_xml
        + counter.asset_xml
        + "</asset><worldbody>"
        + ET.tostring(support, encoding="unicode")
        + ladle.body_xml(fixed=False)
        + "</worldbody></mujoco>"
    )
    return mj.MjModel.from_xml_string(xml)


def energy(m, d):
    # A free joint reports the velocity of its origin, not of its COM.
    rot = Rotation.from_quat(d.qpos[3:], scalar_first=True)
    cm = m.body_ipos[-1]
    x = d.qpos[:3] + rot.apply(cm)
    u = d.qvel[:3] + rot.apply(np.cross(d.qvel[3:], cm))
    omega = Rotation.from_quat(m.body_iquat[-1], scalar_first=True).inv().apply(d.qvel[3:])
    kinetic = 0.5 * (m.body_mass[-1] * (u @ u) + m.body_inertia[-1] @ (omega**2))
    return float(kinetic), float(-m.body_mass[-1] * (x @ m.opt.gravity))


def replay_ladle():
    m = build_ladle()
    d = mj.MjData(m)
    d.qpos[:] = Q
    d.qvel[:] = V
    capacity = np.zeros(m.nbody)
    capacity[-1] = CAP_N
    step.restore_state(d, {"cap": {"C": capacity}})
    origin = sum(energy(m, d))
    restitution.install(m, d)
    peak = gain = 0.0
    initial_change = None
    force = np.empty(6)
    try:
        for k in range(100):
            step.step(m, d)
            require(not d.warning.number.any() and np.isfinite(d.qvel).all(), "Invalid ladle step")
            delta = sum(energy(m, d)) - origin
            if not k:
                initial_change = delta
                require(d.ncon and not np.any(d.qfrc_passive), "Expected a passive contact")
            gain = max(gain, delta)
            for i, c in enumerate(d.contact):
                if c.efc_address >= 0:
                    mj.mj_contactForce(m, d, i, force)
                    peak = max(peak, force[0])
    finally:
        restitution.uninstall(m, d)
    require(peak > 0, "No ladle impact")
    return dict(first_change_J=initial_change, max_gain_J=gain, peak_normal_N=peak)


# Each row is a separate fixture. Hold the root of the support fixed, retain
# the moving parts and release one rigid item under gravity from a clear pose.
# Distances are measured above the exposed face, including the scale's pad.
# The tilt is taken from a kitchen drop with a complete exit through the tray.
TRAY_POSE = (0.6415851281628806, -0.25952251426718226, -0.3040762514912825, -0.6546405282196257)
SUPPORT_DROPS = (
    ("high_chair_oak", "chair_prim7", "pistachio_om_001", 599.5, TRAY_POSE),
    ("high_chair_oak", "chair_prim7", "mittens_pair", 1000.0, None),
    # This release phase used to leave the entire chip below the top face.
    ("wall_cubby", "cubby_prim1", "bingo_marker_chip", 249.09498079226125, None),
    ("wall_cubby", "cubby_prim1", "fill_bath_mitt", 1000.0, None),
    ("bathroom_scale_dial", "top_prim6", "key_tagged_mailbox", 47.6, None),
    ("bathroom_scale_dial", "top_prim6", "peg_board", 597.6, None),
    ("rug_living", "rug_prim0", "belt_coiled_2", 800.0, None),
    ("rug_flatweave_navy", "rug_prim0", "belt_coiled_2", 800.0, None),
    ("portable_ramp_folding", "half_a_prim0", "laundry_bag_mesh", 100.0, None),
)


def item_bounds(m, body):
    """Extrema of a rigid item along the three axes of any panel frame."""
    points, radii, cylinders = [], [], []
    for g in np.flatnonzero(m.geom_bodyid == body):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        shape = m.geom_type[g]
        radius = 0.0
        if shape == mj.mjtGeom.mjGEOM_MESH:
            mesh = m.geom_dataid[g]
            require(m.mesh_graphadr[mesh] >= 0, "Missing item hull")
            graph = m.mesh_graph[m.mesh_graphadr[mesh] :]
            n = int(graph[0])
            vertices = m.mesh_vert[m.mesh_vertadr[mesh] + graph[2 + n : 2 + 2 * n]]
        elif shape == mj.mjtGeom.mjGEOM_BOX:
            vertices = np.array(list(itertools.product((-1, 1), repeat=3))) * m.geom_size[g]
        elif shape == mj.mjtGeom.mjGEOM_CYLINDER:
            axis = Rotation.from_quat(m.geom_quat[g], scalar_first=True).as_matrix()[:, 2]
            cylinders.append((m.geom_pos[g], axis, *m.geom_size[g, :2]))
            continue
        elif shape == mj.mjtGeom.mjGEOM_CAPSULE:
            radius, half = m.geom_size[g, :2]
            vertices = np.array([[0.0, 0.0, -half], [0.0, 0.0, half]])
        else:
            raise ValueError(f"Unsupported item shape {shape}")
        rot = Rotation.from_quat(m.geom_quat[g], scalar_first=True)
        points.append(rot.apply(vertices) + m.geom_pos[g])
        radii.extend([radius] * len(vertices))
    points = np.vstack(points) if points else np.empty((0, 3))
    radii = np.asarray(radii)[:, None]

    def bounds(rotation):
        transformed = points @ rotation.T
        low = (transformed - radii).min(0, initial=np.inf)
        high = (transformed + radii).max(0, initial=-np.inf)
        for center, axis, radius, half in cylinders:
            pos = rotation @ center
            cosine = np.abs(rotation @ axis)
            extent = half * cosine + radius * np.sqrt(np.maximum(0.0, 1.0 - cosine**2))
            low = np.minimum(low, pos - extent)
            high = np.maximum(high, pos + extent)
        return low, high

    return bounds


def support_drop(support, face, name, height_mm, quat):
    """Sample the hull and contact forces at the pose that generated each constraint."""
    host, item = Asset(support), Asset(name)
    require(len(item.meta["bodies"]) == 1, "Expected a single rigid item")
    world = host.body_xml(fixed=True, prefix="host") + item.body_xml(fixed=False, prefix="item")
    if support.startswith("rug_"):
        world += '<geom type="box" pos="0 0 -.1" size="2 2 .1" ' + materials.geom_attr(materials.FLOOR) + "/>"
    m, d = model.build(
        dict(
            world=world,
            assets=host.asset_xml + item.asset_xml,
            contact=host.contact_xml() + item.contact_xml(),
            equality=host.meta.get("equality", "").replace("{P}", "host_"),
        )
    )
    require(m.opt.timestep == 0.001 and not m.nu, "Expected a passive 1 ms fixture")
    m.opt.enableflags |= int(mj.mjtEnableBit.mjENBL_ENERGY)
    g = m.geom("host_" + face).id
    half = m.geom_size[g]
    require(m.geom_type[g] == mj.mjtGeom.mjGEOM_BOX and d.geom_xmat[g, 8] > 0.99999, "Expected a horizontal panel")
    body = m.body("item_" + next(iter(item.meta["bodies"]))).id
    joint = d.joint(m.body_jntadr[body])
    bounds = item_bounds(m, body)
    if quat is not None:
        joint.qpos[3:] = quat
    lo, hi = bounds(Rotation.from_quat(joint.qpos[3:], scalar_first=True).as_matrix())
    joint.qpos[:3] = d.geom_xpos[g] + np.r_[-0.5 * (lo + hi)[:2], half[2] + height_mm * 0.001 - lo[2]]
    mj.mj_forward(m, d)
    require(not np.any(m.geom_bodyid[d.contact.geom] == body), "Initial overlap")
    origin = sum(d.energy)
    rows, force = [], np.empty(6)
    peak = gain = 0.0
    opposed = longest = 0
    hit = False
    weight = m.body_mass[body] * 9.81
    max_squeeze = 0.0
    restitution.install(m, d)
    try:
        for tick in range(int(1000 * math.sqrt(2 * height_mm / 9810)) + 145):
            step.step(m, d)
            require(not d.warning.number.any() and np.isfinite(d.qvel).all(), "Invalid integration")
            gain = max(gain, sum(d.energy) - origin)
            frame = d.geom_xmat[g].reshape(3, 3)
            lo, hi = bounds(frame.T @ d.xmat[body].reshape(3, 3))
            center = (d.xpos[body] - d.geom_xpos[g]) @ frame
            lo, hi = lo + center, hi + center
            inside = (lo[:2] > -half[:2]).all() and (hi[:2] < half[:2]).all()
            rows.append(
                dict(
                    time_ms=tick,
                    low_mm=1000 * (lo[2] - half[2]),
                    high_mm=1000 * (hi[2] - half[2]),
                    inside="1" if inside else "0",
                )
            )
            up = down = total = 0.0
            for i, c in enumerate(d.contact):
                if c.efc_address < 0 or body not in m.geom_bodyid[c.geom]:
                    continue
                other, sign = (c.geom1, 1) if m.geom_bodyid[c.geom2] == body else (c.geom2, -1)
                if m.geom_bodyid[other] != m.geom_bodyid[g]:
                    continue
                mj.mj_contactForce(m, d, i, force)
                if other == g and force[0] > 0 and not hit:
                    require(inside, "Impact outside the test face")
                    hit = True
                normal = sign * (c.frame[:3] @ frame[:, 2])
                if normal > 0.9:
                    up += force[0]
                elif normal < -0.9:
                    down += force[0]
                total += force[0]
            # Simultaneous loads can cancel in the net force, even on two
            # different pieces of one support (rubber over a steel plate).
            squeeze = min(up, down) / weight
            max_squeeze = max(max_squeeze, squeeze)
            opposed = opposed + 1 if squeeze > 50 else 0
            longest = max(longest, opposed)
            peak = max(peak, total)
    finally:
        restitution.uninstall(m, d)
    require(hit and rows[0]["inside"] == "1", "Missing or off-panel impact")
    return dict(
        support=support,
        item=name,
        gap_mm=height_mm,
        peak_normal_sum_N=peak,
        opposed_ms=longest,
        opposed_weight_ratio=max_squeeze,
        max_gain_J=gain,
        **analyze(rows, half[2] * 2000),
    )


def main():
    paths.check_pack(strict=True)
    m = build_drawer()
    drops = [
        drop(m, h, drive)
        for h, drive in (
            (10, False),
            (100, False),
            (100, True),
            (300, True),
            (500, False),
            (700, False),
            (800, True),
            (950, False),
            (1000, False),
        )
    ]
    washer = build_washer()
    loads = {name: measure(washer, release) for name, release in RELEASES.items()}
    require(all(row["peak_normal_sum_N"] > 0 for row in loads.values()), "Missing washer impact")
    ladle = replay_ladle()
    supports = [support_drop(*case) for case in SUPPORT_DROPS]
    failed = (
        any(
            row["downward_crossings_ms"]
            or row["fully_buried_ms"]
            or row["opposed_ms"] >= 5
            or row["opposed_weight_ratio"] > 1000
            or row["max_gain_J"] > 1e-5
            for row in supports
        )
        or any(
            row["downward_crossings_ms"]
            or row["fully_buried_ms"]
            or row["max_sampled_net_energy_rise_mJ"] > DRAWER_GAIN_MJ
            for row in drops
        )
        or any(row["opposed_steps"] for row in loads.values())
        or ladle["max_gain_J"] > 1e-6
    )
    print(
        json.dumps(
            dict(mujoco=mj.__version__, drawer=drops, washer=loads, ladle=ladle, supports=supports, failed=failed),
            allow_nan=False,
            indent=2,
        )
    )
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
