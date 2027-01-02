"""S05's finished objects with their mechanisms: published assets (assets/objects/<name>) placed with the engine's Asset,
plus what a description cannot carry (the mattress spring columns, the behaviour bindings). Joint and body names are the earlier
prototypes', so the affordance bench and the tasks bind to the same names; only the
geometry, masses and looks changed.

    p = bed("bed", pos=(x, y, 0))          # Proto: assets, world, contact, bindings, info (as the prototypes)
"""

import math
import os

from benchmark.objects.children import room_behaviors  # noqa: F401
from benchmark.objects.children.mechanisms_spec import Proto, body, box, free
from robocare import paths  # noqa: F401
from robocare.physics import selfcollide, soft_surface
from robocare.physics.asset import Asset
from robocare.physics.materials import spring_damping

SELFCOLLIDE = None  # None = what the room reads (benchmark/s05/room.py SELFCOLLIDE_READ: the union of the room tables)
LOOKS = {}  # {instance name: the renderer's look entries}, filled by _place


def _place(name, prefix, pos=(0, 0, 0), yaw=0.0, fixed=True, mass=None):
    a = Asset(name)
    xml = a.body_xml(pos=pos, yaw=yaw, fixed=fixed, prefix=prefix, mass=mass)
    LOOKS[prefix] = a.look_assets()
    contact = a.contact_xml() + selfcollide.contact_xml(a, prefix, fixed=fixed, body_xml=xml, path=_selfcollide())
    eq = (a.meta.get("equality") or "").replace("{P}", prefix + "_")
    return a, xml, contact, eq


def _selfcollide():
    return SELFCOLLIDE


def _insert(xml, body_name, inner):
    """Put inner right after the opening tag (and free joint, if any) of body body_name."""
    i = xml.index(f'<body name="{body_name}"')
    j = xml.index(">", i) + 1
    if xml.startswith("<freejoint", j):
        j = xml.index("/>", j) + 2
    return xml[:j] + inner + xml[j:]


# ------------------------------------------------------------------------------------------------ bed
# Child's foam mattress on spring columns: 10 x 10 cm cells, a soft centre and a firmer
# sitting edge, rebound tau 0.03 s, 8 kg/m2 moving mass, damped coupling tendons, contact priority over the person; the columns
# sit in one quasi-rigid base body because the bed frame is welded to the world (cushions on welded furniture need one
# base body).
# couple 2.0: the coupling S01 and the S06 crib use, as measured
MATTRESS = dict(
    k_area=3.5e4, edge_scale=3.0, tau=0.03, mass_area=8.0, couple=2.0, couple_tau=0.03, travel=0.10, pitch=0.10
)


def bed_mattress(a, P, params=MATTRESS):
    m = a.meta["mattress"]
    (sx, sy), top, t = m["size"], m["top_z"], m["thickness"]
    cx, cy = m["centre"]
    frame = f"{P}_{m['body']}"
    base = f"{P}_matbase"
    ny = round(sx / params["pitch"])
    nx = round(sy / params["pitch"])

    def ks(s, i, j):
        return params["edge_scale"] if (i < 1 or i >= nx - 1 or j < 2 or j >= ny - 2) else 1.0

    q = (math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4))  # surface x along the bed's length (asset +y)
    cs = soft_surface.column_surface(
        f"{P}_mat",
        [dict(body=base, pos=(cx, cy, top), quat=q, x=(-sy / 2, sy / 2), y=(-sx / 2, sx / 2), depth=t, nx=nx)],
        ny=ny,
        pitch_x=params["pitch"],
        k_area=params["k_area"],
        tau=params["tau"],
        mass_area=params["mass_area"],
        couple=0.0,
        travel=params["travel"],
        k_scale=ks,
        priority=1,
        contype=1,
        conaffinity=1,
        group=3,
    )
    info = cs["info"]
    tendon = "".join(
        f'<fixed name="{P}_mat_t{x}_{y}" stiffness="{kc:.6g}" damping="{params["couple_tau"] * kc:.6g}" springlength="0">'
        f'<joint joint="{info["cols"][x]["joint"]}" coef="1"/><joint joint="{info["cols"][y]["joint"]}" coef="-1"/></fixed>'
        for x, y in info["neighbors"]
        for kc in [params["couple"] * 0.5 * (info["cols"][x]["k"] + info["cols"][y]["k"])]
    )
    inner = (
        f'<body name="{base}"><joint name="{base}_z" type="slide" axis="0 0 1" stiffness="1e7" damping="{spring_damping(2e4, 1e7):g}" limited="false"/>'
        f'<inertial pos="{cx} {cy} {top - t}" mass="0.5" diaginertia="0.05 0.05 0.05"/>'
        + cs["inserts"][base]
        + "</body>"
    )
    contact = soft_surface.column_excludes(info, [frame, base]) + f"</contact><tendon>{tendon}</tendon><contact>"
    return dict(asset=cs["asset"], inner=inner, frame=frame, contact=contact, info=info)


def bed(P="bed", pos=(0.0, 0.0, 0.0), yaw=0.0, mattress=True, loads=True, bedding=False):
    """The finished bed (asset bed_single), fixed to the floor. Loads as on the prototype bench: a folded winter quilt (10 kg)
    in drawer 0, three pairs of socks in drawer 1."""
    a, xml, contact, eq = _place("bed_single", P, pos, yaw, fixed=True)
    assets = a.asset_xml
    info = dict(drawers=[f"{P}_drawer_0_slide", f"{P}_drawer_1_slide"], body=f"{P}_frame", asset="bed_single")
    if mattress:
        mt = bed_mattress(a, P)
        xml = _insert(xml, mt["frame"], mt["inner"])
        assets += mt["asset"]
        contact += mt["contact"]
        info["mattress"] = mt["info"]
    world = xml
    if bedding:
        assert mattress, "the bedding sits on the spring-column mattress"
        bd = bed_bedding(P, pos, yaw, mt, folded=(bedding == "folded"))
        world = _insert(world, f"{P}_matbase", bd["inner"]) + bd["world"]
        assets += bd["assets"]
        contact += bd["contact"]
        info.update(bd["info"])
        LOOKS[P] = LOOKS[P] + bd["looks"]
    if loads:
        assert yaw == 0.0, "bench loads are placed for yaw 0"
        X, Y, Z = pos
        zf = 0.037  # drawer floor top (asset frame)
        world += body(
            "bed_winter_quilt",
            (X + 0.43, Y + 0.49, Z + zf + 0.075 + 0.002),
            free("bed_winter_quilt")
            + box(
                "bed_winter_quilt_g", (0, 0, 0), (0.33, 0.36, 0.075), "light", mass=10.0, condim=4, material="fabric"
            ),
        )
        world += "".join(
            body(
                f"bed_socks_{i}",
                (X + 0.20 + 0.15 * i, Y + 1.46, Z + zf + 0.02 + 0.002),
                free(f"bed_socks_{i}")
                + box(
                    f"bed_socks_{i}_g", (0, 0, 0), (0.05, 0.04, 0.02), "blue", mass=0.06, condim=4, material="fabric"
                ),
            )
            for i in range(3)
        )
        info.update(load="bed_winter_quilt", socks=[f"bed_socks_{i}" for i in range(3)])
    b = [
        dict(
            name=f"{P}_drawer_{k}",
            type="Latch",
            bind=dict(door=f"{P}_drawer_{k}_slide", door_spring=f"{P}_drawer_{k}_slide"),
            params=dict(magnet_torque=3.0, magnet_range=0.01, open_tol=0.02),
        )
        for k in range(2)
    ]
    return Proto("bed", world=world, equality=eq, contact=contact, bindings=b, info=info, assets=assets)


# Bedding of the made bed (the room's bedding builder; both share the bed's asset frame, so they go in at the bed's pose):
#  - pillow_child: the look (no collision of its own) and a pillow spring-column surface on the mattress base body: 5 x 5 cm cells shaped
#    to the pillow's crown, its columns starting 2 mm above the unloaded mattress top, so they never meet the mattress columns;
#    priority over the person, softer than the mattress;
#  - quilt_child_made: the baked duvet shell, fixed, contype 4 / conaffinity 1 (it holds objects but does not push the child; S01
#    quilt rule) and excluded from the bed's bodies and all columns (their shape is baked into it).
QUILT_CONTYPE_RIGID, QUILT_CONAFFINITY = (
    4,
    1,
)  # the made quilt shell: the S01 quilt rule (benchmark/s01/room.py QUILT_CONTYPE_RIGID)
# couple 2.0 as the mattress
PILLOW = dict(k_area=1.6e4, tau=0.03, mass_area=3.0, couple=2.0, couple_tau=0.03, pitch=0.05)


QUILT_FOLDED_AT = (
    0.485,
    1.70,
    0.474,
)  # bed asset frame: centre of the folded duvet's base, foot third, on the mattress top


def _second_ring_excludes(info):
    """<exclude> for pillow column pairs two cells apart (column_excludes covers only the next ring). The pillow's end-row proxies
    wrap its ends (56.6 mm half-length at a 50 mm pitch) and reached two rows in: c7 overlapped c5 by 10 mm, pushed the end column
    1.7 mm past its stop and kept the bed tree creeping at ~1 mm/s, awake at 3 s."""
    g, seen, out = info["grid"], set(), []
    for (gi, j), a in g.items():
        for di in range(-2, 3):
            for dj in range(-2, 3):
                if max(abs(di), abs(dj)) != 2:
                    continue
                b = g.get((gi + di, j + dj))
                if b is None or (min(a, b), max(a, b)) in seen:
                    continue
                seen.add((min(a, b), max(a, b)))
                out.append(f'<exclude body1="{info["cols"][a]["body"]}" body2="{info["cols"][b]["body"]}"/>')
    return "".join(out)


def bed_bedding(P, pos, yaw, mt, params=PILLOW, folded=False):
    pa, pxml, pcon, _ = _place("pillow_child", f"{P}_pillow", pos, yaw, fixed=True)
    if folded:  # bed openings: the duvet folded at the foot, no shell over the child
        c, s_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        fx, fy, fz = QUILT_FOLDED_AT
        qpos = (pos[0] + c * fx - s_ * fy, pos[1] + s_ * fx + c * fy, pos[2] + fz)
        qa, qxml, qcon, _ = _place("quilt_child_folded", f"{P}_quilt", qpos, yaw, fixed=True)
    else:
        qa, qxml, qcon, _ = _place("quilt_child_made", f"{P}_quilt", pos, yaw, fixed=True)
        qxml = qxml.replace('group="3"', f'group="3" contype="{QUILT_CONTYPE_RIGID}" conaffinity="{QUILT_CONAFFINITY}"')
    m = pa.meta["pillow"]
    (cx, cy), (ha, hb), seam, crown, bottom = m["centre"], m["half"], m["seam_z"], m["crown"], m["bottom_z"]
    base = f"{P}_matbase"
    top = seam + crown
    ny = round(2 * ha / params["pitch"])
    nx = round(2 * hb / params["pitch"])

    def f(u, v):
        return max(0.0, 1 - abs(u) ** 2.6) ** 0.55 * max(0.0, 1 - abs(v) ** 2.6) ** 0.55

    def drop(s_, i, j):  # column top follows the crown: surface x along the bed (v), y across (u)
        v = -1 + (i + 0.5) * 2 / nx
        u = -1 + (j + 0.5) * 2 / ny
        return min(crown * (1 - f(u, v)), crown - 0.01)

    q = (math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4))
    depth = top - (bottom + 0.002)
    cs = soft_surface.column_surface(
        f"{P}_pil",
        [dict(body=base, pos=(cx, cy, top), quat=q, x=(-hb, hb), y=(-ha, ha), depth=depth, nx=nx)],
        ny=ny,
        pitch_x=params["pitch"],
        k_area=params["k_area"],
        tau=params["tau"],
        mass_area=params["mass_area"],
        couple=0.0,
        travel=0.05,
        priority=1,
        contype=1,
        conaffinity=1,
        group=3,
        drop=drop,
        short_base=0.0,
    )
    info = cs["info"]
    tendon = "".join(
        f'<fixed name="{P}_pil_t{x}_{y}" stiffness="{kc:.6g}" damping="{params["couple_tau"] * kc:.6g}" springlength="0">'
        f'<joint joint="{info["cols"][x]["joint"]}" coef="1"/><joint joint="{info["cols"][y]["joint"]}" coef="-1"/></fixed>'
        for x, y in info["neighbors"]
        for kc in [params["couple"] * 0.5 * (info["cols"][x]["k"] + info["cols"][y]["k"])]
    )
    contact = (
        soft_surface.column_excludes(info, [mt["frame"], base, f"{P}_pillow_pillow"])
        + _second_ring_excludes(info)
        + f"</contact><tendon>{tendon}</tendon><contact>"
    )
    contact += pcon + qcon
    qb = f"{P}_quilt_quilt"
    others = [mt["frame"], base, f"{P}_mattress", f"{P}_drawer_0", f"{P}_drawer_1", f"{P}_pillow_pillow"]
    contact += "".join(f'<exclude body1="{qb}" body2="{b}"/>' for b in others)
    contact += "".join(f'<exclude body1="{qb}" body2="{c["body"]}"/>' for c in info["cols"] + mt["info"]["cols"])
    return dict(
        inner=cs["inserts"][base],
        world=pxml + qxml,
        assets=cs["asset"] + pa.asset_xml + qa.asset_xml,
        contact=contact,
        looks=LOOKS.pop(f"{P}_pillow") + LOOKS.pop(f"{P}_quilt"),
        info=dict(pillow=info, quilt=qb, pillow_body=f"{P}_pillow_pillow"),
    )


# ------------------------------------------------------------------------------------------------ bedside
def bedside(P="bedside", pos=(0.0, 0.0, 0.0), yaw=0.0):
    """The bedside cabinet (asset bedside), fixed (wall-anchored); its drawer has a soft-close catch."""
    a, xml, contact, eq = _place("bedside", P, pos, yaw, fixed=True)
    b = [
        dict(
            name=f"{P}_drawer",
            type="Latch",
            bind=dict(door=f"{P}_drawer_slide", door_spring=f"{P}_drawer_slide"),
            params=dict(magnet_torque=1.0, magnet_range=0.008, open_tol=0.02),
        )
    ]
    return Proto(
        "bedside",
        world=xml,
        equality=eq,
        contact=contact,
        bindings=b,
        assets=a.asset_xml,
        info=dict(drawer=f"{P}_drawer_slide", body=f"{P}_case", asset="bedside"),
    )


# ------------------------------------------------------------------------------------------------ star projector
def star_projector(P="star_projector", pos=(0.0, 0.0, 0.5), yaw=0.0):
    """The star projector (asset star_projector), a free object on the bedside; button presses toggle its LED (Lamp, as the desk
    lamp); the pierced sphere turns by hand on dome_spin."""
    a, xml, contact, eq = _place("star_projector", P, pos, yaw, fixed=False)
    b = [
        dict(
            name=f"{P}_button",
            type="SpringReturnButton",
            bind=dict(joint=f"{P}_button_press", spring=f"{P}_button_press"),
            params=dict(force=2.0),
        ),
        dict(
            name=P,
            type="Lamp",
            bind=dict(button=f"{P}_button.press_count", light=f"{P}_led"),
            params=dict(zones={"room": 5.0}),
        ),
    ]
    return Proto(
        "star_projector",
        world=xml,
        equality=eq,
        contact=contact,
        bindings=b,
        assets=a.asset_xml,
        info=dict(button=f"{P}_button_press", dome=f"{P}_dome_spin", body=f"{P}_base", asset="star_projector"),
    )


# ------------------------------------------------------------------------------------------------ desk lamp
def desk_lamp(P="desk_lamp", pos=(0.0, 0.0, 0.7), yaw=0.0):
    """The finished desk lamp (asset desk_lamp), a free object standing on the desk; button presses toggle it."""
    a, xml, contact, eq = _place("desk_lamp", P, pos, yaw, fixed=False)
    b = [
        dict(
            name=f"{P}_button",
            type="SpringReturnButton",
            bind=dict(joint=f"{P}_button_press", spring=f"{P}_button_press"),
            params=dict(force=2.5),
        ),
        dict(
            name=P,
            type="Lamp",
            bind=dict(button=f"{P}_button.press_count", light=f"{P}_bulb"),
            params=dict(zones={"room": 300.0}),
        ),
    ]
    return Proto(
        "desk_lamp",
        world=xml,
        equality=eq,
        contact=contact,
        bindings=b,
        assets=a.asset_xml,
        info=dict(
            button=f"{P}_button_press",
            joints=[f"{P}_shoulder", f"{P}_elbow", f"{P}_head_tilt"],
            body=f"{P}_base",
            asset="desk_lamp",
        ),
    )


# ------------------------------------------------------------------------------------------------ study wall
def desk(P="desk", pos=(0.0, 0.0, 0.0), yaw=0.0):
    """The finished desk with hutch (asset desk_child), fixed (wall-anchored child furniture); two drawers with soft-close catches."""
    a, xml, contact, eq = _place("desk_child", P, pos, yaw, fixed=True)
    b = [
        dict(
            name=f"{P}_drawer_{s}",
            type="Latch",
            bind=dict(door=f"{P}_drawer_{s}_slide", door_spring=f"{P}_drawer_{s}_slide"),
            params=dict(magnet_torque=1.5, magnet_range=0.008, open_tol=0.02),
        )
        for s in ("left", "right")
    ]
    return Proto(
        "desk",
        world=xml,
        equality=eq,
        contact=contact,
        bindings=b,
        assets=a.asset_xml,
        info=dict(
            drawers=[f"{P}_drawer_left_slide", f"{P}_drawer_right_slide"],
            body=f"{P}_desk",
            asset="desk_child",
            surfaces=a.meta["surfaces"],
        ),
    )


def chair(P="chair", pos=(0.0, 0.0, 0.0), yaw=0.0, seat=None, footrest=None, tilt=None):
    """The finished adjustable chair (asset study_chair_adjustable): frame, seat and footrest are free bodies.
    seat / footrest: start grooves (0-15, the asset's 30 mm pitch; default the asset's 11 / 3): the plate
    body is lifted or lowered by the groove difference."""
    import re

    a, xml, contact, eq = _place("study_chair_adjustable", P, pos, yaw, fixed=False)
    g = a.meta["grooves"]["bottoms_z"]
    start = dict(a.meta["plates"])
    for n, k in (("seat", seat), ("footrest", footrest)):
        if k is None or k == start[n]:
            continue
        dz = g[k] - g[start[n]]
        m = re.search(rf'<body name="{P}_{n}" pos="([^"]+)"', xml)
        x, y, z = (float(v) for v in m.group(1).split())
        xml = xml[: m.start(1)] + f"{x:.5f} {y:.5f} {z + dz:.5f}" + xml[m.end(1) :]
        start[n] = k
    if tilt:  # tilt: {deg, pivot [x y z], axis [x y z]} (room frame): the whole chair turned about a line on the floor,
        import numpy as np  # e.g. resting with the back of its sled base on the rug edge (it does not start by tipping)
        from scipy.spatial.transform import Rotation as Rot

        Rt = Rot.from_rotvec(np.radians(tilt["deg"]) * np.asarray(tilt.get("axis", (0, 1, 0)), float))
        pv = np.asarray(tilt["pivot"], float)
        for n in ("frame", "seat", "footrest"):
            m = re.search(rf'<body name="{P}_{n}" pos="([^"]+)" quat="([^"]+)"', xml)
            p0 = np.array([float(v) for v in m.group(1).split()])
            q0 = Rot.from_quat([float(v) for v in m.group(2).split()], scalar_first=True)
            p1, q1 = pv + Rt.apply(p0 - pv), (Rt * q0).as_quat(scalar_first=True)
            xml = (
                xml[: m.start(1)]
                + " ".join(f"{v:.6f}" for v in p1)
                + xml[m.end(1) : m.start(2)]
                + " ".join(f"{v:.6f}" for v in q1)
                + xml[m.end(2) :]
            )
    return Proto(
        "chair",
        world=xml,
        equality=eq,
        contact=contact,
        assets=a.asset_xml,
        info=dict(
            frame=f"{P}_frame",
            seat=f"{P}_seat",
            footrest=f"{P}_footrest",
            grooves=g,
            start=start,
            asset="study_chair_adjustable",
        ),
    )


def pegboard(P="pegboard", pos=(0.0, 0.0, 0.0), yaw=0.0, hung=()):
    """The pegboard (asset pegboard_wall), fixed to the wall. hung: [(item body, peg index, loop pos in the item frame)] for items
    already in the world; each gets a breakable weld and a Hanging behaviour (released above 4 N up or 25 N total)."""
    a, xml, contact, eq = _place("pegboard_wall", P, pos, yaw, fixed=True)
    fr = {
        f"{P}_{k}": dict(body=f"{P}_{v['body']}", pos=list(v["pos"]), quat=list(v.get("quat", (1, 0, 0, 0))))
        for k, v in a.meta["frames"].items()
    }
    b = []
    for item, k, loop in hung:
        w = f"{item}_hang"
        eq += f'<weld name="{w}" body1="{P}_board" body2="{item}" active="true"/>'
        fr[f"{item}_loop"] = dict(body=item, pos=list(loop), quat=[1, 0, 0, 0])
        b.append(
            dict(
                name=w,
                type="Hanging",
                bind=dict(force=w, loop=f"{item}_loop", hooks=[f"{P}_peg_{k}"], weld=w, capture=w),
                params=dict(lift_force=4.0, break_force=25.0),
            )
        )
    return Proto(
        "pegboard",
        world=xml,
        equality=eq,
        contact=contact,
        bindings=b,
        frames=fr,
        assets=a.asset_xml,
        info=dict(body=f"{P}_board", asset="pegboard_wall", pegs=len(a.meta["pegs"])),
    )


# ------------------------------------------------------------------------------------------------ casework
def _fixed(asset, kind, P, pos, yaw, bindings, info):
    a, xml, contact, eq = _place(asset, P, pos, yaw, fixed=True)
    return Proto(
        kind,
        world=xml,
        equality=eq,
        contact=contact,
        bindings=bindings,
        assets=a.asset_xml,
        info=dict(info, asset=asset, body=f"{P}_carcass"),
    )


def wardrobe(P="wardrobe", pos=(0.0, 0.0, 0.0), yaw=0.0):
    """The finished sliding wardrobe (asset wardrobe_sliding), fixed (wall-anchored); door_a / door_b on their tracks (Latch
    reads open/closed as on the prototype), a drawer with a soft-close catch."""
    b = [
        dict(name=f"{P}_door_{n}", type="Latch", bind=dict(door=f"{P}_door_{n}_slide"), params=dict(open_tol=0.02))
        for n in "ab"
    ]
    b.append(
        dict(
            name=f"{P}_drawer",
            type="Latch",
            bind=dict(door=f"{P}_drawer_slide", door_spring=f"{P}_drawer_slide"),
            params=dict(magnet_torque=1.0, magnet_range=0.008, open_tol=0.02),
        )
    )
    return _fixed(
        "wardrobe_sliding",
        "wardrobe",
        P,
        pos,
        yaw,
        b,
        dict(doors=[f"{P}_door_a_slide", f"{P}_door_b_slide"], drawer=f"{P}_drawer_slide"),
    )


def bolt_engaged(a, bolt, drawer, frac=0.5):
    """Bolt travel at which a crossbolt counts as engaged, from the asset's rest geometry (all in the asset frame).
    The keeper is the drawer's parent body's prims that lie ahead of the bolt's tip part along the drawer's opening direction, overlap
    it across, and start beyond the tip along the bolt's axis: the travel at which the tip first passes over the keeper (entry) is the
    least that holds the drawer, the bolt's range end the most. Engaged = entry + frac of that overlap at full throw (frac 0.5: the
    tip at least half its full overlap into the keeper). ValueError if no keeper part lies ahead of the thrown bolt (no real lock)."""
    import numpy as np
    from scipy.spatial.transform import Rotation as Rot

    from robocare.physics import collision_pack as CP

    B = a.meta["bodies"]

    def T(k):
        return np.asarray(B[k]["T_world"], float)

    def boxes(k):
        t, out = T(k), []
        for p in B[k].get("prims", []):
            if p["type"] != "box":
                continue
            r = Rot.from_quat(p.get("quat", (1.0, 0.0, 0.0, 0.0)), scalar_first=True).as_matrix()
            c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * p["size"]
            out.append((c @ r.T + p["pos"]) @ t[:3, :3].T + t[:3, 3])
        return out

    pieces = {p.name: p.verts for p in CP.read(os.path.join(a.dir, "collision.npz"))[0]}
    t = T(bolt)
    pts = np.vstack(
        boxes(bolt) + [np.asarray(pieces[f"{c}.obj"], float) @ t[:3, :3].T + t[:3, 3] for c in B[bolt]["collision"]]
    )
    jb, jd = B[bolt]["joint"], B[drawer]["joint"]
    u = t[:3, :3] @ np.asarray(jb["axis"], float)
    v = T(drawer)[:3, :3] @ np.asarray(jd["axis"], float) * (1 if jd["range"][1] > 0 else -1)
    w = np.cross(u, v)
    tip, hi = float((pts @ u).max()), float(jb["range"][1])
    entry = None
    for q in boxes(B[drawer]["parent"]):
        e = float((q @ u).min())
        part = pts[pts @ u + hi >= e]  # the bolt points that pass over this part at full throw
        if (
            e > tip
            and len(part)
            and (q @ v).min() >= (part @ v).max() - 1e-6
            and (q @ w).min() < (part @ w).max()
            and (q @ w).max() > (part @ w).min()
        ):
            entry = e - tip if entry is None else min(entry, e - tip)
    if entry is None or entry >= hi:
        raise ValueError(f"{a.name}: no keeper ahead of the thrown bolt {bolt}: the lock would not hold the drawer")
    return round(entry + frac * (hi - entry), 5)


def craft_cabinet(P="craft_cabinet", pos=(0.0, 0.0, 0.0), yaw=0.0):
    """The finished craft cabinet (asset craft_cabinet): the drawer's child-proof crossbolt. The bolt's tip slides behind a keeper
    bar on the carcass outside the drawer's width, so a thrown bolt holds the drawer by contact; S05BoltLatch reads it, with the
    engaged travel from the keeper geometry (bolt_engaged)."""
    eng = bolt_engaged(Asset("craft_cabinet"), "bolt", "drawer")
    b = [
        dict(
            name=f"{P}_lock",
            type="S05BoltLatch",
            bind=dict(drawer=f"{P}_drawer_slide", bolt=f"{P}_bolt_slide"),
            params=dict(engaged=eng),
        )
    ]
    return _fixed(
        "craft_cabinet", "craft_cabinet", P, pos, yaw, b, dict(drawer=f"{P}_drawer_slide", bolt=f"{P}_bolt_slide")
    )


def aquarium_cabinet(P="aquarium_cabinet", pos=(0.0, 0.0, 0.0), yaw=0.0):
    """The aquarium cabinet (asset aquarium_cabinet): two hinged doors with magnet catches."""
    b = [
        dict(
            name=f"{P}_door_{n}",
            type="Latch",
            bind=dict(door=f"{P}_door_{n}_hinge", door_spring=f"{P}_door_{n}_hinge"),
            params=dict(magnet_torque=0.6, magnet_range=0.05, open_tol=0.05),
        )
        for n in "lr"
    ]
    return _fixed(
        "aquarium_cabinet", "aquarium_cabinet", P, pos, yaw, b, dict(doors=[f"{P}_door_l_hinge", f"{P}_door_r_hinge"])
    )


def window_seat(P="window_seat", pos=(0.0, 0.0, 0.0), yaw=0.0):
    """The window seat (asset window_seat): three toy bins on slides, each with a soft-close catch."""
    b = [
        dict(
            name=f"{P}_bin_{k}",
            type="Latch",
            bind=dict(door=f"{P}_bin_{k}_slide", door_spring=f"{P}_bin_{k}_slide"),
            params=dict(magnet_torque=0.8, magnet_range=0.008, open_tol=0.02),
        )
        for k in range(3)
    ]
    return _fixed("window_seat", "window_seat", P, pos, yaw, b, dict(bins=[f"{P}_bin_{k}_slide" for k in range(3)]))


# ------------------------------------------------------------------------------------------------ aquarium (finished look, prototype mechanism)
def aquarium(P="aquarium", pos=(0.0, 0.0, 0.644), yaw=0.0, feeder=True):
    """The finished tank (asset aquarium_tank, fixed on its cabinet) with the prototype's behaviours: the lid (CaseLid) and the
    water (LiquidContainer, 47 L at the waterline), and the two-bay feeder (S05TwoBayFeeder on the finished fish_feeder inside the
    tank body; its grains as free bodies turned into the room by the tank's yaw)."""
    import re

    import numpy as np

    from benchmark.objects.children import aquarium as AQ

    a, xml, contact, eq = _place("aquarium_tank", P, pos, yaw, fixed=True)
    vol = AQ.AREA * AQ.WATERLINE * 1e3
    b = [
        dict(
            name=f"{P}_lid", type="CaseLid", bind=dict(lid=f"{P}_lid_hinge"), params=dict(closed_deg=2.0, open_deg=30.0)
        ),
        dict(
            name=P,
            type="LiquidContainer",
            bind=dict(opening=f"{P}_opening", lid=f"{P}_lid_hinge", level=f"{P}_water", steam=f"{P}_steam"),
            params=dict(
                capacity_l=AQ.AREA * AQ.H * 1e3,
                radius=AQ.R_EQ,
                height=AQ.H,
                volume_l=vol,
                temp_c=24.0,
                q_max=0.5,
                lid_tol=0.05,
            ),
        ),
    ]
    if "light_button" in a.meta["bodies"]:  # shared_elec_s05_switches: the hood light's push button on the lid
        j = f"{P}_light_button"
        b += [
            dict(name=j, type="SpringReturnButton", bind=dict(joint=j, spring=j, damping=j, frictionloss=j)),
            dict(name=f"{P}_light", type="Lamp", bind=dict(button=f"{j}.press_count", light="aquarium_light")),
        ]
    fr = {
        f"{P}_opening": dict(body=f"{P}_tank", pos=[0.0, 0.0, AQ.H], quat=[1, 0, 0, 0]),
        f"{P}_frame": dict(body=f"{P}_tank", pos=[0.0, 0.0, 0.0], quat=[1, 0, 0, 0]),
    }
    # Calibrated exterior patch below the fill line, normal pointing toward the room.
    # The thermometer uses the tank temperature as a glass-surface approximation.
    fr[f"{P}_front_glass"] = dict(
        body=f"{P}_tank",
        pos=[0.0, -AQ.HY - AQ.GLASS, AQ.WATERLINE / 2],
        quat=[math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0],
    )
    world, act = xml, ""
    info = dict(
        lid=f"{P}_lid_hinge",
        waterline=AQ.WATERLINE,
        area=AQ.AREA,
        body=f"{P}_tank",
        liquid=P,
        pos=list(pos),
        asset="aquarium_tank",
    )
    assets = a.asset_xml
    if feeder:
        # the finished feeder (asset fish_feeder, no primitive placeholders): its housing goes into the tank body at
        # the tank frame's origin, with the legacy mechanism's names (feeder_plunger_joint, feeder_gate_a/b_slide), so the prototype's
        # behaviour row, actuators and grains are used as they are
        fd = AQ.feeder(tank_prefix=P)
        fa, fxml, fcontact, feq = _place("fish_feeder", "feeder", (0.0, 0.0, 0.0), 0.0, fixed=True)
        world = _insert(world, f"{P}_tank", fxml)
        contact, eq, assets = contact + fcontact, eq + feq, assets + fa.asset_xml
        c, s_ = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))

        def to_room(m):
            x, y, z = (float(v) for v in m.group(2).split())
            return f'<body name="{m.group(1)}" pos="{pos[0] + c * x - s_ * y:.6f} {pos[1] + s_ * x + c * y:.6f} {pos[2] + z:.6f}">'

        world += re.sub(r'<body name="([^"]+)" pos="([^"]+)">', to_room, fd.info["grains_world"])
        act = fd.actuator
        b += fd.bindings
        info.update(plunger=fd.info["plunger"], grains=fd.info["grains"])
    # The tank and feeder share a placement. Keep both sets of parts with this build.
    info["looks"] = a.look_assets() + (fa.look_assets() if feeder else [])
    return Proto(
        "aquarium",
        world=world,
        equality=eq,
        contact=contact,
        actuator=act,
        bindings=b,
        frames=fr,
        assets=assets,
        info=info,
    )
