"""Soft surfaces (mattresses, cushions): the top surface is split into a grid of rigid columns, each on a slide joint with a spring
and damping.

Why: a MuJoCo contact is a spring "in the acceleration sense", so how deep something sinks at rest does not depend on how heavy it
is, and no choice of contact parameters gives "a person sitting down sinks a few centimetres, a cup set down hardly sinks".
A joint spring is a real force spring (N/m): the higher the pressure, the deeper the sink.

This module only produces MJCF fragments (strings) and does not depend on scene or asset code:

    from robocare.physics.soft_surface import soft_surface, sink_field
    s = soft_surface("mat", size=(2.0, 0.9), n=(20, 10), pos=(0, 0, 0.535))
    xml = f'''... <asset>{s["asset"]}</asset><worldbody><body name="bed"> ...{s["body"]}... </body></worldbody>
              <tendon>{s["tendon"]}</tendon><equality>{s["equality"]}</equality>
              <contact>{exclude_xml(s["info"], ["bed"])}</contact> ...'''
    ...
    depth = sink_field(model, data, s["info"])        # (nx, ny), metres, sinking is positive

Coordinates: the fragment goes into the body that holds "the board carrying it". Local x is the length, y the width, z the board
normal (columns slide along z); pos is the centre of the unloaded top surface in the parent body frame. The board turns with its
parent body (the backrest of the care bed raised) and the columns slide along the board normal.
"""

import math

import numpy as np

from robocare.physics import materials
from robocare.physics.materials import spring_damping

# Indentation stiffness (force per square metre of surface per metre of sink, N/m³, the Winkler foundation modulus). The order of
# magnitude comes from common ranges of foam indentation hardness (IFD 25%) and the common knowledge that "70 kg lying flat sinks
# 2–5 cm, sitting on the bed edge 5–8 cm"; not checked against the standards one by one.
K_AREA = {
    "mattress_soft": 5.0e4,  # soft domestic mattress
    "mattress_medium": 7.5e4,  # medium domestic mattress
    "mattress_medical": 1.0e5,  # medical foam mattress of a care bed (on the firm side, so turning over and sitting up are not hard)
    "seat_cushion": 1.0e5,  # armchair seat cushion (medium-high density foam, about 10 cm thick)
    "sling_seat": 2.5e5,  # wheelchair sling seat (very firm, sinks 2–3 cm)
}


def soft_surface(
    name,
    size,
    n,
    pos=(0.0, 0.0, 0.0),
    k_area=K_AREA["mattress_medical"],
    tau=0.05,
    travel=0.10,
    mass_area=20.0,
    couple=0.5,
    couple_mode="tendon",
    couple_tau=0.0,
    top="bevel",
    bevel=(0.03, 0.006),
    friction=(0.50, 0.020, 0.0030),
    condim=3,
    solref="0.005 1.5",
    solimp="0.99 0.999 0.001 0.5 2",
    contype=0,
    conaffinity=1,
    group=0,
    rgba=(0.82, 0.84, 0.80, 1.0),
    mask=None,
    k_scale=None,
    eq_solref="0.05 1",
    eq_solimp="0.3 0.3 0.001 0.5 2",
):
    """MJCF fragments of a soft surface made of blocks.

    Parameters (lengths in metres, masses in kg, forces in N):
      name        prefix. Bodies are {name}_b{i}_{j}, joints {name}_j{i}_{j}, geoms {name}_g{i}_{j}; i along x, j along y.
      size        (length x, width y), outer size of the surface.
      n           (nx, ny) cell counts. For a 2.0 x 0.9 m mattress (20, 10) is recommended, i.e. 10 x 9 cm cells.
      pos         centre of the unloaded top surface in the parent body frame.
      k_area      indentation stiffness N/m³: each block's spring stiffness = k_area x the block's area. Presets in K_AREA.
      tau         time constant (s) of the rebound after unloading = joint damping ÷ stiffness.
                  It cannot be made arbitrarily large: measured, when damping x timestep exceeds 2–4 times the block mass, loaded
                  blocks keep jittering (tens to hundreds of mm/s). The reason: MuJoCo solves contact forces with the block's
                  response from its mass alone, then adds the damping implicitly during integration, so the block actually moves
                  only m / (m + c·dt) of the computed amount; with too small a ratio the contact is never corrected.
                  check_stable checks c·dt ≤ 1.5 m.
      travel      maximum sink (m). At the bottom is the joint limit (hard), like foam pressed solid. The column height is this
                  plus 2 cm, so however large the height difference of neighbouring blocks, no gap opens that things could
                  slip into.
      mass_area   moving mass per square metre of surface (kg/m²). Each block's mass = mass_area x area. The top layer of a real
                  mattress has only 5–8 kg/m²; the default of 20 is heavier to satisfy the damping condition above and the spring
                  condition below (the same idea as armature on light parts elsewhere in the project).
                  Columns have gravcomp (gravity compensation), so the extra mass adds no static force and they do not slide under
                  gravity when the board is raised; the only cost is a little more inertia in motion (2–3 kg more set moving when
                  a person sits down).
                  Spring condition: joint springs are integrated explicitly, so k·dt² must be clearly smaller than m + c·dt.
      couple      coupling stiffness between neighbouring blocks ÷ each block's support stiffness. 0 means no coupling. With
                  0.5, pressing one block makes its neighbour sink about 15–25% with it.
      couple_mode "tendon": a fixed tendon (coefficients +1, −1) between the joints of neighbouring blocks, with stiffness; a
                  passive force, not in the constraint solver;
                  "equality": a soft joint equality constraint between neighbouring blocks (each a permanent row in the solver,
                  slow, the stiffness has no clear physical unit; kept only for comparison); None or couple=0: no coupling.
      couple_tau  tendon damping ÷ tendon stiffness (s). Default 0 in this old grid function (written under implicitfast, where 0.1
                  kept the whole mattress oscillating). The column surfaces below run under the discrete integrator and need
                  COUPLE_TAU = 0.03 (see column_tendons): without it a hand released from 50 N was thrown 36 mm up.
      top         "bevel" (default): each block is a convex mesh whose top face is exactly one cell; bevel[1] m lower it extends
                  bevel[0] m further on every side, forming a sloped rim, and below that it has straight walls. Blocks do not
                  collide with each other, so the extensions hide inside the neighbours: with all blocks at the same height the
                  surface is perfectly flat with no seams; with neighbours differing by no more than bevel[1], what shows is a
                  slope (6 mm / 30 mm by default, about 11°) rather than a wall, and flat-bottomed things (books, remotes) pushed
                  across a seam ride up the slope. Only larger differences (a block pressed by a person next to its neighbour)
                  expose a straight wall. The outer edge of the surface is therefore bevel[0] larger than size on each side.
                  "box": each block is a box (2 mm larger than the pitch on each side). Cheapest collision, but a slightly pressed
                  block forms a small step with the next one and a flat-bottomed thing pushed slowly is stopped by it (measured: a
                  1 kg book could not be pushed across with 1.3 times its friction force); kept only for comparison.
      bevel       (width of the slope's extension, height of the slope), metres.
      friction, condim, solref, solimp   contact parameters of the surface; the default solref is the old hard 5 ms
                  (materials.SPECIAL["spring_surface"]): the softness comes from the springs, not from the contact.
      contype, conaffinity   default 0 / 1: blocks do not collide with each other (both contype 0) but collide with ordinary things
                  in the scene (1 / 1). They also collide with the carrying board and other parts of the same furniture (rails,
                  bed frame); exclude those with exclude_xml(), or the columns rest on the board and cannot sink at all.
      mask        optional boolean array of shape (nx, ny); cells with False are not generated (non-rectangular cushions, room
                  for a headboard).
      k_scale     optional array of shape (nx, ny): each block's stiffness and damping are multiplied by it (a sling seat firm at
                  the sides and soft in the middle, a firmer mattress edge). check_stable checks the stiffest block.
      eq_solref, eq_solimp   softness of the equality constraints with couple_mode="equality".

    Returns dict:
      asset     goes into <asset> (one mesh with top="bevel"; an empty string with "box").
      body      a string of <body> elements, goes into the parent body.
      tendon    goes into <tendon>.
      equality  goes into <equality>.
      info      dict: name, n, size, pos, pitch, k (stiffness per block N/m), c (damping N·s/m), m (mass per block kg), kc (coupling
                stiffness), travel, joints (nx x ny joint names, None where there is no cell), centers (nx x ny x 2, local x, y
                of each block centre).
    """
    nx, ny = int(n[0]), int(n[1])
    lx, ly = float(size[0]), float(size[1])
    px, py = lx / nx, ly / ny
    area = px * py
    k = k_area * area
    c = tau * k
    m = mass_area * area
    kc = couple * k if couple_mode in ("tendon", "equality") else 0.0
    h = travel + 0.02  # column height
    fr = " ".join(f"{v:g}" for v in friction)
    col = " ".join(f"{v:g}" for v in rgba)
    asset = ""
    if top == "bevel":
        w, hc = bevel
        v = [
            (sx * (px / 2 + e), sy * (py / 2 + e), z)
            for (e, z) in ((0.0, 0.0), (w, -hc), (w, -h))
            for sx in (-1, 1)
            for sy in (-1, 1)
        ]
        asset = f'<mesh name="{name}_blockmesh" vertex="{" ".join(f"{c:.5f}" for p in v for c in p)}"/>'
        shape = f'type="mesh" mesh="{name}_blockmesh"'
    else:
        shape = f'type="box" pos="0 0 {-h / 2:.4f}" size="{px / 2 + 0.002:.5f} {py / 2 + 0.002:.5f} {h / 2:.4f}"'
    xs = (np.arange(nx) + 0.5) * px - lx / 2
    ys = (np.arange(ny) + 0.5) * py - ly / 2
    ok = np.ones((nx, ny), bool) if mask is None else np.asarray(mask, bool)
    ks = np.ones((nx, ny)) if k_scale is None else np.asarray(k_scale, float)
    joints = [[None] * ny for _ in range(nx)]
    body = []
    for i in range(nx):
        for j in range(ny):
            if not ok[i, j]:
                continue
            jn = f"{name}_j{i}_{j}"
            joints[i][j] = jn
            # the joint's upper limit leaves 2 mm: the rest position does not touch the limit, so the limit is normally not in the solver
            body.append(
                f'<body name="{name}_b{i}_{j}" pos="{pos[0] + xs[i]:.5f} {pos[1] + ys[j]:.5f} {pos[2]:.5f}" gravcomp="1">'
                f'<joint name="{jn}" type="slide" axis="0 0 1" stiffness="{k * ks[i, j]:.6g}" damping="{spring_damping(c * ks[i, j], k * ks[i, j]):.6g}" '
                f'limited="true" range="{-travel:.4f} 0.002" solreflimit="0.005 1.5" solimplimit="0.95 0.99 0.001 0.5 2"/>'
                f'<inertial pos="0 0 {-h / 2:.4f}" mass="{m:.6g}" diaginertia="{m * 1e-3:.3g} {m * 1e-3:.3g} {m * 1e-3:.3g}"/>'
                f'<geom name="{name}_g{i}_{j}" {shape} '
                f'contype="{contype}" conaffinity="{conaffinity}" condim="{condim}" friction="{fr}" solref="{solref}" solimp="{solimp}" '
                f'group="{group}" rgba="{col}"/></body>'
            )
    tendon, equality = [], []
    if kc > 0:
        cc = couple_tau * kc
        for i in range(nx):
            for j in range(ny):
                for a, b in ((i + 1, j), (i, j + 1)):
                    if a >= nx or b >= ny or joints[i][j] is None or joints[a][b] is None:
                        continue
                    j1, j2 = joints[i][j], joints[a][b]
                    if couple_mode == "tendon":
                        tendon.append(
                            f'<fixed name="{name}_t{i}_{j}_{a}_{b}" stiffness="{kc:.6g}" damping="{cc:.6g}" springlength="0">'
                            f'<joint joint="{j1}" coef="1"/><joint joint="{j2}" coef="-1"/></fixed>'
                        )
                    else:
                        equality.append(
                            f'<joint name="{name}_e{i}_{j}_{a}_{b}" joint1="{j1}" joint2="{j2}" polycoef="0 1 0 0 0" '
                            f'solref="{eq_solref}" solimp="{eq_solimp}"/>'
                        )
    centers = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1)
    info = dict(
        name=name,
        n=(nx, ny),
        size=(lx, ly),
        pos=tuple(float(v) for v in pos),
        pitch=(px, py),
        k=k,
        c=c,
        m=m,
        kc=kc,
        k_scale=ks,
        travel=travel,
        joints=joints,
        centers=centers,
        couple_mode=couple_mode if kc > 0 else None,
    )
    return dict(asset=asset, body="\n".join(body), tendon="\n".join(tendon), equality="\n".join(equality), info=info)


# ---------------------------------------------------------------------------------------------------------------------
# Spring-column surfaces on the sections of furniture (the four mattress sections, armchair seat and back cushions, wheelchair
# cushion, pillows).
# The same idea as soft_surface() above, redone for the current settings (discrete integrator, Newton, tolerance 1e-15):
#   - the discrete integrator puts joint and tendon stiffness and damping into the solver metric M + hD + h²K (the Discrete-time
#     section of MuJoCo's computation/index.rst), so the three stability conditions of explicit integration
#     (k·dt² < m + c·dt, c·dt ≤ 1.5 m, damping ratio ≥ 0.7) are not hard limits here; the column mass is that of a real foam top
#     layer, not a heavier one chosen for stability; limit rows are implicit too.
#   - the column top is a convex piece with a large chamfer: the top face is one cell, chamfer metres lower it extends over metres
#     on each side (over = chamfer at 45°), and below that straight walls run down to the board. Blocks do not collide, and the
#     extensions hide inside the neighbours: with all blocks level the surface is flat; with a height difference within the
#     chamfer a slope shows; at any height difference the surface has no holes (every block reaches under its neighbours).
#     At the seam between sections the chamfer reaches across the seam (over_seam), so when the sections fold the chamfers of
#     both cover each other and the surface stays continuous.
#   - the sides are sloped too, so something pressed onto a seam or caught between two sections gets a normal force with a
#     component along the column axis; the columns give way (against their springs) instead of clamping it rigidly.
#   - a fixed tendon (coefficients +1/−1) with stiffness between neighbouring columns: shear coupling (Pasternak foundation), so a
#     person over a large area sinks deep while a hand or a small object over a small area sinks little.
# Further notes:
#   - Column geoms get priority 1 so the contact uses the column's own stiff solref; with the resident's direct-stiffness tissue
#     contact (under-damped) the light columns chattered and Newton needed 20-40 iterations per step.
#   - Tendon couplings get damping (couple_tau x stiffness, set by the caller): otherwise the modes carried by the tendons are
#     under-damped. Columns on a body welded to the world must share one tree (_tree_base in benchmark/shared/soft.py): MuJoCo islands ignore
#     passive tendons, so separate column trees fall asleep one by one and keep the resident awake.
#   - drop: per-column top offset for shaped tops (pillow crown).


def column_mesh(ax, ay, height, over, chamfer):
    """Vertices of a column's convex piece (column frame: z outward along the column axis, top face at z = 0). ax, ay: half sizes
    of the top face; over = (−x, +x, −y, +y) widths of the chamfer extension on the four sides; chamfer: chamfer height (shared by
    all sides; a side with over 0 is a straight wall); height: column height (top face to bottom). Returns a (12, 3) array."""
    wmx, wpx, wmy, wpy = (float(v) for v in over)
    hc = min(float(chamfer), float(height) * 0.5)
    v = []
    for dx0, dx1, dy0, dy1, z in ((0, 0, 0, 0, 0.0), (wmx, wpx, wmy, wpy, -hc), (wmx, wpx, wmy, wpy, -float(height))):
        for sx in (-1, 1):
            for sy in (-1, 1):
                v.append((sx * ax + (dx1 if sx > 0 else -dx0), sy * ay + (dy1 if sy > 0 else -dy0), z))
    return np.array(v)


def column_surface(
    name,
    segments,
    ny,
    pitch_x,
    k_area,
    tau=0.03,
    mass_area=8.0,
    couple=2.0,
    travel=0.10,
    over_in=0.03,
    over_seam=0.06,
    chamfer=0.03,
    friction=(0.5, 0.02, 0.003),
    condim=3,
    solref="0.005 1.5",
    solimp="0.99 0.999 0.001 0.5 2",
    contype=1,
    conaffinity=1,
    group=3,
    rgba=(0.82, 0.84, 0.80, 1.0),
    gravcomp=True,
    k_scale=None,
    couple_across=True,
    edge_over=0.0,
    limit_solref="0.005 1.5",
    limit_solimp="0.95 0.99 0.001 0.5 2",
    shape="mesh",
    priority=0,
    knee=0.0,
    k2_ratio=0.0,
    drop=None,
    short_base=None,
):
    """MJCF fragments of a spring-column surface in several sections.

    segments: the sections in order from one end to the other, each a dict:
      body      name of the body that carries it (the columns become its children)
      pos, quat pose of the surface frame in that body: x along the section's length (the same direction for all sections, from the
                first towards the last), y across, z the surface normal (outward), origin on the unloaded top surface
      x, y      extent of this section in the surface frame, (x0, x1), (y0, y1)
      depth     column height (top surface to the carrying face, m)
      nx        optional, cell count of this section along x (otherwise rounded from pitch_x)
    ny: cell count across (the same for all sections). k_area: indentation stiffness N/m³ (each block's spring stiffness = k_area x
    area); tau: rebound time constant (damping = tau x stiffness); mass_area: moving mass per square metre (kg/m², about 5–10 for a
    real foam top layer); couple: stiffness of the tendon between neighbouring columns ÷ each block's stiffness (shear coupling);
    travel: maximum sink (lower joint limit, a hard stop at the bottom); over_in / over_seam: chamfer extension within a section /
    at a seam; chamfer: chamfer height;
    edge_over: how far the outer edge (−x of the first section, +x of the last, ±y on both sides) extends (default 0: the outer
    edge is a straight wall and does not touch the rails);
    k_scale: optional {(section, i, j): factor} or a callable f(section, i, j) -> factor, multiplying stiffness and damping (a
    firmer edge, softer at a seam);
    knee, k2_ratio: two-stage linear "stiffer the deeper" (once the comfort layer of a care mattress is compressed, the support
    layer below carries the load): beyond a sink of knee metres each block gets another k2_ratio x stiffness (a fixed tendon per
    block containing only its own joint, springlength written as the dead band [-knee, 1], treated implicitly under the discrete
    integrator like the joint spring). 0 = off.
    drop: optional callable f(segment, i, j) -> metres: that column's top sits this much below the surface plane (a shaped top
    such as a pillow's crown); its bottom stays where it was, so the column is shorter and its travel is capped to fit.
    short_base: None (default) = each column's collision shape runs from its top down to the base plane (depth), so a sunk column
    pokes `sink` below the base. A number = shorten the shape to (column height - travel + short_base), so even fully sunk its
    bottom stays short_base below the base plane (pillow: the slab thickness), and nothing under the cushion is ever hit.
    couple_across: columns on both sides of a seam are joined by tendons too. shape: "mesh" (chamfered convex piece, default) |
    "box" (a box: the top face one cell, each side extended by half of over, no slope, cheapest collision, only for comparison).
    Returns dict(asset, inserts {body name: xml}, tendon, info). info: name, cols (one entry per block: section, i (global row), j,
    body, joint, geom, parent, center (surface coordinates), k, c, m), grid ((row, j) -> block index), neighbors ([(a, b)] block
    index pairs, adjacent or adjacent across a seam), segments (parent, pos, quat, x, y, depth, nx, pitch of each section),
    params. The caller generates the exclusions for its scene (see column_excludes)."""

    def q2m(q):
        w, x, y, z = q
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )

    fr = " ".join(f"{v:g}" for v in friction)
    col = " ".join(f"{v:g}" for v in rgba)
    meshes, inserts, cols, grid = {}, {}, [], {}

    def shape_xml(mesh, key):
        if shape == "mesh":
            return f'type="mesh" mesh="{mesh}"'
        ax, ay, H, wmx, wpx, wmy, wpy = key
        hx, hy = ax + 0.25 * (wmx + wpx), ay + 0.25 * (wmy + wpy)
        ox, oy = 0.5 * (wpx - wmx) * 0.5, 0.5 * (wpy - wmy) * 0.5
        return f'type="box" size="{hx:.5f} {hy:.5f} {H / 2:.5f}" pos="{ox:.5f} {oy:.5f} {-H / 2:.5f}"'

    seg_info = []
    row0 = 0
    nseg = len(segments)
    for s, sg in enumerate(segments):
        x0, x1 = (float(v) for v in sg["x"])
        y0, y1 = (float(v) for v in sg["y"])
        nx = int(sg.get("nx") or max(1, round((x1 - x0) / pitch_x)))
        px, py = (x1 - x0) / nx, (y1 - y0) / ny
        area = px * py
        R = q2m(sg["quat"])
        P = np.asarray(sg["pos"], float)
        H = float(sg["depth"])
        seg_info.append(
            dict(
                parent=sg["body"],
                pos=P.tolist(),
                quat=list(sg["quat"]),
                x=(x0, x1),
                y=(y0, y1),
                depth=H,
                nx=nx,
                pitch=(px, py),
                row0=row0,
            )
        )
        for i in range(nx):
            for j in range(ny):
                ks = 1.0
                if callable(k_scale):
                    ks = float(k_scale(s, i, j))
                elif k_scale:
                    ks = float(k_scale.get((s, i, j), 1.0))
                k = k_area * area * ks
                c = tau * k
                m = mass_area * area
                dr = float(drop(s, i, j)) if callable(drop) else 0.0
                Hc = H - dr
                trav = min(travel, max(Hc - 0.003, 0.005))
                wmx = (over_seam if s > 0 else edge_over) if i == 0 else over_in
                wpx = (over_seam if s < nseg - 1 else edge_over) if i == nx - 1 else over_in
                wmy = edge_over if j == 0 else over_in
                wpy = edge_over if j == ny - 1 else over_in
                Hg = (
                    Hc
                    if short_base is None
                    else min(Hc, max(Hc - trav + float(short_base), float(chamfer) + 0.005, 0.01))
                )
                key = (round(px / 2, 5), round(py / 2, 5), round(Hg, 4), wmx, wpx, wmy, wpy)
                if key not in meshes:
                    meshes[key] = f"{name}_m{len(meshes)}"
                mesh = meshes[key]
                cx, cy = x0 + (i + 0.5) * px, y0 + (j + 0.5) * py
                p = P + R @ np.array([cx, cy, -dr])
                gi = row0 + i
                bname, jname, gname = f"{name}_c{gi}_{j}", f"{name}_j{gi}_{j}", f"{name}_proxy_c{gi}_{j}"
                q = sg["quat"]
                gc = ' gravcomp="1"' if gravcomp else ""
                xml = (
                    f'<body name="{bname}" pos="{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" quat="{q[0]:.7f} {q[1]:.7f} {q[2]:.7f} {q[3]:.7f}"{gc}>'
                    f'<joint name="{jname}" type="slide" axis="0 0 1" stiffness="{k:.6g}" damping="{spring_damping(c, k):.6g}" limited="true" '
                    f'range="{-trav:.4f} 0.002" solreflimit="{limit_solref}" solimplimit="{limit_solimp}"/>'
                    f'<inertial pos="0 0 {-Hc / 2:.4f}" mass="{m:.6g}" diaginertia="{m * 1e-3:.3g} {m * 1e-3:.3g} {m * 1e-3:.3g}"/>'
                    f'<geom name="{gname}" {shape_xml(mesh, key)} contype="{contype}" conaffinity="{conaffinity}" condim="{condim}" '
                    f'friction="{fr}" solref="{solref}" solimp="{solimp}" priority="{int(priority)}" group="{group}" rgba="{col}"/></body>'
                )
                inserts[sg["body"]] = inserts.get(sg["body"], "") + xml
                grid[(gi, j)] = len(cols)
                cols.append(
                    dict(
                        seg=s,
                        i=gi,
                        li=i,
                        j=j,
                        body=bname,
                        joint=jname,
                        geom=gname,
                        parent=sg["body"],
                        center=(cx, cy),
                        k=k,
                        c=c,
                        m=m,
                        drop=dr,
                    )
                )
        row0 += nx
    asset = ""
    for key, mn in meshes.items() if shape == "mesh" else ():
        ax, ay, H, wmx, wpx, wmy, wpy = key
        V = column_mesh(ax, ay, H, (wmx, wpx, wmy, wpy), chamfer)
        asset += f'<mesh name="{mn}" vertex="{" ".join(f"{c:.6f}" for c in V.ravel())}"/>'
    nbr = []
    seg_of_row = {}
    for s, si in enumerate(seg_info):
        for i in range(si["nx"]):
            seg_of_row[si["row0"] + i] = s
    for (gi, j), a in grid.items():
        for gi2, j2 in ((gi + 1, j), (gi, j + 1)):
            b = grid.get((gi2, j2))
            if b is None:
                continue
            if gi2 != gi and seg_of_row[gi2] != seg_of_row[gi] and not couple_across:
                continue
            nbr.append((a, b))
    tendon = []
    if couple > 0:
        for a, b in nbr:
            kc = couple * 0.5 * (cols[a]["k"] + cols[b]["k"])
            tendon.append(
                f'<fixed name="{name}_t{a}_{b}" stiffness="{kc:.6g}" springlength="0">'
                f'<joint joint="{cols[a]["joint"]}" coef="1"/><joint joint="{cols[b]["joint"]}" coef="-1"/></fixed>'
            )
    if knee > 0 and k2_ratio > 0:
        for a, c in enumerate(cols):
            tendon.append(
                f'<fixed name="{name}_d{a}" stiffness="{k2_ratio * c["k"]:.6g}" springlength="{-knee:.4f} 1">'
                f'<joint joint="{c["joint"]}" coef="1"/></fixed>'
            )
    info = dict(
        name=name,
        cols=cols,
        grid=grid,
        neighbors=nbr,
        segments=seg_info,
        ny=ny,
        knee=knee,
        k2_ratio=k2_ratio,
        params=dict(
            k_area=k_area,
            tau=tau,
            mass_area=mass_area,
            couple=couple,
            travel=travel,
            over_in=over_in,
            over_seam=over_seam,
            chamfer=chamfer,
            solref=solref,
            solimp=solimp,
            friction=list(friction),
            contype=contype,
            conaffinity=conaffinity,
        ),
    )
    return dict(asset=asset, inserts=inserts, tendon="".join(tendon), info=info)


# Coupling of spring-column surfaces, the values S01's measurements were taken with (a 20 / 35 / 50 N palm sinks 9 / 16 / 21 mm in the
# care-bed mattress): tendon stiffness = COUPLE x the mean stiffness of the two columns, tendon damping =
# COUPLE_TAU x its stiffness (without damping a 0.4 kg hand released from 50 N was thrown 36 mm up). Every surface uses these unless a
# measurement on that surface says otherwise.
COUPLE = 2.0
COUPLE_TAU = 0.03


def column_tendons(info, couple=COUPLE, couple_tau=COUPLE_TAU):
    """The <fixed> tendons of a column surface (column_surface's info): one per neighbouring pair (info["neighbors"]) with stiffness
    couple x the mean column stiffness and damping couple_tau x that stiffness, plus the dead-band "stiffer the deeper" tendons when
    the surface was made with knee / k2_ratio. The one writer for every room (call column_surface with couple=0 and add these, or use
    them in place of its own undamped string); they go into the scene through the contact string
    (</contact><tendon>...</tendon><contact>), as the room model has no tendon slot. couple 0 gives only the dead-band tendons."""
    out = []
    for a, b in info["neighbors"] if couple > 0 else ():
        ca, cb = info["cols"][a], info["cols"][b]
        kc = float(couple) * 0.5 * (ca["k"] + cb["k"])
        dmp = float(couple_tau) * kc
        dx = f' damping="{dmp:.6g}"' if dmp > 0 else ""
        out.append(
            f'<fixed name="{info["name"]}_t{a}_{b}" stiffness="{kc:.6g}" springlength="0"{dx}>'
            f'<joint joint="{ca["joint"]}" coef="1"/><joint joint="{cb["joint"]}" coef="-1"/></fixed>'
        )
    kn, r2 = float(info.get("knee") or 0), float(info.get("k2_ratio") or 0)
    if kn > 0 and r2 > 0:
        for a, c in enumerate(info["cols"]):
            out.append(
                f'<fixed name="{info["name"]}_d{a}" stiffness="{r2 * c["k"]:.6g}" springlength="{-kn:.4f} 1"><joint joint="{c["joint"]}" coef="1"/></fixed>'
            )
    return "".join(out)


def column_excludes(info, bodies, self_pairs=True):
    """A string of <exclude>: each column with every body in bodies; with self_pairs=True also neighbouring column pairs
    (including across a seam and diagonally). Columns have the same contype/conaffinity as ordinary objects (1 / 1), so blocks are
    kept from colliding with each other by these exclusions."""
    # parent included: when the parent body is welded to the world (armchair), the engine does not skip the parent-child pair itself
    out = [f'<exclude body1="{b}" body2="{c["body"]}"/>' for c in info["cols"] for b in bodies]
    if self_pairs:
        g = info["grid"]
        seen = set()
        for (gi, j), a in g.items():
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    b = g.get((gi + di, j + dj))
                    if b is None or b == a or (min(a, b), max(a, b)) in seen:
                        continue
                    seen.add((min(a, b), max(a, b)))
                    out.append(f'<exclude body1="{info["cols"][a]["body"]}" body2="{info["cols"][b]["body"]}"/>')
    return "".join(out)


def column_qadr(model, info):
    """qpos index of each column (array, in the order of info["cols"])."""
    return np.array([model.jnt_qposadr[model.joint(c["joint"]).id] for c in info["cols"]], int)


def column_sink(model, data, info, adr=None):
    """How far each column has sunk now (m, down is positive), in the order of info["cols"]."""
    adr = column_qadr(model, info) if adr is None else adr
    return -data.qpos[adr]


def exclude_xml(info, bodies):
    """A string of <exclude> for <contact>: no collision between each block and every body in bodies.
    Required for the carrying board itself (sinking columns pass through it; MuJoCo skips only the direct parent automatically,
    and not even that when the parent is fixed to the world), and for parts of the same furniture that touch the mattress sides
    (rails, headboard, armrests)."""
    return "\n".join(
        f'<exclude body1="{b}" body2="{info["name"]}_b{i}_{j}"/>'
        for b in bodies
        for i in range(info["n"][0])
        for j in range(info["n"][1])
        if info["joints"][i][j] is not None
    )


def check_stable(info, dt):
    """Returns (stable enough, explanation). Three conditions, all measured:
    1. joint springs are integrated explicitly: k·dt² < m + c·dt (as need_stable in src/robocare/behaviors/core.py); k is taken
       for the worst mode (this block down, its four neighbours up): k + 8·kc.
    2. the damping must not be much larger than the mass: c·dt ≤ 1.5 m (see tau in soft_surface; measured stable at 0.2–1.7,
       loaded blocks keep jittering at 4, 10, 20; 3.3 is stable with bevelled tops and jitters with box tops).
    3. the damping must not be too small either: each block's own damping ratio c / (2·sqrt(k·m)) ≥ 0.7 (measured stable from
       0.71, loaded blocks jitter at 0.45 and below)."""
    smax, smin = float(np.max(info["k_scale"])), float(np.min(info["k_scale"]))
    kk = info["k"] * smax + 8.0 * info["kc"]
    lhs, rhs = kk * dt * dt, info["m"] + info["c"] * smax * dt
    wdt = math.sqrt(kk / info["m"]) * dt
    r = info["c"] * smax * dt / info["m"]
    zeta = info["c"] * smin / (2.0 * math.sqrt(info["k"] * smin * info["m"]))
    ok = lhs < rhs and r <= 1.5 and zeta >= 0.7
    return (
        ok,
        f"k·dt² = {lhs:.2e} vs m + c·dt = {rhs:.2e} kg, ω·dt = {wdt:.2f}, c·dt/m = {r:.2f}, damping ratio {zeta:.2f}",
    )


def joint_ids(model, info):
    """(nx, ny) array of qpos indices, -1 for missing cells."""
    nx, ny = info["n"]
    adr = -np.ones((nx, ny), int)
    for i in range(nx):
        for j in range(ny):
            if info["joints"][i][j] is not None:
                adr[i, j] = model.jnt_qposadr[model.joint(info["joints"][i][j]).id]
    return adr


def sink_field(model, data, info, adr=None):
    """How far each block has sunk now (m, down is positive), shape (nx, ny). The renderer uses it to deform the mattress and sheet
    surfaces."""
    adr = joint_ids(model, info) if adr is None else adr
    q = np.where(adr >= 0, data.qpos[np.maximum(adr, 0)], 0.0)
    return -q


# ---------------------------------------------------------------------------------------------------------------------
# How a body that does not collide (a posed resident) presses the mattress: the force on each block is computed from the pose and
# applied directly to the block's joint. The body stays posed and collides with nothing, so its motion is not affected by physics;
# the mattress still sinks under its weight and things nearby still feel the hollow.


def underside(model, data, info, geom_ids, parent_body, sub=3):
    """Height of the body's underside above the unloaded mattress surface. Returns (nx, ny) in metres; +inf where no body is above
    the block, negative where it is already pressed below the surface.
    geom_ids: the body's collision geoms (only capsules and spheres count; a posed resident's collision shapes are capsules);
    parent_body: name of the body that carries the surface. Each block takes the lowest of sub x sub sample points."""
    import mujoco

    b = model.body(parent_body).id
    R, t = data.xmat[b].reshape(3, 3), data.xpos[b]
    nx, ny = info["n"]
    px, py = info["pitch"]
    off = (np.arange(sub) + 0.5) / sub - 0.5
    cx = info["centers"][..., 0][:, :, None, None] + off[None, None, :, None] * px  # (nx, ny, sub, sub)
    cy = info["centers"][..., 1][:, :, None, None] + off[None, None, None, :] * py
    h = np.full(cx.shape, np.inf)
    for g in geom_ids:
        gt = int(model.geom_type[g])
        r = float(model.geom_size[g, 0])
        c = (data.geom_xpos[g] - t) @ R - np.array(info["pos"])  # centre in the surface frame
        if gt == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            ax = (data.geom_xmat[g].reshape(3, 3)[:, 2]) @ R
            ts = np.linspace(-1, 1, 13) * float(model.geom_size[g, 1])
        elif gt == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            ax, ts = np.zeros(3), np.zeros(1)
        else:
            continue
        for tt in ts:  # a capsule as a row of spheres along its axis
            p = c + ax * tt
            d2 = (cx - p[0]) ** 2 + (cy - p[1]) ** 2
            under = p[2] - np.sqrt(np.maximum(r * r - d2, 0.0))
            h = np.minimum(h, np.where(d2 < r * r, under, np.inf))
    return h.min(axis=(2, 3))


# ------------------------------------------------------------------ soft-thing definitions (benchmark/<scene>/data/soft.json)
DEFAULT_CONTACT = dict(friction=0.5, condim=3, selfcollide="none", passive=False)
# Every soft thing is a flex: a definition that writes no contact numbers takes the flex cloth class. Numbers written without a
# class are a body's own calibrated direct form (the armchair, the mattress, the pinch-set volumes).
DEFAULT_CLASS = "cloth_flex"


def _with_defaults(spec):
    """Fill in the contact defaults. An entry that names a contact class ("contact_class": a CONTACT or SPECIAL class of
    materials, e.g. "soft", "cloth_flex") takes its solref and solimp from that class, the single source; writing numbers next to a
    class name is an error. An entry with neither takes DEFAULT_CLASS."""
    given = spec.get("contact") or {}
    contact = dict(DEFAULT_CONTACT, **given)
    cls = contact.get("contact_class")
    if cls is None and "solref" not in given and "solimp" not in given:
        cls = contact["contact_class"] = DEFAULT_CLASS
    if cls is not None:
        if "solref" in given or "solimp" in given:
            raise ValueError(
                f"soft definition {spec.get('name', '?')}: contact_class {cls!r} with its own solref/solimp"
            )
        c = materials.contact_class(cls)
        contact.update(solref=c["solref"], solimp=c["solimp"])
    spec["contact"] = contact
    return spec


def load_all(path):
    """Every definition in a definitions file (one top-level key per soft thing, e.g. benchmark/s01/data/soft.json):
    {key: definition} in file order, each with the contact defaults filled in."""
    return {k: _with_defaults(v) for k, v in _definitions(path).items()}


def load(path, name=None):
    """One definition with the contact defaults filled in: the entry `name` of a definitions file, or (name=None) a file that
    holds a single definition."""
    spec = _definitions(path)
    return _with_defaults(spec[name] if name is not None else spec)


def _definitions(path):
    """The definitions of a file: a room's data/soft.json (its "bodies"; each entry's "notes" are the sources and reasons, for
    the reader) or a YAML definitions file."""
    if path.endswith(".json"):
        import json

        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        data = data.get("bodies", data)
        return {
            k: ({a: b for a, b in v.items() if a != "notes"} if isinstance(v, dict) else v) for k, v in data.items()
        }
    import yaml

    with open(path) as f:
        return yaml.safe_load(f) or {}


def flex_xml(spec, pos=(0, 0, 1.0), euler=(0, 0, 0), name=None):
    kind, grid, size = spec["kind"], float(spec["grid_m"]), [float(s) for s in spec["size_m"]]
    if kind == "cloth":
        count, dim = (int(round(size[0] / grid)) + 1, int(round(size[1] / grid)) + 1, 1), 2
    elif kind == "volume":
        count, dim = tuple(max(int(round(s / grid)) + 1, 2) for s in size), 3
    else:
        count, dim = (int(round(size[0] / grid)) + 1, 1, 1), 1
    spacing = [grid] * 3 if kind != "volume" else [s / (c - 1) for s, c in zip(size, count)]
    contact = spec["contact"]
    import mujoco

    if contact["passive"] and hasattr(mujoco.MjModel, "flex_ipc"):
        raise ValueError("Explicit passive flex contact needs separate calibration on 4.2")
    passive = ' passive="true"' if contact["passive"] else ""
    elasticity = " ".join(f'{k}="{v}"' for k, v in (spec.get("elasticity") or {}).items())
    extra = ""
    if spec.get("dof", "full") != "full":
        extra = f' dof="{spec["dof"]}" cellcount="{" ".join(str(c) for c in spec.get("cellcount", (1, 1, 1)))}"'
    return (
        f'<flexcomp name="{name or spec["name"]}" type="grid" count="{count[0]} {count[1]} {count[2]}" '
        f'spacing="{spacing[0]:.5f} {spacing[1]:.5f} {spacing[2]:.5f}" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" '
        f'euler="{euler[0]} {euler[1]} {euler[2]}" dim="{dim}" mass="{spec["mass_kg"]}" radius="{spec.get("radius_m", 0.005)}"{extra}>'
        f'<contact selfcollide="{contact["selfcollide"]}"{passive} condim="{contact["condim"]}" '
        f'friction="{contact["friction"]}" solref="{contact["solref"]}" solimp="{contact["solimp"]}"'
        # priority / margin / gap are written only when given
        + "".join(f' {k}="{contact[k]}"' for k in ("priority", "margin", "gap") if contact.get(k) is not None)
        + "/>"
        + (f"<elasticity {elasticity}/>" if elasticity else "")
        + (_rope_edge(spec) if kind == "rope" else "")
        + "</flexcomp>"
    )


def _rope_edge(spec):
    """1-D flex (cords, ropes): edge lengths are held by equality constraints (MuJoCo docs, XML reference flex/elasticity,
    Limitations: 1-D elasticity covers only bending and twisting, stretching needs the edge equality constraint; edge stiffness /
    damping are not supported by the discrete integrator); the bending stiffness comes from the elasticity's young and the round
    cross-section I = π r⁴ / 4 (discrete elastic rod DER, r is radius_m)."""
    # edge equalities without their own edge_solref: the constraint class (materials.constraint_solref); with MuJoCo's default 0.02
    # a 1.5 m cord is stretched 2.5-23% and the stored elastic energy throws the whole cord up when released (0.59 N lifted a
    # 0.67 N cord to 3.9 m)
    sr = (spec.get("contact") or {}).get("edge_solref") or materials.constraint_solref()
    return f' <edge equality="true" solref="{sr}"/>'
