"""Soft surfaces (mattresses, cushions): the top surface is split into a grid of rigid columns, each on a slide joint with a spring
and damping.

Why: a MuJoCo contact is a spring "in the acceleration sense", so how deep something sinks at rest does not depend on how heavy it
is, and no choice of contact parameters gives "a person sitting down sinks a few centimetres, a cup set down hardly sinks".
A joint spring is a real force spring (N/m): the higher the pressure, the deeper the sink.

This module only produces MJCF fragments (strings) and does not depend on scene or asset code. column_surface() builds a surface,
column_excludes() the contact exclusions for the furniture that carries it. load() and flex_xml() read and write cloth.

Coordinates: the fragment goes into the body that holds the board carrying it. Local x is the length, y the width, z the board normal
(columns slide along z). The board turns with its parent body (the backrest of the care bed raised) and the columns slide along the
board normal.
"""

import numpy as np

from robocare.physics import materials
from robocare.physics.materials import spring_damping

# ---------------------------------------------------------------------------------------------------------------------
# Spring-column surfaces on the sections of furniture (the four mattress sections, armchair seat and back cushions, wheelchair
# cushion, pillows).
# For the current settings (discrete integrator, Newton, tolerance 1e-15):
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


# ---------------------------------------------------------------------------------------------------------------------
# How a body that does not collide (a posed resident) presses the mattress: the force on each block is computed from the pose and
# applied directly to the block's joint. The body stays posed and collides with nothing, so its motion is not affected by physics;
# the mattress still sinks under its weight and things nearby still feel the hollow.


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
