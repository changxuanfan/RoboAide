"""water_fx: running water for the renderer (taps, showers), driven by the behaviour layer's flow state.

The physics of water is a quantity per container (roboaide/behaviors/fields.py LiquidField); a Faucet with fx=True also publishes
its running jet (outlet, flow rate, where it lands). LiquidField.shapes() turns that into a "jet" shape and the render process draws
it here. Nothing here touches the physics; a scene without fx taps draws exactly what it drew before.

Looks (the `pattern` of the jet):
  laminar  a kitchen or basin tap with an aerator: a clear, slightly white-veined column that narrows as it falls (continuity:
           r(h) = r0 * sqrt(v0 / v(h)), v(h) = sqrt(v0^2 + 2 g h)), with travelling surface ripples and a slow twist, a crown of
           droplets and spreading rings where it lands (rings on a water surface, a thin sheet on a solid one)
  spray    a hand shower: many thin streams from the spray face, slightly diverging, each with its own droplet break-up
  bundle   an overhead rain shower: a wider disc of nozzles, straighter streams

Geometry is rebuilt every frame from the shape (deterministic: the ripple phase comes from the jet's own numbers, so the same
state gives the same picture). The mesh functions are pure numpy so that they can be tested outside Blender.
"""
import math

import numpy as np

G = 9.81
ACTIVE = False          # set once a jet has been drawn (the worker then also hides jets that stopped)


# ------------------------------------------------------------------------------------------------------------- geometry (numpy)
def column(top, z_end, rate_lps, r0=0.011, seg=28, dz=0.003, phase=0.0, twist=1.6, aeration=2.2):
    """A tap's falling column: (verts [N, 3], faces [[i, j, k, l], ...], radius at the bottom). top: outlet centre; z_end: where it
    lands. The column is the volume the flow fills (cross-section Q / v, times the aerator's air fraction: an aerated kitchen jet is
    about half air, so it is wider and milkier than a plain one), with a minimum so that a trickle stays visible."""
    top = np.asarray(top, float)
    h = max(top[2] - z_end, 0.004)
    q = max(rate_lps, 1e-6) * 1e-3                                     # m^3/s
    a0 = math.pi * r0 * r0
    v0 = max(q / a0, 0.02)
    n = max(int(h / dz), 4)
    s = np.linspace(0.0, h, n + 1)                                     # fall distance of each ring
    v = np.sqrt(v0 * v0 + 2 * G * s)
    r = np.sqrt(aeration * q / (math.pi * v))
    r = np.maximum(r, 0.0007)
    r[0] = min(r0, max(r[0], 0.004))                                   # the aerator's mouth
    th = np.linspace(0.0, 2 * math.pi, seg, endpoint=False)
    # surface detail: travelling ripples (varicose and sinuous modes) that grow as the jet thins, and a slow twist of the pattern
    grow = 0.35 + 0.65 * (s / h)
    ang = th[None, :] + twist * s[:, None] / 0.25
    rip = (0.07 * np.sin(3 * ang + 2 * math.pi * s[:, None] / 0.045 + phase)
           + 0.05 * np.sin(2 * ang - 2 * math.pi * s[:, None] / 0.071 + 1.7 * phase)
           + 0.035 * np.sin(2 * math.pi * s[:, None] / 0.019 + 0.6 * phase)) * grow[:, None]
    rr = r[:, None] * (1.0 + rip)
    wob = 0.0006 * grow * np.sin(2 * math.pi * s / 0.11 + phase)        # the whole column sways a little
    x = top[0] + rr * np.cos(th)[None, :] + wob[:, None]
    y = top[1] + rr * np.sin(th)[None, :]
    zz = np.broadcast_to((top[2] - s)[:, None], rr.shape)
    verts = np.stack([x, y, zz], -1).reshape(-1, 3)
    faces = []
    for i in range(n):
        for j in range(seg):
            a, b = i * seg + j, i * seg + (j + 1) % seg
            faces.append([a, b, b + seg, a + seg])
    c0 = len(verts)
    verts = np.vstack([verts, [top], [[top[0] + wob[-1], top[1], top[2] - h]]])
    faces += [[c0, (j + 1) % seg, j] for j in range(seg)]
    faces += [[c0 + 1, n * seg + j, n * seg + (j + 1) % seg] for j in range(seg)]
    return verts, faces, float(r[-1]), float(v[-1])


def splash(center, r_jet, v_land, onto="water", phase=0.0, n_drops=16, rings=3):
    """Where the jet lands: a crown of droplets thrown out and up, and spreading rings (water) or a thin radial sheet (solid).
    Returns (verts, faces) of small closed shapes."""
    c = np.asarray(center, float)
    verts, faces = [], []

    def blob(p, rx, rz, k=8):
        """A small elongated droplet (octahedron-like lens) at p."""
        base = len(verts)
        th = np.linspace(0, 2 * math.pi, k, endpoint=False)
        verts.append([p[0], p[1], p[2] + rz])
        for t in th:
            verts.append([p[0] + rx * math.cos(t), p[1] + rx * math.sin(t), p[2]])
        verts.append([p[0], p[1], p[2] - rz])
        for i in range(k):
            a, b = base + 1 + i, base + 1 + (i + 1) % k
            faces.append([base, a, b])
            faces.append([base + k + 1, b, a])

    rng = np.random.default_rng(int(abs(phase) * 1000) % (2 ** 31))
    crown = r_jet * (2.2 + 0.25 * v_land)
    hmax = min(0.025, 0.004 * v_land * v_land + 0.003)
    for i in range(n_drops):
        t = 2 * math.pi * (i + 0.3 * rng.random()) / n_drops
        d = crown * (0.8 + 0.5 * rng.random())
        hz = hmax * (0.3 + 0.7 * rng.random())
        rx = max(0.0012, r_jet * (0.30 + 0.15 * rng.random()))
        blob([c[0] + d * math.cos(t), c[1] + d * math.sin(t), c[2] + hz], rx, rx * 1.8)
    # the collar where the column meets the surface
    k = 24
    base = len(verts)
    for j, (rad, hz) in enumerate(((r_jet * 1.15, 0.0015), (r_jet * 1.9, 0.0008), (r_jet * 2.6, 0.0))):
        for i in range(k):
            t = 2 * math.pi * i / k
            verts.append([c[0] + rad * math.cos(t), c[1] + rad * math.sin(t), c[2] + hz])
    for j in range(2):
        for i in range(k):
            a, b = base + j * k + i, base + j * k + (i + 1) % k
            faces.append([a, b, b + k, a + k])
    # aerated foam where the jet strikes: a low white dome (material 1)
    foam_face0 = len(faces)
    base = len(verts)
    fk, fr = 20, r_jet * 2.4
    for j, (rad, hz) in enumerate(((0.0, 0.0035), (fr * 0.55, 0.0028), (fr, 0.0006))):
        for i in range(fk if rad > 0 else 1):
            t = 2 * math.pi * i / fk + 0.4 * j
            verts.append([c[0] + rad * math.cos(t), c[1] + rad * math.sin(t), c[2] + hz])
    for i in range(fk):
        faces.append([base, base + 1 + (i + 1) % fk, base + 1 + i])
        a, b = base + 1 + i, base + 1 + (i + 1) % fk
        faces.append([a, b, b + fk, a + fk])
    foam_faces = list(range(foam_face0, len(faces)))
    # spreading rings on water, a radial sheet on a solid surface
    # A shallow, broken capillary wave fades with distance. A dry
    # surface gets just the wet collar instead of concentric target rings.
    for m in range(rings if onto == "water" else 0):
        rad = crown * (1.6 + 1.3 * m + 0.6 * ((phase * 0.37 + m * 0.31) % 1.0))
        w = rad * 0.042 / (1 + .6 * m)
        hz = 0.0009 / (1 + m) if onto == "water" else 0.0004
        base = len(verts)
        for i in range(48):
            t = 2 * math.pi * i / 48
            crest = rad * (1. + .04 * math.sin(5*t + phase) + .025 * math.cos(9*t + m))
            width = w * (.6 + .4 * math.cos(4*t - phase + m))
            for rr, z in ((crest - width, 0.0), (crest, hz), (crest + width, 0.0)):
                verts.append([c[0] + rr * math.cos(t), c[1] + rr * math.sin(t), c[2] + z + 0.0002])
        for i in range(48):
            a, b = base + 3 * i, base + 3 * ((i + 1) % 48)
            faces.append([a, b, b + 1, a + 1])
            faces.append([a + 1, b + 1, b + 2, a + 2])
    splash.foam_faces = foam_faces
    return np.asarray(verts, float), faces


def spray(top, z_end, rate_lps, face_r=0.05, nozzles=36, spread_deg=6.0, line_r=0.0007, phase=0.0, straight=False):
    """A shower: thin streams from nozzles on concentric rings of the spray face; each falls straight (bundle) or diverges a few
    degrees and breaks into droplets in its lower part. Returns (verts, faces)."""
    top = np.asarray(top, float)
    h = max(top[2] - z_end, 0.01)
    verts, faces = [], []
    rng = np.random.default_rng(int(abs(phase) * 997) % (2 ** 31))
    pts = []
    rings = max(1, int(round(math.sqrt(nozzles / 3))))
    for ring in range(rings):
        rad = face_r * (ring + 1) / (rings + 0.3)
        cnt = max(6, int(nozzles * (ring + 1) / sum(range(1, rings + 1))))
        pts += [(rad * math.cos(2 * math.pi * k / cnt + ring * 0.4), rad * math.sin(2 * math.pi * k / cnt + ring * 0.4)) for k in range(cnt)]
    tilt = 0.0 if straight else math.tan(math.radians(spread_deg))
    seg = 6
    for (px, py) in pts:
        d = math.hypot(px, py) / max(face_r, 1e-6)
        dx, dy = px / max(math.hypot(px, py), 1e-9) * tilt * d, py / max(math.hypot(px, py), 1e-9) * tilt * d
        brk = h * (0.55 + 0.3 * rng.random())                         # break-up length: below it, droplets
        n = 8
        base = len(verts)
        for i in range(n + 1):
            s = brk * i / n
            cx, cy, cz = top[0] + px + dx * s, top[1] + py + dy * s, top[2] - s
            for j in range(seg):
                t = 2 * math.pi * j / seg
                verts.append([cx + line_r * math.cos(t), cy + line_r * math.sin(t), cz])
        for i in range(n):
            for j in range(seg):
                a, b = base + i * seg + j, base + i * seg + (j + 1) % seg
                faces.append([a, b, b + seg, a + seg])
        s = brk
        while s < h:
            s += 0.012 + 0.02 * rng.random()
            if s >= h:
                break
            cx, cy, cz = top[0] + px + dx * s, top[1] + py + dy * s, top[2] - s
            b0 = len(verts)
            rz = line_r * 2.5
            verts += [[cx, cy, cz + rz], [cx + line_r * 1.3, cy, cz], [cx, cy + line_r * 1.3, cz], [cx - line_r * 1.3, cy, cz],
                      [cx, cy - line_r * 1.3, cz], [cx, cy, cz - rz]]
            for i in range(4):
                a, b = b0 + 1 + i, b0 + 1 + (i + 1) % 4
                faces += [[b0, a, b], [b0 + 5, b, a]]
    return np.asarray(verts, float), faces


def jet_geometry(shape):
    """Everything drawn for one jet shape: (verts, faces, material index per face: 0 water, 1 foam) in world coordinates."""
    if shape.get('pattern') == 'churn':
        v, f = splash(shape['top'], shape['radius'] * .052, 1.3, rings=3)
        foam = set(splash.foam_faces)
        return v, f, [int(i in foam) for i in range(len(f))]
    top, z, q = shape["top"], float(shape["z"]), float(shape["rate_lps"])
    phase = (top[0] * 131.0 + top[1] * 71.0 + q * 913.0) % (2 * math.pi)
    pattern = shape.get("pattern", "laminar")
    if pattern in ("spray", "bundle"):
        v, f = spray(top, z, q, face_r=float(shape.get("radius", 0.05)), straight=pattern == "bundle", phase=phase,
                     nozzles=36 if pattern == "spray" else 90, spread_deg=6.0 if pattern == "spray" else 1.0)
        return v, f, [0] * len(f)
    v1, f1, r_end, v_end = column(top, z, q, r0=float(shape.get("radius", 0.011)), phase=phase)
    v2, f2 = splash([top[0], top[1], z], r_end, v_end, onto=shape.get("onto", "water"), phase=phase)
    off = len(v1)
    mats = [0] * len(f1) + [0] * len(f2)
    for i in splash.foam_faces:
        mats[len(f1) + i] = 1
    return np.vstack([v1, v2]), f1 + [[i + off for i in face] for face in f2], mats


# ------------------------------------------------------------------------------------------------------------- Blender side
_objs = {}
_mat = []
_foam = []


def foam_material():
    """White aerated water: translucent white with a little glass on top."""
    import bpy
    if _foam:
        return _foam[0]
    m = bpy.data.materials.new("water_fx_foam")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.93, 0.95, 0.96, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.25
    bsdf.inputs["Subsurface Weight"].default_value = 0.6
    bsdf.inputs["Alpha"].default_value = 0.75
    _foam.append(m)
    return m


def water_material():
    """Clear water for a moving jet: glass (IOR 1.33) with a faint white veining (aeration), transparent to shadow rays so a jet
    casts a light, not a black, shadow."""
    import bpy
    if _mat:
        return _mat[0]
    m = bpy.data.materials.new("water_fx")
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    glass = nt.nodes.new("ShaderNodeBsdfGlass")
    glass.inputs["IOR"].default_value = 1.33
    glass.inputs["Roughness"].default_value = 0.015
    glass.inputs["Color"].default_value = (0.97, 0.99, 1.0, 1.0)
    vein = nt.nodes.new("ShaderNodeBsdfTranslucent")
    vein.inputs["Color"].default_value = (0.92, 0.95, 0.97, 1.0)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 180.0
    noise.inputs["Detail"].default_value = 4.0
    ramp = nt.nodes.new("ShaderNodeMapRange")
    ramp.inputs["From Min"].default_value, ramp.inputs["From Max"].default_value = 0.58, 0.75
    ramp.inputs["To Min"].default_value, ramp.inputs["To Max"].default_value = 0.08, 0.38
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Value"])
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(ramp.outputs["Result"], mix.inputs[0])
    nt.links.new(glass.outputs[0], mix.inputs[1])
    nt.links.new(vein.outputs[0], mix.inputs[2])
    lp = nt.nodes.new("ShaderNodeLightPath")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], sh.inputs[0])
    nt.links.new(mix.outputs[0], sh.inputs[1])
    nt.links.new(tr.outputs[0], sh.inputs[2])
    nt.links.new(sh.outputs[0], out.inputs["Surface"])
    _mat.append(m)
    return m


def set_jets(jets, coll):
    """Show these jet shapes (from LiquidField.shapes); jets that stopped are hidden."""
    import bpy
    global ACTIVE
    ACTIVE = True
    live = set()
    for s in jets:
        name = f"water_fx_{s['name']}"
        live.add(name)
        v, f, mats = jet_geometry(s)
        ob = _objs.get(name)
        me = bpy.data.meshes.new(name)
        me.from_pydata(v.tolist(), [], f)
        me.update()
        me.materials.append(water_material())
        me.materials.append(foam_material())
        for p, k in zip(me.polygons, mats):
            p.use_smooth = True
            p.material_index = k
        if ob is None:
            ob = bpy.data.objects.new(name, me)
            coll.objects.link(ob)
            _objs[name] = ob
        else:
            old = ob.data
            ob.data = me
            if old.users == 0:
                bpy.data.meshes.remove(old)
        if ob.hide_render:                     # written only when it changes (any write rebuilds the render dependency graph)
            ob.hide_render = False
    for name, ob in _objs.items():
        if name not in live and not ob.hide_render:
            ob.hide_render = True
