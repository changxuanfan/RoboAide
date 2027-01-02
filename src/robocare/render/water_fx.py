"""water_fx: running water for the renderer (taps, showers), driven by the behaviour layer's flow state.

The physics of water is a quantity per container (src/robocare/behaviors/fields.py LiquidField); a Faucet with fx=True also publishes
its running jet (outlet, flow rate, where it lands). LiquidField.shapes() turns that into a "jet" shape and the render process draws
it here. Nothing here touches the physics; a scene without fx taps draws exactly what it drew before.

Looks (the `pattern` of the jet):
  laminar  a kitchen or basin tap with an aerator: a clear, slightly white-veined column that narrows as it falls (continuity:
           r(h) = r0 * sqrt(v0 / v(h)), v(h) = sqrt(v0^2 + 2 g h)), with travelling surface ripples and a slow twist, a crown of
           droplets and spreading rings where it lands (rings on a water surface, a thin sheet on a solid one)
  spray    a hand shower: many thin streams from the spray face, slightly diverging, each with its own droplet break-up
  bundle   an overhead rain shower: a wider disc of nozzles, straighter streams

Geometry is rebuilt from the captured shape and simulation time. The same timed
state gives the same picture. The mesh functions use NumPy and can be tested without an editor.
"""

import math
from functools import lru_cache

import numpy as np

G = 9.81
ACTIVE = False  # set once a jet has been drawn (the worker then also hides jets that stopped)


# ------------------------------------------------------------------------------------------------------------- geometry (numpy)
def column(top, z_end, rate_lps, r0=0.011, seg=28, dz=0.003, phase=0.0, twist=1.6, aeration=2.2):
    """A tap's falling column: (verts [N, 3], faces [[i, j, k, l], ...], radius at the bottom). top: outlet centre; z_end: where it
    lands. The column is the volume the flow fills (cross-section Q / v, times the aerator's air fraction: an aerated kitchen jet is
    about half air, so it is wider and milkier than a plain one), with a minimum so that a trickle stays visible."""
    top = np.asarray(top, float)
    h = max(top[2] - z_end, 0.004)
    q = max(rate_lps, 1e-6) * 1e-3  # m^3/s
    a0 = math.pi * r0 * r0
    v0 = max(q / a0, 0.02)
    n = max(int(h / dz), 4)
    s = np.linspace(0.0, h, n + 1)  # fall distance of each ring
    v = np.sqrt(v0 * v0 + 2 * G * s)
    r = np.sqrt(aeration * q / (math.pi * v))
    r = np.maximum(r, 0.0007)
    r[0] = min(r0, max(r[0], 0.004))  # the aerator's mouth
    th = np.linspace(0.0, 2 * math.pi, seg, endpoint=False)
    # surface detail: travelling ripples (varicose and sinuous modes) that grow as the jet thins, and a slow twist of the pattern
    grow = 0.35 + 0.65 * (s / h)
    ang = th[None, :] + twist * s[:, None] / 0.25
    rip = (
        0.07 * np.sin(3 * ang + 2 * math.pi * s[:, None] / 0.045 + phase)
        + 0.05 * np.sin(2 * ang - 2 * math.pi * s[:, None] / 0.071 + 1.7 * phase)
        + 0.035 * np.sin(2 * math.pi * s[:, None] / 0.019 + 0.6 * phase)
    ) * grow[:, None]
    rr = r[:, None] * (1.0 + rip)
    wob = 0.0006 * grow * np.sin(2 * math.pi * s / 0.11 + phase)  # the whole column sways a little
    x = top[0] + rr * np.cos(th)[None, :] + wob[:, None]
    y = top[1] + rr * np.sin(th)[None, :]
    zz = np.broadcast_to((top[2] - s)[:, None], rr.shape)
    verts = np.stack([x, y, zz], -1).reshape(-1, 3)
    verts = np.vstack([verts, [top], [[top[0] + wob[-1], top[1], top[2] - h]]])
    return verts, _column_faces(n, seg), float(r[-1]), float(v[-1])


@lru_cache(maxsize=8)
def _column_faces(n, seg):
    """Only the ring count and segment count affect the column connectivity."""
    faces = []
    for i in range(n):
        for j in range(seg):
            a, b = i * seg + j, i * seg + (j + 1) % seg
            faces.append((a, a + seg, b + seg, b))
    c0 = (n + 1) * seg
    faces.extend((c0, j, (j + 1) % seg) for j in range(seg))
    faces.extend((c0 + 1, n * seg + (j + 1) % seg, n * seg + j) for j in range(seg))
    return tuple(faces)


def splash(center, r_jet, v_land, onto="water", phase=0.0, n_drops=16, rings=3, seconds=0.0):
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

    rng = np.random.default_rng(int(abs(phase) * 1000) % (2**31))
    crown = r_jet * (2.2 + 0.25 * v_land)
    hmax = min(0.025, 0.004 * v_land * v_land + 0.003)
    for i in range(n_drops):
        t = 2 * math.pi * (i + 0.3 * rng.random()) / n_drops
        d = crown * (0.8 + 0.5 * rng.random())
        hz = hmax * (0.3 + 0.7 * rng.random())
        rx = max(0.0012, r_jet * (0.30 + 0.15 * rng.random()))
        # A fixed launch direction and apex for each droplet. Reconstruct
        # its ballistic arc at the exposure time, independent of frame rate.
        flight = (seconds / math.sqrt(8 * hz / G) + i * 0.618034) % 1
        d *= 0.35 + 0.95 * flight
        hz *= 4 * flight * (1 - flight)
        rx *= min(1.0, flight * 8.0, (1 - flight) * 8.0)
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
            faces.append([a, a + k, b + k, b])
    # A dry surface gets only the clear collar and droplets.
    if onto != "water":
        splash.foam_faces = ()
        return np.asarray(verts, float), faces
    # Aerated foam where the jet strikes water.
    foam_face0 = len(faces)
    base = len(verts)
    fk, fr = 20, r_jet * 2.4
    for j, (rad, hz) in enumerate(((0.0, 0.0035), (fr * 0.55, 0.0028), (fr, 0.0006))):
        for i in range(fk if rad > 0 else 1):
            t = 2 * math.pi * i / fk + 0.4 * j
            verts.append([c[0] + rad * math.cos(t), c[1] + rad * math.sin(t), c[2] + hz])
    for i in range(fk):
        faces.append([base, base + 1 + i, base + 1 + (i + 1) % fk])
        a, b = base + 1 + i, base + 1 + (i + 1) % fk
        faces.append([a, a + fk, b + fk, b])
    foam_faces = list(range(foam_face0, len(faces)))
    # A shallow, broken capillary wave fades with distance.
    for m in range(rings):
        age = (seconds * 1.6 + phase / math.tau + m / rings) % 1.0
        rad = crown * (1.5 + 3.6 * age)
        w = rad * 0.042 / (1 + 0.6 * m)
        hz = 0.0009 * math.sin(math.pi * age) * (1 - age)
        base = len(verts)
        for i in range(48):
            t = 2 * math.pi * i / 48
            crest = rad * (1.0 + 0.04 * math.sin(5 * t + phase) + 0.025 * math.cos(9 * t + m))
            width = w * (0.6 + 0.4 * math.cos(4 * t - phase + m))
            for rr, z in ((crest - width, 0.0), (crest, hz), (crest + width, 0.0)):
                verts.append([c[0] + rr * math.cos(t), c[1] + rr * math.sin(t), c[2] + z + 0.0002])
        for i in range(48):
            a, b = base + 3 * i, base + 3 * ((i + 1) % 48)
            faces.append([a, a + 1, b + 1, b])
            faces.append([a + 1, a + 2, b + 2, b + 1])
    splash.foam_faces = foam_faces
    return np.asarray(verts, float), faces


def spray(
    top, z_end, rate_lps, face_r=0.05, nozzles=36, spread_deg=6.0, line_r=0.0007, phase=0.0, straight=False, seconds=0.0
):
    """A shower: thin streams from nozzles on concentric rings of the spray face; each falls straight (bundle) or diverges a few
    degrees and breaks into droplets in its lower part. Returns (verts, faces)."""
    top = np.asarray(top, float)
    h = max(top[2] - z_end, 0.01)
    verts, faces = [], []
    rng = np.random.default_rng(int(abs(phase) * 997) % (2**31))
    pts = []
    rings = max(1, int(round(math.sqrt(nozzles / 3))))
    for ring in range(rings):
        rad = face_r * (ring + 1) / (rings + 0.3)
        cnt = max(6, int(nozzles * (ring + 1) / sum(range(1, rings + 1))))
        pts += [
            (rad * math.cos(2 * math.pi * k / cnt + ring * 0.4), rad * math.sin(2 * math.pi * k / cnt + ring * 0.4))
            for k in range(cnt)
        ]
    tilt = 0.0 if straight else math.tan(math.radians(spread_deg))
    seg = 6
    for px, py in pts:
        d = math.hypot(px, py) / max(face_r, 1e-6)
        dx, dy = px / max(math.hypot(px, py), 1e-9) * tilt * d, py / max(math.hypot(px, py), 1e-9) * tilt * d
        brk = h * (0.55 + 0.3 * rng.random())  # break-up length: below it, droplets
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
                faces.append([a, a + seg, b + seg, b])
        # Leave nozzle and breakup points fixed. Advance only the droplets.
        start = math.sqrt(2 * brk / G)
        travel = math.sqrt(2 * h / G) - start
        s = brk
        while s < h:
            s += 0.012 + 0.02 * rng.random()
            if s >= h:
                break
            age = (math.sqrt(2 * s / G) - start + seconds) % travel
            drop = 0.5 * G * (start + age) ** 2
            cx, cy, cz = top[0] + px + dx * drop, top[1] + py + dy * drop, top[2] - drop
            b0 = len(verts)
            rz = min(line_r * 2.5, h - drop)
            verts += [
                [cx, cy, cz + rz],
                [cx + line_r * 1.3, cy, cz],
                [cx, cy + line_r * 1.3, cz],
                [cx - line_r * 1.3, cy, cz],
                [cx, cy - line_r * 1.3, cz],
                [cx, cy, cz - rz],
            ]
            for i in range(4):
                a, b = b0 + 1 + i, b0 + 1 + (i + 1) % 4
                faces += [[b0, a, b], [b0 + 5, b, a]]
    return np.asarray(verts, float), faces


def _at_impact(jet, shapes, stamp):
    """Match the recorded jet end to a receiving surface, even across rooms.

    Motion stores the impact height, not a container ID. Allow for the
    0.1 mm rounding of liquid centres, heights and endpoints. Where two
    surfaces coincide, keep the splash inside the tighter one.
    """
    result = dict(jet, seconds=stamp)
    if jet.get("pattern", "laminar") != "laminar" or jet.get("onto") != "water":
        return result
    x, y, _ = jet["top"]
    for body in shapes:
        if body["shape"] != "body" or "center" not in body:
            continue
        cx, cy, cz = body["center"]
        dx, dy, dz = body["axis"]
        half = body["height"] * 0.5
        if abs(cz + half * dz - jet["z"]) > 0.0003:
            continue
        offset = math.hypot(x - cx - half * dx, y - cy - half * dy)
        clearance = body["radius"] - offset
        if clearance > 0:
            result["splash_limit"] = min(clearance, result.get("splash_limit", clearance))
    return result


def mist_geometry(center, rotation, seconds, count=8):
    """Translucent wisps in metres, with buoyant rise above the nozzle."""
    t = np.linspace(0.0, 1.0, 26)[None, :, None]
    k = np.arange(count)[:, None, None]
    phase = 7.2 * t - seconds * 4.5 + k * 2.4
    drift = np.sin(phase + t * (k % 3)) * t * 0.010
    radius = (0.0025 + t * 0.006) * (1.0 + 0.25 * np.sin(phase * 2.3))
    radius *= np.minimum(1.0, (1.0 - t) * 3.0)
    lateral = drift + (0.002 + 0.023 * t) * np.sin(k * 2.4)
    advance = t * (0.079 + 0.013 * np.cos(k * 2.4)) + 0.4 * drift
    rise = (0.043 * t + 0.074 * t**2) * (1 + 0.15 * np.sin(k * 1.7))
    theta = np.arange(8) * (np.pi / 4.0)
    xyz = np.stack(
        [lateral + radius * np.cos(theta), -advance + radius * np.sin(theta), rise + radius * np.sin(theta) * 0.62],
        axis=-1,
    )
    xyz += [0.0, -0.034, 0.36]
    vertices = xyz.reshape(-1, 3) @ rotation.T + center
    idx = np.arange(len(vertices)).reshape(count, 26, 8)[:, :-1].reshape(-1)
    across = idx + 1 - (idx % 8 == 7) * 8
    triangles = np.stack([idx, across, idx + 8, across, across + 8, idx + 8], axis=1).reshape(-1, 3)
    return vertices, triangles


def with_mist(state, stamp, frame, nozzles):
    """Replace the baked opaque plume only when a moving steam layer is available."""
    for key, i in nozzles:
        if state.get(key) and not frame["bhide"][i]:
            mist = dict(
                shape="mist",
                center=frame["bpos"][i].tolist(),
                rotation=frame["bmat"][i].reshape(3, 3).tolist(),
                seconds=stamp,
            )
            state = {**state, key: False, "liquid:shapes": [*state.get("liquid:shapes", ()), mist]}
    return state


def at_time(state, stamp):
    """Animate only visible jets, without writing per-frame events into Motion."""
    shapes = state.get("liquid:shapes") if state else None
    if not shapes or not any(s["shape"] == "jet" for s in shapes):
        return state
    return {**state, "liquid:shapes": [_at_impact(s, shapes, stamp) if s["shape"] == "jet" else s for s in shapes]}


def jet_geometry(shape):
    """Everything drawn for one jet shape: (verts, faces, material index per face: 0 water, 1 foam) in world coordinates."""
    seconds = shape.get("seconds", 0.0)
    if shape.get("pattern") == "churn":
        v, f = splash(shape["top"], shape["radius"] * 0.052, 1.3, rings=3, seconds=seconds)
        foam = set(splash.foam_faces)
        return v, f, [int(i in foam) for i in range(len(f))]
    top, z, q = shape["top"], float(shape["z"]), float(shape["rate_lps"])
    phase = (top[0] * 131.0 + top[1] * 71.0 + q * 913.0) % (2 * math.pi)
    pattern = shape.get("pattern", "laminar")
    if pattern in ("spray", "bundle"):
        v, f = spray(
            top,
            z,
            q,
            face_r=float(shape.get("radius", 0.05)),
            straight=pattern == "bundle",
            phase=phase,
            nozzles=36 if pattern == "spray" else 90,
            spread_deg=6.0 if pattern == "spray" else 1.0,
            seconds=seconds,
        )
        return v, f, [0] * len(f)
    v1, f1, r_end, v_end = column(
        top, z, q, r0=float(shape.get("radius", 0.011)), phase=phase - math.tau * 4.5 * seconds
    )
    v2, f2 = splash([top[0], top[1], z], r_end, v_end, onto=shape.get("onto", "water"), phase=phase, seconds=seconds)
    if limit := shape.get("splash_limit"):
        # Compress only the outer part of the splash. Keep the jet, impact
        # point, inner droplets and triangle topology unchanged.
        xy = v2[:, :2] - top[:2]
        radii = np.linalg.norm(xy, axis=1)
        outer = radii > 0.6 * limit
        excess = radii[outer] - 0.6 * limit
        bounded = 0.6 * limit + excess / (1.0 + excess / (0.4 * limit))
        v2[outer, :2] = top[:2] + xy[outer] * (bounded / radii[outer])[:, None]
    off = len(v1)
    mats = [0] * len(f1) + [0] * len(f2)
    for i in splash.foam_faces:
        mats[len(f1) + i] = 1
    return np.vstack([v1, v2]), f1 + tuple(tuple(i + off for i in face) for face in f2), mats
