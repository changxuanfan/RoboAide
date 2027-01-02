"""One object as the simulation and the renderer use it: rigid bodies, joints, masses and convex collision pieces for MuJoCo, and the
visual meshes that follow the simulated bodies. An object is a folder of the asset pack:

    assets/objects/<name>/object.json       bodies, joints, masses, named frames, binding tables; "about": kind, licence (SPDX),
                                            attribution, source (the object's catalogue entry; assets/objects_index.json is made from these)
    assets/objects/<name>/collision.npz     the convex collision pieces (format: src/robocare/physics/collision_pack.py)
    assets/objects/<name>/mesh.glb          named body-local meshes with embedded materials

    a = Asset("armchair")
    xml = a.body_xml(pos=(x, y, z), yaw=90, fixed=True)  # put it in a scene
    scene["assets"] += a.asset_xml ; look["assets"] += a.look_assets()

Making objects in this form (building, converting from libraries) is done by separate tools that are not part of the engine.
"""

import hashlib
import json
import os
import re
import shutil
import tempfile
import zlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as R

from robocare import paths

Image.MAX_IMAGE_PIXELS = None
COLLISION_CACHE = os.path.join(paths.CACHE, "collision")


# The archive remains the only source of geometry. Each machine can discard
# this derived, content-keyed cache independently of the asset release.
_inline = {}
_vertices = {}


def _prepared(data, key):
    from .collision_pack import triangle_meshes

    try:
        import zstandard
    except ImportError:  # The minimal room examples need only MuJoCo, NumPy, SciPy and Pillow.
        return triangle_meshes(data)

    cache = Path(paths.USER_CACHE) / "collision-xml-v1"
    path = cache / (key + ".json.zst")
    try:
        stored, meshes = json.loads(zstandard.ZstdDecompressor().decompress(path.read_bytes()))
        if stored == key and isinstance(meshes, dict):
            return meshes
    except (OSError, TypeError, ValueError, zstandard.ZstdError):
        pass
    meshes = triangle_meshes(data)
    if meshes is not None:
        try:
            cache.mkdir(parents=True, exist_ok=True)
            payload = json.dumps([key, meshes], separators=(",", ":")).encode()
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                stage = Path(tmp) / path.name
                stage.write_bytes(zstandard.ZstdCompressor(level=1, write_checksum=True).compress(payload))
                stage.replace(path)
        except OSError:
            pass  # Read-only cache or insufficient space. The meshes are ready in memory.
    return meshes


def _meshes(name):
    data = (Path(folder(name)) / "collision.npz").read_bytes()
    key = hashlib.sha256(data).hexdigest()
    if key not in _inline:
        _inline[key] = _prepared(data, key)
    return _inline[key]


def inline_center(name, vertices):
    """Keep the original decimal centroid for static sorting, before MuJoCo rounds to float32."""
    xyz = np.asarray(vertices, float).reshape(-1, 3)
    # Foreign and edited inline meshes must use their own vertices.
    if source := _vertices.get(name):
        original = np.fromstring(source, sep=" ").reshape(-1, 3)
        if np.array_equal(original.astype(np.float32), xyz):
            xyz = original
    return xyz.mean(0)


def folder(name):
    return paths.object_dir(name)


def description(name):
    """The object's description (object.json), read anew at every call so that the caller may change its copy."""
    with open(os.path.join(folder(name), "object.json"), encoding="utf-8") as f:
        return paths.local(json.load(f))


def collision_texts(name):
    """Original OBJ representation, including comments and all face sizes."""
    from robocare.physics import collision_pack

    pieces, _ = collision_pack.read(os.path.join(folder(name), "collision.npz"))
    return {p.name: collision_pack.obj_text(p).encode() for p in pieces}


def collision_folder(name):
    """Materialize uncommon OBJ pieces in a private folder, preserving file names and order."""
    from robocare.physics import collision_pack

    if os.path.basename(name) != name or name in ("", ".", ".."):
        raise ValueError(f"Expected a local object name, got {name!r}")
    infos = sorted(collision_pack.listing(os.path.join(folder(name), "collision.npz")))
    if any(os.path.basename(n) != n or not n.endswith(".obj") for n, _, _ in infos):
        raise ValueError(f"Expected local collision file names for {name}")
    if len({n.casefold() for n, _, _ in infos}) != len(infos):
        raise ValueError(f"Ambiguous collision file names for {name}")
    key = hashlib.sha256(repr(infos).encode()).hexdigest()[:12]
    out = os.path.join(COLLISION_CACHE, f"{name}-{key}")
    if not _complete(out, infos):
        os.makedirs(COLLISION_CACHE, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=COLLISION_CACHE, prefix=name + ".") as tmp:
            files = collision_texts(name)
            for n, _, _ in infos:
                with open(os.path.join(tmp, n), "wb") as f:
                    f.write(files[n])
            if not _complete(tmp, infos):
                raise ValueError(f"Collision data mismatch for {name}")
            _swap_in(tmp, out, infos)
    return out


def _complete(out, infos):
    """Check sizes and contents against the archive, even after same-size edits."""
    if not os.path.isdir(out):
        return False
    for n, crc, size in infos:
        try:
            with open(os.path.join(out, n), "rb") as f:
                data = f.read(size + 1)
            if len(data) != size or zlib.crc32(data) != crc:
                return False
        except OSError:
            return False
    return True


def _swap_in(tmp, out, infos):
    """Put the freshly unpacked folder tmp at out. An incomplete folder already at out is first renamed aside (rename is atomic, so a
    reader never sees a half-filled folder at out) and removed; if another process put a complete folder there in the meantime, that one
    stays and tmp is removed."""
    if os.path.isdir(out) and not _complete(out, infos):
        aside = tempfile.mkdtemp(dir=COLLISION_CACHE, prefix=os.path.basename(out) + ".incomplete.")
        try:
            os.rename(out, os.path.join(aside, "old"))
        except OSError:  # another process moved it first
            pass
        shutil.rmtree(aside, ignore_errors=True)
    try:
        os.rename(tmp, out)
    except OSError:  # another process unpacked the same archive in the meantime
        if not _complete(out, infos):
            raise


# These two packed interior doors use the same lock body as door_room. Their
# spindle and latch have complete joint and mass properties but no internal cam
# surfaces. Match the exact fitting revisions so a new pack can supply its own.
_INTERIOR_FITTINGS = {"door_interior_left": "aa8a53330cbe6d92", "door_interior_right": "686434a25912e396"}


def _interior_contacts(name, meta):
    from robocare.physics import collision_pack, selfcollide

    if selfcollide.signature(meta) != _INTERIOR_FITTINGS[name]:
        return {}
    pieces, _ = collision_pack.read(os.path.join(folder("door_room"), "collision.npz"))
    vertices = {os.path.splitext(p.name)[0]: p.verts for p in pieces}
    fittings = {}
    for body, key in (("lever", "lever_c6"), ("latch", "latch_c1")):
        xyz = vertices[key].copy()
        if name == "door_interior_right":
            xyz[:, 0] *= -1
        fittings[body] = (key, " ".join(map(str, xyz.ravel())))
    return fittings


class Asset:
    def __init__(self, name):
        self.name, self.dir = name, folder(name)
        self.meta = description(name)
        self._fittings = _interior_contacts(name, self.meta) if name in _INTERIOR_FITTINGS else {}

    # Vertex limit of the convex collision pieces. On pieces with many vertices (the hull of a rounded panel has hundreds of coplanar
    # vertices) MuJoCo 4's convex collision gives a single contact point and sinks in a few millimetres: things on a table or cabinet
    # top rock on one point and slowly slide away. Limited to 64 vertices there are 3–4 contact points and things rest stably.
    MAXHULLVERT = 64

    @property
    def asset_xml(self):
        parts = []
        pieces = [c for b in self.meta["bodies"].values() for c in b["collision"]]
        if pieces:
            meshes = _meshes(self.name)
            if meshes is None:
                directory = collision_folder(self.name)
            for c in pieces:
                name = f"{self.name}_{c}"
                if meshes is None:
                    geometry = f'file="{os.path.join(directory, c + ".obj")}"'
                else:
                    xyz, faces = meshes[c]
                    _vertices[name] = xyz
                    geometry = f'vertex="{xyz}" face="{faces}"'
                parts.append(f'<mesh name="{name}" {geometry} maxhullvert="{self.MAXHULLVERT}"/>')
        for key, vertices in self._fittings.values():
            parts.append(f'<mesh name="{self.name}_{key}" vertex="{vertices}"/>')
        for name, body in self.meta["bodies"].items():
            shell = body.get("collision_shell")
            if not shell:
                continue
            tri = np.asarray(shell["vertices"], dtype=float)[np.asarray(shell["triangles"], dtype=int)]
            normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            offset = normals * (shell["thickness_m"] / (2.0 * np.linalg.norm(normals, axis=1)))[:, None]
            prisms = np.concatenate((tri - offset[:, None], tri + offset[:, None]), axis=1)
            for i, prism in enumerate(prisms):
                vertices = " ".join(f"{v:.7f}" for v in prism.ravel())
                parts.append(f'<mesh name="{self.name}_{name}_shell{i}" vertex="{vertices}" maxhullvert="6"/>')
        return "".join(parts)

    def body_xml(
        self, pos=(0, 0, 0), yaw=0.0, fixed=True, prefix=None, mass=None, root_pose=None, _bare=False, angle="degree"
    ):
        """Return an MJCF fragment. With fixed=True the root body is fixed to the world, otherwise it is a free body.
        root_pose: {full root body name: [x,y,z,qw,qx,qy,qz]}; when given, that pose is used as is (the reduced mode fixes objects
        where they settled).

        Physical properties come from these optional fields of each body in the description (see
        materials.py):
          geom_contact_class   {piece name: contact class}, overriding the body default for individual collision meshes
                               or primitives named <body>_prim<index>. Material friction is retained.
          material        material name -> friction coefficients, soft contact (see materials.MATERIALS)
          geom_material   {collision piece name: material} for pieces that differ from the body (wooden chair legs, fabric seat)
          condim          6 for things that roll, so rolling friction acts; when absent, movable objects get 4 (with torsional
                          friction) and fixed ones 3
          sleep_tolerance optional free-root sleep threshold (m/s, weighted by dof_length). Only tightens the scene setting.
          wheel           dict(radius, crr): a wheel, rolling friction = crr x radius
          roll            rolling-resistance lever arm (metres, = Crr x rolling radius) with condim 6: round things that roll on their
                          side (buckets, tubes, round bases); only the rolling friction changes, not the priority
          roll_radius     rolling radius (metres) of a round body (ball, can, bottle, cup, round base): condim 6 and the rolling lever
                          from the material's rolling-resistance coefficient (materials.CRR x radius); an explicit roll wins
          fluid           dict(size, pos, coef): air drag for light, large-area items (paper, tissues): a non-colliding, massless box
                          with fluidshape="ellipsoid" and these fluidcoef (blunt, slender, angular, Kutta, Magnus); used only when the
                          model's opt.density > 0 (physics.drag)
          prims           [dict(type, size, pos, quat)]: primitive collision shapes (wheels roll more accurately on these than on
                          convex pieces)
          inertial        dict(pos, inertia): centre of mass and inertia tensor per unit mass (6 numbers) of a hollow object as a thin
                          shell; when given, the solid convex pieces are not used for the inertia
          contact_class   a contact class of materials (SPECIAL or CONTACT names) for all the body's geoms: solref and solimp
                          together (contact_solref, the older form, replaces the time constant only)
          mass_real_kg    optional, documentation only: the real object's mass (kg) when the body's simulated mass differs on purpose
                          (a mechanism pad made heavier for stability, a hollow shell); a number, or a dict of numbers and a "note"
                          at the top level of the description. Never read by the engine
        Joint fields besides the dynamics: limit_class (materials.LIMITS, e.g. "limit_thread"), limit_solref / limit_solimp (win over
        the class), limit_margin. A joint with neither gets the default limit, whose time constant follows the mass of the body the
        joint moves (its own body, scaled with the asset; materials.limit_tc: shorter below LIGHT_MASS).
        Joint damping / frictionloss / armature / stiffness / springref: taken from the description when written there, otherwise computed
        from the joint role (materials.tuned_joint).
        angle: the unit of the hinge ranges (range) and spring zero (springref) written out. the description holds degrees; the whole room
        (world.head(), MuJoCo compiles in degrees by default) uses the default "degree"; pass "radian" when splicing into a model with
        compiler angle="radian". Slide joints are in metres and unaffected.
        _bare is only for measuring inertia internally: no joint parameters are written."""
        from . import materials

        P = (prefix or self.name) + "_"
        self.prefix = P
        total = sum(b["mass"] for b in self.meta["bodies"].values())
        ms = (
            (mass / total) if mass else 1.0
        )  # when the asset's own mass is unreasonable, scale it to the given total mass
        Tp = np.eye(4)
        Tp[:3, :3] = R.from_euler("z", yaw, degrees=True).as_matrix()
        Tp[:3, 3] = pos
        B = self.meta["bodies"]
        children = {k: [] for k in B}
        for k, b in B.items():
            if b["parent"]:
                children[b["parent"]].append(k)

        # A mounted bottle can still release its cap. Only explicitly
        # designated roots are movable when the base is fixed.
        free_roots = getattr(self, "free_roots", ())

        def rec(k, top, fixed=fixed):
            if top and k in free_roots:
                fixed = False
            b = B[k]
            T = np.array(b["T_parent"])
            if top:
                T = Tp @ np.array(b["T_world"])
                if root_pose and (P + k) in root_pose:
                    rp = root_pose[P + k]
                    T = np.eye(4)
                    T[:3, :3] = R.from_quat(rp[3:7], scalar_first=True).as_matrix()
                    T[:3, 3] = rp[:3]
            q = R.from_matrix(T[:3, :3]).as_quat(scalar_first=True)
            s = f'<body name="{P}{k}" pos="{T[0, 3]:.5f} {T[1, 3]:.5f} {T[2, 3]:.5f}" quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}">'
            if top and not fixed:
                if "sleep_tolerance" in b:
                    from .model import SLEEP_TAG

                    tol = float(b["sleep_tolerance"])
                    if not (np.isfinite(tol) and tol > 0):
                        raise ValueError(f"{self.name}/{k}: invalid sleep tolerance")
                    s = s[:-1] + f' user="{SLEEP_TAG} {tol}">'
                s += f'<freejoint name="{P}{k}_free"/>'
            j = b.get("joint")
            if j and not top:
                rng = ""
                ang = (
                    np.pi / 180.0 if (angle == "radian" and j["type"] == "hinge") else 1.0
                )  # degrees -> radians (hinges only)
                if j["range"]:
                    lo, hi = j["range"]
                    rng = f'range="{lo:.5f} {hi:.5f}"' if ang == 1.0 else f'range="{lo * ang:.7f} {hi * ang:.7f}"'
                damp = ""
                if not _bare:
                    dy = materials.tuned_joint(self, j)
                    c, f = dy["damping"], dy["frictionloss"]
                    if (
                        dy["auto"] and ms != 1.0
                    ):  # total mass changed by the scene: rule-computed damping and friction scale with the inertia
                        sc = ms**0.5 if "stiffness" in dy else ms
                        c, f = c * sc, (f if "stiffness" in dy else f * sc)
                    if dy.get(
                        "stiffness"
                    ):  # the discrete step adds k·dt of damping to a joint spring (materials.spring_damping)
                        c = materials.spring_damping(c, dy["stiffness"])
                    damp = f'damping="{c:.6g}" frictionloss="{f:.6g}"'
                    if f > 0:  # stiffer dry-friction constraint, so parts at rest do not creep under gravity
                        damp += f' solimpfriction="{materials.SOLIMP_FRICTION}"'
                    if j[
                        "range"
                    ]:  # stiffer limits: no overshoot when swung to the stop (values and experiments at materials.LIMIT_SOLREF)
                        # joints that need a stiffer limit than the common value write limit_solref / limit_solimp in the meta's joint
                        # (lift slider of a screw cap: with the common value a tightened cap pulled outward with 50 N rises 0.9 mm,
                        # stiffened 0.16 mm, measured)
                        # limits without their own limit_solimp get impedance 0.99–0.9999 (materials.LIMIT_SOLIMP_LIGHT; how stiff a
                        # limit is depends on the part's inertia, see the explanation there)
                        # limit_class names a class of materials.LIMITS ("limit_thread"); limit_solref / limit_solimp written in the
                        # meta still win over it; without either, the default limit's time constant follows this body's mass
                        # (materials.limit_tc)
                        lim_ref, lim_imp = materials.limit_attr(
                            j, mass=float(b.get("mass") or 0.0) * ms if b.get("mass") else None
                        )
                        damp += f' solreflimit="{lim_ref}" solimplimit="{lim_imp}"'
                        # limit_margin (radians for hinges, metres for slides; MuJoCo does not convert joint margin by compiler angle):
                        # the limit row exists while dist < margin, so a part resting at its stop already has an active limit in the
                        # step where an impact arrives. With margin 0 the row is only created after the stop has been passed, and an
                        # impulse delivered within one step (cup hitting the floor) carries a lid 6-13 deg through its stop.
                        # The part then rests at about `margin` inside its range. Only written when the meta names it
                        # (flip lids, threaded caps, the hearing-aid case).
                        if j.get("limit_margin"):
                            damp += f' margin="{float(j["limit_margin"]):.6g}"'
                    if dy.get("armature"):
                        damp += f' armature="{dy["armature"]:.6g}"'
                    if "stiffness" in dy:  # return spring (door handles, pedals, buttons return to rest when released)
                        damp += f' stiffness="{dy["stiffness"]:.6g}" springref="{dy.get("springref", 0.0) * ang:.6g}"'
                    # ref: the joint value at which the body is modelled (MuJoCo qpos0; default 0). A part drawn in another pose than
                    # its joint's 0 writes it: the fan heater's tip-over plunger is drawn pushed in (resting on the floor, just touching)
                    # while its joint keeps "0 = out" (FanHeater reads how far it is pushed in), so ref = how far in it is drawn.
                    if j.get("ref"):
                        damp += f' ref="{float(j["ref"]) * ang:.6g}"'
                s += (
                    f'<joint name="{P}{j["name"]}" type="{j["type"]}" pos="{j["pos"][0]:.5f} {j["pos"][1]:.5f} {j["pos"][2]:.5f}" '
                    f'axis="{j["axis"][0]:.5f} {j["axis"][1]:.5f} {j["axis"][2]:.5f}" {rng} {damp}/>'
                )
            mat = b["material"]
            condim = b.get("condim") or (None if fixed else 4)
            roll_b = b.get("roll")
            if b.get("roll_radius") and not fixed:  # round body: rolling friction from its material
                condim = 6
                if roll_b is None:
                    roll_b = materials.rolling_lever(mat, b["roll_radius"])
            # movable objects get at least condim=4: torsional friction about the contact normal. With 3, things on a single contact
            # point (a bottle held by spherical fingertips, round-bottomed things) have no resistance about the normal, spin in place
            # and swing down under the gravity torque when gripped. The measured cost is negligible (27% more constraints, same speed).
            gm = b.get("geom_material") or {}
            classes = b.get("geom_contact_class") or {}
            # collision pieces of light movable bodies (not a root body fixed to the world) use the light contact (materials.LIGHT_CONTACT)
            light = materials.is_light(total * ms) and not (
                top and fixed
            )  # light contact: the whole asset is light (see materials.LIGHT_MASS)
            # assets with light_contact: true at the top of their meta (small items a bit heavier than LIGHT_MASS that a robot hand can
            # equally press onto a table top) use the light contact too; only this asset's own meta counts, others are unaffected
            # (e.g. call_button, 50 g, see the notes in its meta)
            if not light and self.meta.get("light_contact") and not (top and fixed):
                light = True
            attr = materials.geom_attr(mat, condim, b.get("wheel"), light=light, roll=roll_b)
            # contact_class: a class of materials.SPECIAL / CONTACT ("latch_direct", "tissue", ...) written on all this body's geoms in
            # place of the material's contact: solref and solimp together, and the class's priority when it has one.
            # contact_solref (older form): this body's own contact time constant and damping ratio ("0.002 1") in place of the
            # material's (a light hinged part that must not be driven into a dropped object: the rollator seat, qa set 4); solimp is
            # written out next to it as each geom's material gives it (unchanged value), so the two always travel together in the
            # model text. Prefer contact_class for new descriptions.
            ccl, csr = b.get("contact_class"), b.get("contact_solref")

            def fix(t, ccl=ccl, csr=csr):
                if ccl:
                    keys = "solref|solimp|priority" if materials.contact_class(ccl).get("priority") else "solref|solimp"
                    return re.sub(rf' ({keys})="[^"]*"', "", t) + materials.contact_attr(ccl)
                if csr:
                    imp = re.search(r' solimp="([^"]*)"', t)
                    t = re.sub(r' (solref|solimp)="[^"]*"', "", t)
                    return (
                        t + f' solref="{csr}" solimp="{imp.group(1) if imp else materials.CONTACT["hard"]["solimp"]}"'
                    )
                return t

            attr = fix(attr)
            dens = f'density="{b["density"] * ms:.2f}" rgba="0.9 0.3 0.3 0.5"'
            for c in b["collision"]:
                piece = attr
                if c in gm or c in classes:
                    piece = fix(
                        materials.geom_attr(gm.get(c, mat), condim, b.get("wheel"), light=light, roll=roll_b),
                        ccl=classes.get(c, ccl),
                    )
                s += f'<geom name="{P}{c}" type="mesh" mesh="{self.name}_{c}" group="3" {dens}{piece}/>'
            if k in self._fittings:
                key, _ = self._fittings[k]
                s += f'<geom name="{P}{key}" type="mesh" mesh="{self.name}_{key}" group="3" density="0" {attr}/>'
            if shell := b.get("collision_shell"):
                s += "".join(
                    f'<geom name="{P}{k}_shell{i}" type="mesh" mesh="{self.name}_{k}_shell{i}" group="3" {dens}{attr}/>'
                    for i in range(len(shell["triangles"]))
                )
            for i, g in enumerate(b.get("prims", ())):
                gq = g.get("quat", (1, 0, 0, 0))
                piece = fix(
                    materials.geom_attr(g.get("material", mat), condim, b.get("wheel"), light=light, roll=roll_b),
                    ccl=classes.get(f"{k}_prim{i}", ccl),
                )
                s += (
                    f'<geom name="{P}{k}_prim{i}" type="{g["type"]}" size="{" ".join(f"{x:.5f}" for x in g["size"])}" '
                    f'pos="{g["pos"][0]:.5f} {g["pos"][1]:.5f} {g["pos"][2]:.5f}" quat="{gq[0]:.6f} {gq[1]:.6f} {gq[2]:.6f} {gq[3]:.6f}" group="3" {dens}'
                    f"{piece}/>"
                )
            if (
                fl := b.get("fluid")
            ) and not _bare:  # air-drag proxy (physics.drag): no contact, no mass, ellipsoid fluid model
                fs, fp = fl["size"], fl.get("pos", (0, 0, 0))
                s += (
                    f'<geom name="{P}{k}_fluid" type="box" size="{fs[0]:.5f} {fs[1]:.5f} {fs[2]:.5f}" '
                    f'pos="{fp[0]:.5f} {fp[1]:.5f} {fp[2]:.5f}" contype="0" conaffinity="0" density="0" mass="0" group="5" '
                    f'fluidshape="ellipsoid" fluidcoef="{" ".join(f"{x:g}" for x in fl.get("coef", (1.3, 0.25, 1.5, 1.0, 1.0)))}"/>'
                )
            li = (
                materials.light_inertial(self, k, ms)
                if (materials.wants_inertia_floor(b["mass"] * ms, top and not fixed) and not _bare)
                else ""
            )  # inertia floor (materials.LIGHT_RG)
            if li:
                s += li
            elif b.get("inertial"):  # hollow object: mass distributed as a thin shell, not as solid convex pieces
                ine, mb = b["inertial"], max(b["mass"] * ms, 0.001)
                s += (
                    f'<inertial pos="{ine["pos"][0]:.5f} {ine["pos"][1]:.5f} {ine["pos"][2]:.5f}" mass="{mb:.5f}" '
                    f'fullinertia="{" ".join(f"{x * mb:.4e}" for x in ine["inertia"])}"/>'
                )
            elif not b["collision"] and not b.get("prims"):
                s += f'<inertial pos="0 0 0" mass="{max(b["mass"] * ms, 0.005):.4f}" diaginertia="1e-4 1e-4 1e-4"/>'
            return s + "".join(rec(c, False) for c in children[k]) + "</body>"

        # Mark the angle unit on hinged assets to help diagnose a mismatch when combining room definitions.
        hinge = any((b.get("joint") or {}).get("type") == "hinge" for b in B.values() if b["parent"])
        mark = f"<!--asset {self.name} angle={angle}-->" if hinge and not _bare else ""
        return mark + "".join(rec(k, True) for k, b in B.items() if not b["parent"])

    def placed(self, xy, yaw=0.0, z=0.0, fixed=True, prefix=None, mass=None, root_pose=None):
        """Place by bounding box: horizontal centre at xy, lowest point at height z, turned yaw degrees about the vertical axis."""
        lo, hi = self.bounds
        c = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
        Rz = R.from_euler("z", yaw, degrees=True).as_matrix()
        pos = np.array([xy[0], xy[1], z]) - Rz @ c
        return self.body_xml(pos=pos, yaw=yaw, fixed=fixed, prefix=prefix, mass=mass, root_pose=root_pose)

    def contact_xml(self):
        """Parent and child bodies do not collide (a cabinet door and its cabinet, a drawer and its cabinet touch by design).
        collide_exclude: [[body, body], ...] in the meta lists further part pairs to exclude, used only where a real fit cannot be
        modelled (the radio's three nested telescopic antenna sections, whose walls are thinner than the minimum collision piece);
        all other parts collide as usual."""
        P = self.prefix
        out = "".join(
            f'<exclude body1="{P}{b["parent"]}" body2="{P}{k}"/>' for k, b in self.meta["bodies"].items() if b["parent"]
        )
        bodies = self.meta["bodies"]
        for a, b in self.meta.get("collide_exclude") or ():
            if a not in bodies or b not in bodies:
                raise ValueError(f"{self.name}: collide_exclude names a body that does not exist: {a}, {b}")
            if bodies[a]["parent"] != b and bodies[b]["parent"] != a:
                out += f'<exclude body1="{P}{a}" body2="{P}{b}"/>'
        return out

    @property
    def bounds(self):
        """Bounding box of the look in the rest pose (min corner, max corner), in the asset's own frame."""
        return np.array(self.meta["bounds"])

    def look_entry(self, body, part):
        """The visual follows the named body in any room."""
        return dict(body=body, object=self.name, part=part, file=os.path.join(self.dir, "mesh.glb"))

    def look_assets(self):
        return [self.look_entry(self.prefix + k, k) for k, b in self.meta["bodies"].items() if b["visual"]]

    def joints(self):
        return {b["joint"]["name"]: b["joint"] for b in self.meta["bodies"].values() if b.get("joint")}
