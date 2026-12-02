"""One object as the simulation and the renderer use it: rigid bodies, joints, masses and convex collision pieces for MuJoCo, and the
look files that follow the bodies in Blender. An object is a folder of the asset pack:

    assets/objects/<name>/object.json       bodies, joints, masses, named frames, binding tables
    assets/objects/<name>/collision.zip     the convex collision pieces
    assets/objects/<name>/look.blend        the look; or look.glb; or look.<part>.glb, one per visible part

    a = Asset("armchair")
    xml = a.body_xml(pos=(x, y, z), yaw=90, fixed=True)  # put it in a scene
    scene["assets"] += a.asset_xml ; look["assets"] += a.look_assets()

Making objects in this form (building, converting from libraries) is done by separate tools that are not part of the engine.
"""
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
import numpy as np
from roboaide import paths
from PIL import Image
from scipy.spatial.transform import Rotation as R

Image.MAX_IMAGE_PIXELS = None
COLLISION_CACHE = os.path.join(paths.CACHE, "collision")
_unpacked = {}


def folder(name):
    return os.path.join(paths.OBJECTS, name)


def description(name):
    """The object's description (object.json), read anew at every call so that the caller may change its copy."""
    with open(os.path.join(folder(name), "object.json"), encoding="utf-8") as f:
        return paths.local(json.load(f))


def collision_folder(name):
    """The folder with the object's collision pieces as files, which is how MuJoCo reads them: collision.zip unpacked once into this
    machine's cache, under a name that follows the archive's content, so a changed archive is unpacked anew."""
    if name in _unpacked:
        return _unpacked[name]
    with zipfile.ZipFile(os.path.join(folder(name), "collision.zip")) as z:
        key = hashlib.sha256(repr(sorted((i.filename, i.CRC, i.file_size) for i in z.infolist())).encode()).hexdigest()[:12]
        out = os.path.join(COLLISION_CACHE, f"{name}-{key}")
        if not os.path.isdir(out):
            os.makedirs(COLLISION_CACHE, exist_ok=True)
            tmp = tempfile.mkdtemp(dir=COLLISION_CACHE, prefix=name + ".")
            z.extractall(tmp)
            try:
                os.rename(tmp, out)
            except OSError:                                    # another process unpacked the same archive in the meantime
                shutil.rmtree(tmp, ignore_errors=True)
    _unpacked[name] = out
    return out


class Asset:
    def __init__(self, name):
        self.name, self.dir = name, folder(name)
        self.meta = description(name)
        blend = os.path.join(self.dir, "look.blend")
        self.blend = blend if os.path.isfile(blend) else None

    # Vertex limit of the convex collision pieces. On pieces with many vertices (the hull of a rounded panel has hundreds of coplanar
    # vertices) MuJoCo 4's convex collision gives a single contact point and sinks in a few millimetres: things on a table or cabinet
    # top rock on one point and slowly slide away. Limited to 64 vertices there are 3–4 contact points and things rest stably.
    MAXHULLVERT = 64

    @property
    def asset_xml(self):
        pieces = collision_folder(self.name)
        parts = [f'<mesh name="{self.name}_{c}" file="{os.path.join(pieces, c + ".obj")}" maxhullvert="{self.MAXHULLVERT}"/>'
                 for b in self.meta["bodies"].values() for c in b["collision"]]
        for name, body in self.meta["bodies"].items():
            shell = body.get("collision_shell")
            if not shell:
                continue
            tri = np.asarray(shell["vertices"], dtype=float)[np.asarray(shell["triangles"], dtype=int)]
            normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            offset = normals * (shell["thickness_m"] / (2. * np.linalg.norm(normals, axis=1)))[:, None]
            prisms = np.concatenate((tri - offset[:, None], tri + offset[:, None]), axis=1)
            for i, prism in enumerate(prisms):
                vertices = " ".join(f"{v:.7f}" for v in prism.ravel())
                parts.append(f'<mesh name="{self.name}_{name}_shell{i}" vertex="{vertices}" maxhullvert="6"/>')
        return "".join(parts)

    def body_xml(self, pos=(0, 0, 0), yaw=0.0, fixed=True, prefix=None, mass=None, root_pose=None, _bare=False, angle="degree"):
        """Return an MJCF fragment. With fixed=True the root body is fixed to the world, otherwise it is a free body.
        root_pose: {full root body name: [x,y,z,qw,qx,qy,qz]}; when given, that pose is used as is (the reduced mode fixes objects
        where they settled).

        Physical properties come from these optional fields of each body in the description (see
        materials.py):
          material        material name -> friction coefficients, soft contact (see materials.MATERIALS)
          geom_material   {collision piece name: material} for pieces that differ from the body (wooden chair legs, fabric seat)
          condim          6 for things that roll, so rolling friction acts; when absent, movable objects get 4 (with torsional
                          friction) and fixed ones 3
          wheel           dict(radius, crr): a wheel, rolling friction = crr x radius
          roll            rolling-resistance lever arm (metres, = Crr x rolling radius) with condim 6: round things that roll on their
                          side (buckets, tubes, round bases); only the rolling friction changes, not the priority
          prims           [dict(type, size, pos, quat)]: primitive collision shapes (wheels roll more accurately on these than on
                          convex pieces)
          inertial        dict(pos, inertia): centre of mass and inertia tensor per unit mass (6 numbers) of a hollow object as a thin
                          shell; when given, the solid convex pieces are not used for the inertia
        Joint damping / frictionloss / armature / stiffness / springref: taken from the description when written there, otherwise computed
        from the joint role (materials.tuned_joint).
        angle: the unit of the hinge ranges (range) and spring zero (springref) written out. the description holds degrees; the whole room
        (world.head(), MuJoCo compiles in degrees by default) uses the default "degree"; pass "radian" when splicing into a model with
        compiler angle="radian" (HEAD in tests/behaviors/rig.py). Slide joints are in metres and unaffected.
        _bare is only for measuring inertia internally: no joint parameters are written."""
        from . import materials as MT
        P = (prefix or self.name) + "_"
        self.prefix = P
        total = sum(b["mass"] for b in self.meta["bodies"].values())
        ms = (mass / total) if mass else 1.0        # when the asset's own mass is unreasonable, scale it to the given total mass
        Tp = np.eye(4)
        Tp[:3, :3] = R.from_euler("z", yaw, degrees=True).as_matrix()
        Tp[:3, 3] = pos
        B = self.meta["bodies"]
        children = {k: [] for k in B}
        for k, b in B.items():
            if b["parent"]:
                children[b["parent"]].append(k)

        def rec(k, top):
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
            s = f'<body name="{P}{k}" pos="{T[0,3]:.5f} {T[1,3]:.5f} {T[2,3]:.5f}" quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}">'
            if top and not fixed:
                s += f'<freejoint name="{P}{k}_free"/>'
            j = b.get("joint")
            if j and not top:
                rng = ""
                ang = np.pi / 180.0 if (angle == "radian" and j["type"] == "hinge") else 1.0      # degrees -> radians (hinges only)
                if j["range"]:
                    lo, hi = j["range"]
                    rng = f'range="{lo:.5f} {hi:.5f}"' if ang == 1.0 else f'range="{lo * ang:.7f} {hi * ang:.7f}"'
                damp = ""
                if not _bare:
                    dy = MT.tuned_joint(self, j)
                    c, f = dy["damping"], dy["frictionloss"]
                    if dy["auto"] and ms != 1.0:               # total mass changed by the scene: rule-computed damping and friction scale with the inertia
                        sc = ms ** 0.5 if "stiffness" in dy else ms
                        c, f = c * sc, (f if "stiffness" in dy else f * sc)
                    damp = f'damping="{c:.6g}" frictionloss="{f:.6g}"'
                    if f > 0:                                  # stiffer dry-friction constraint, so parts at rest do not creep under gravity
                        damp += f' solimpfriction="{MT.SOLIMP_FRICTION}"'
                    if j["range"]:                             # stiffer limits: no overshoot when swung to the stop (values and experiments at materials.LIMIT_SOLREF)
                        # joints that need a stiffer limit than the common value write limit_solref / limit_solimp in the meta's joint
                        # (lift slider of a screw cap: with the common value a tightened cap pulled outward with 50 N rises 0.9 mm,
                        # stiffened 0.16 mm, measured)
                        # limits without their own limit_solimp get impedance 0.99–0.9999 (materials.LIMIT_SOLIMP_LIGHT; how stiff a
                        # limit is depends on the part's inertia, see the explanation there)
                        lim_imp = j.get("limit_solimp") or MT.LIMIT_SOLIMP_LIGHT
                        damp += f' solreflimit="{j.get("limit_solref") or MT.LIMIT_SOLREF}" solimplimit="{lim_imp}"'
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
                    if "stiffness" in dy:                      # return spring (door handles, pedals, buttons return to rest when released)
                        damp += f' stiffness="{dy["stiffness"]:.6g}" springref="{dy.get("springref", 0.0) * ang:.6g}"'
                s += (f'<joint name="{P}{j["name"]}" type="{j["type"]}" pos="{j["pos"][0]:.5f} {j["pos"][1]:.5f} {j["pos"][2]:.5f}" '
                      f'axis="{j["axis"][0]:.5f} {j["axis"][1]:.5f} {j["axis"][2]:.5f}" {rng} {damp}/>')
            mat = b["material"]
            condim = b.get("condim") or (None if fixed else 4)
            # movable objects get at least condim=4: torsional friction about the contact normal. With 3, things on a single contact
            # point (a bottle held by spherical fingertips, round-bottomed things) have no resistance about the normal, spin in place
            # and swing down under the gravity torque when gripped. The measured cost is negligible (27% more constraints, same speed).
            gm = b.get("geom_material") or {}
            # collision pieces of light movable bodies (not a root body fixed to the world) use the light contact (materials.LIGHT_CONTACT)
            light = MT.is_light(total * ms) and not (top and fixed)        # light contact: the whole asset is light (see materials.LIGHT_MASS)
            # assets with light_contact: true at the top of their meta (small items a bit heavier than LIGHT_MASS that a robot hand can
            # equally press onto a table top) use the light contact too; only this asset's own meta counts, others are unaffected
            # (e.g. call_button, 50 g, see the notes in its meta)
            if not light and self.meta.get("light_contact") and not (top and fixed):
                light = True
            attr = MT.geom_attr(mat, condim, b.get("wheel"), light=light, roll=b.get("roll"))
            dens = f'density="{b["density"] * ms:.2f}" rgba="0.9 0.3 0.3 0.5"'
            for c in b["collision"]:
                s += f'<geom name="{P}{c}" type="mesh" mesh="{self.name}_{c}" group="3" {dens}{MT.geom_attr(gm[c], condim, b.get("wheel"), light=light, roll=b.get("roll")) if c in gm else attr}/>'
            if shell := b.get("collision_shell"):
                s += "".join(f'<geom name="{P}{k}_shell{i}" type="mesh" mesh="{self.name}_{k}_shell{i}" group="3" {dens}{attr}/>'
                             for i in range(len(shell["triangles"])))
            for i, g in enumerate(b.get("prims", ())):
                gq = g.get("quat", (1, 0, 0, 0))
                s += (f'<geom name="{P}{k}_prim{i}" type="{g["type"]}" size="{" ".join(f"{x:.5f}" for x in g["size"])}" '
                      f'pos="{g["pos"][0]:.5f} {g["pos"][1]:.5f} {g["pos"][2]:.5f}" quat="{gq[0]:.6f} {gq[1]:.6f} {gq[2]:.6f} {gq[3]:.6f}" group="3" {dens}'
                      f'{MT.geom_attr(g.get("material", mat), condim, b.get("wheel"), light=light, roll=b.get("roll"))}/>')
            li = MT.light_inertial(self, k, ms) if (MT.wants_inertia_floor(b["mass"] * ms, top and not fixed) and not _bare) else ""   # inertia floor (materials.LIGHT_RG)
            if li:
                s += li
            elif b.get("inertial"):                            # hollow object: mass distributed as a thin shell, not as solid convex pieces
                ine, mb = b["inertial"], max(b["mass"] * ms, 0.001)
                s += (f'<inertial pos="{ine["pos"][0]:.5f} {ine["pos"][1]:.5f} {ine["pos"][2]:.5f}" mass="{mb:.5f}" '
                      f'fullinertia="{" ".join(f"{x * mb:.4e}" for x in ine["inertia"])}"/>')
            elif not b["collision"] and not b.get("prims"):
                s += f'<inertial pos="0 0 0" mass="{max(b["mass"] * ms, 0.005):.4f}" diaginertia="1e-4 1e-4 1e-4"/>'
            return s + "".join(rec(c, False) for c in children[k]) + "</body>"

        # assets with hinges start with a comment that records the angle unit; build() in tests/behaviors/rig.py uses it to catch
        # "an asset written in degrees spliced into a model compiled in radians"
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
        out = "".join(f'<exclude body1="{P}{b["parent"]}" body2="{P}{k}"/>'
                      for k, b in self.meta["bodies"].items() if b["parent"])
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
        """One visible part for the renderer: the MuJoCo body it follows, the object and the part's name in it, and where its look
        is: a collection named <object>__<part> of look.blend (materials and modifiers intact), or a glTF file."""
        entry = dict(body=body, object=self.name, part=part)
        if self.blend:
            return dict(entry, blend=self.blend, collection=f"{self.name}__{part}")
        visible = [k for k, b in self.meta["bodies"].items() if b["visual"]]
        return dict(entry, file=os.path.join(self.dir, "look.glb" if len(visible) == 1 else f"look.{part}.glb"))

    def look_assets(self):
        return [self.look_entry(self.prefix + k, k) for k, b in self.meta["bodies"].items() if b["visual"]]

    def joints(self):
        return {b["joint"]["name"]: b["joint"] for b in self.meta["bodies"].values() if b.get("joint")}
