"""The resident's joints: reading the joint definition table (src/robocare/resident/data/joints.yaml), building the MJCF joints and the
elements outside the body tree, and one read/write interface for the joints. The per-region axis and zero-point algorithms are in
src/robocare/resident/joint_axes.py.

Joints
    Human.body_xml() builds, for every bone of the definition table, one or more single-axis joints (hinge); a bone with `axes: []` is welded
    to its parent. Every bone of the resident must be in the table. Human.extra_xml() gives the
    couplings, tendon limits and passive resistances that are not in the body tree; world.build puts them into the model.

Definition table
    One file, src/robocare/resident/data/joints.yaml, with one top-level section per region: common (defaults only), arm, hand, leg, trunk.
    load_spec() merges the sections in the order written: defaults only in common; bones merged by name (a bone in two sections is an
    error); couplings / tendon_limits / passive concatenated in order. The fields are described at the top of the common section.

Registering algorithms
    Axis directions and zero points are computed by named algorithms (AXIS_ALGOS / ZERO_ALGOS). The regions register theirs in
    src/robocare/resident/joint_axes.py (one section per region) with a decorator:

        from .joints import register_axis, register_zero, bone_dir

        @register_axis("knee_plane")                 # names are global; a duplicate name is an error
        def knee_plane(human, side, p):              # side = ".L" / ".R" / ""; p = the axis entry of the table (dict)
            return np.cross(bone_dir(human, side, p["a"]), bone_dir(human, side, p["b"]))   # vector in the parent / child body frame (= world frame at rest), need not be unit

        @register_zero("my_zero")
        def my_zero(human, side, axis_spec, axis):   # anatomical angle of this axis in the rest pose (rad)
            return 0.0

    The first load_spec() imports joint_axes, so nothing has to be registered elsewhere.

Geometry (same as body_model.py)
    In the rest pose (Anny's A pose) every body frame is aligned with the world and has its origin at the bone head, so "world direction at
    rest" is the direction in the parent and child body frames.

Zero points
    The qpos of every hinge is the anatomical angle of its axis (rad): the MJCF ref = the anatomical angle in the rest pose (ZERO_ALGOS), so
    qpos0 = ref and range / springref are written as anatomical angles; the actual rotation of a joint is qpos - qpos0. "Back to the rest
    pose" means writing qpos0 (JointIO.reset), not 0. The hinges of one body compose in the order written:
    q_parent->child = R(a1, th1 - ref1) R(a2, th2 - ref2) ... (a_k in body-local coordinates, each turned by the ones before it).
    Couplings and tendons are written in anatomical angles too (polynomials and tendon lengths are linear combinations of anatomical
    angles); extra_xml converts them to MuJoCo's conventions:
      the polycoef of equality/joint is expanded about qpos0 in MuJoCo (y - y0 = sum a_i (x - x0)^i); extra_xml shifts "y = sum c_i x^i";
      the length of a fixed tendon = sum coef * qpos (qpos is the anatomical angle in rad, independent of compiler angle, so range and
      springlength are always in radians).

Interface
    io = human.jio                               # created lazily once the Human is bound to a model
    io.kind(bone) -> "hinge" | "fixed"; io.dof_names(bone) -> e.g. ("flex", "pron")
    io.qpos_idx(bone) / io.dof_idx(bone) -> np.ndarray of indices
    io.get_quat(bone) / io.set_quat(bone, q, clip=False) -> projection error (deg)
    io.get_angles(bone) / io.set_angles(bone, angles)  anatomical angles (rad) = the qpos of the axes
    io.quat_from_angles(bone, angles) / io.angles_from_quat(bone, q) -> (angles, error rad)   pure conversions, data untouched
    io.aim(bone, v0, t): turn the child direction v0 towards t in the parent frame (solves the direction only; axes that do not change it stay)
    io.reset() (whole body to the rest pose), io.set_springref(bone, angles), io.tune_damping(ratio=None), io.layout(), io.blend(qa, qb, t)
    After changing qpos call mj_kinematics / mj_forward yourself (unlike Human.set_joint, JointIO does not).
"""

import math
import os

import numpy as np
import yaml

from robocare import paths
from robocare.names import resolve
from robocare.physics.materials import constraint_tc, spring_damping

SPEC_PATH = os.path.join(paths.PACKAGE, "resident", "data", "joints.yaml")
SECTIONS = (
    "common",
    "arm",
    "hand",
    "leg",
    "trunk",
)  # the regions of the table, in the order they are merged (common first)
LIST_KEYS = ("couplings", "tendon_limits", "passive")


# ---------------------------------------------------------------- algorithm registration
AXIS_ALGOS = {}
ZERO_ALGOS = {}


def solreflimit(v):
    """A joints.yaml solreflimit [time constant, damping ratio] as numbers: the time constant "constraint" is the constraint class
    (materials.constraint_tc, two timesteps; the light-part floor follows at compile)."""
    tc, ratio = v
    return [constraint_tc() if tc == "constraint" else float(tc), float(ratio)]


def _register(table, kind, name):
    def deco(fn):
        if name in table and table[name] is not fn:
            raise ValueError(
                f"joints: {kind} algorithm {name!r} is registered twice "
                f"(already {table[name].__module__}.{table[name].__name__})"
            )
        table[name] = fn
        return fn

    return deco


def register_axis(name):
    """Decorator: register an axis direction algorithm fn(human, side, p) -> 3-vector (child body local coordinates; normalized)."""
    return _register(AXIS_ALGOS, "axis", name)


def register_zero(name):
    """Decorator: register a zero-point algorithm fn(human, side, axis_spec, axis) -> anatomical angle in the rest pose (rad)."""
    return _register(ZERO_ALGOS, "zero-point", name)


_ALGO_MODULES_LOADED = False


def load_algorithms():
    """Import src/robocare/resident/joint_axes.py once: the regions' algorithms and hooks register themselves on import."""
    global _ALGO_MODULES_LOADED
    if _ALGO_MODULES_LOADED:
        return
    _ALGO_MODULES_LOADED = True
    from . import joint_axes  # noqa: F401


# ---------------------------------------------------------------- definition table
_SPEC = {}


def _merge(sections):
    """sections: [(name, the section's dict), ...] in merge order."""
    out = dict(defaults={}, bones={}, **{k: [] for k in LIST_KEYS})
    where = {}
    for name, s in sections:
        s = s or {}
        unknown = set(s) - {"schema_version", "defaults", "bones", "posture_tone_scale", *LIST_KEYS}
        if unknown:
            raise ValueError(f"joints: section {name} has unknown top-level fields {sorted(unknown)}")
        if s.get("defaults"):
            if name != "common" and len(sections) > 1:
                raise ValueError(f"joints: defaults belong in the common section only, section {name} has them too")
            out["defaults"].update(s["defaults"])
        for bone, spec in (s.get("bones") or {}).items():
            if bone in where:
                raise ValueError(f"joints: bone {bone!r} is in both sections {where[bone]} and {name}")
            where[bone] = name
            out["bones"][bone] = spec
        for k in LIST_KEYS:
            for item in s.get(k) or []:
                out[k].append(dict(item, _file=name))
        # {posture: {bone: tone factor}} (dynamic.Body multiplies it onto the hinge stiffness by opening posture)
        for post, tab in (s.get("posture_tone_scale") or {}).items():
            dst = out.setdefault("posture_tone_scale", {}).setdefault(post, {})
            for bone, f in tab.items():
                if bone in dst:
                    raise ValueError(
                        f"joints: posture_tone_scale {post}/{bone} is written twice (once in another section)"
                    )
                dst[bone] = float(f)
    out["_files"] = [name for name, _ in sections]
    out["_where"] = where
    return out


# ---------------------------------------------------------------- what follows a change of the spring zeros (registered by the regions)
SPRING_HOOKS = []


def register_spring_hook(fn):
    """Register fn(model, prefix): called after anything changes the spring zero points of the single-axis joints (qpos_spring;
    dynamic.Body.set_spring calls run_spring_hooks), e.g. the trunk's coupling tendon zero = sum coef*qpos_spring. Each function is
    registered only once."""
    if fn not in SPRING_HOOKS:
        SPRING_HOOKS.append(fn)
    return fn


def run_spring_hooks(model, prefix):
    load_algorithms()
    for fn in SPRING_HOOKS:
        fn(model, prefix)


# ---------------------------------------------------------------- what must follow once a pose is set (registered by the regions)
POSE_HOOKS = []


def register_pose_hook(fn):
    """Register fn(jio): called after Human sets a pose (reset_pose, set_pose, arms, reach); changes only data.qpos and does not run
    kinematics. E.g. the arm's girdle_follow: clavicle and scapula are posed where the coupling springs exert no force. Each function
    is registered only once."""
    if fn not in POSE_HOOKS:
        POSE_HOOKS.append(fn)
    return fn


def run_pose_hooks(jio):
    load_algorithms()
    for fn in POSE_HOOKS:
        fn(jio)
    return bool(POSE_HOOKS)


def load_spec(path=SPEC_PATH):
    """The merged definition table (dict: defaults, bones, couplings, tendon_limits, passive). path is a table file with one section per
    region (SECTIONS order: common first, then the regions in the order written)."""
    load_algorithms()
    path = os.path.abspath(path)
    if path not in _SPEC:
        with open(path) as f:
            doc = yaml.safe_load(f) or {}
        unknown = set(doc) - set(SECTIONS)
        if unknown:
            raise ValueError(f"joints: {path} has unknown sections {sorted(unknown)} (known: {SECTIONS})")
        _SPEC[path] = _merge([(name, doc[name]) for name in SECTIONS if name in doc])
    return _SPEC[path]


# ---------------------------------------------------------------- quaternions (w, x, y, z)
def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def qaxis(axis, ang):
    return np.array([np.cos(ang / 2), *(np.sin(ang / 2) * np.asarray(axis, float))])


def qrot(q, v):
    return qmul(qmul(q, [0.0, *v]), qconj(q))[1:]


def qangle(a, b):
    """Rotation angle between two quaternions (rad)."""
    # by atan2, which keeps precision at small angles (arccos near 1 resolves only ~3e-8 rad)
    r = qmul(qconj(np.asarray(a, float)), np.asarray(b, float))
    return 2 * np.arctan2(np.linalg.norm(r[1:]), abs(r[0]))


def qlog(q):
    q = q if q[0] >= 0 else -q
    s = np.linalg.norm(q[1:])
    return np.zeros(3) if s < 1e-12 else q[1:] / s * 2 * np.arctan2(s, q[0])


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _side(bone):
    return bone[-2:] if bone[-2:] in (".L", ".R") else ""


def _base(bone):
    return bone[:-2] if _side(bone) else bone


def _sided(v, side):
    """A value of the form {L: , R: } taken by side (a midline bone takes the L entry, or 1 if there is none)."""
    if isinstance(v, dict):
        return v.get(side[-1] if side else "L", v.get("C", 1))
    return v


# ---------------------------------------------------------------- general axis and zero-point algorithms (the per-region ones are in joint_axes.py)
def bone_dir(human, side, pair):
    """Unit vector in the rest pose from the head of bone pair[0] to the head of bone pair[1] (bone names without .L/.R, completed
    by side). pair[1] written 'tail:bone' takes the bone's tail."""
    a = human.heads[human.idx(pair[0] + side)]
    b = (
        human.tails[human.idx(pair[1][5:] + side)]
        if pair[1].startswith("tail:")
        else human.heads[human.idx(pair[1] + side)]
    )
    return _unit(b - a)


_dir = bone_dir


def midline_sign(side):
    """The left side is at +x: '.L' -> +1, '.R' -> -1, midline -> +1."""
    return -1.0 if side == ".R" else 1.0


def signed_angle(v0, v1, axis):
    """Angle from v0 to v1 about axis (rad, right-handed); v0 and v1 are first projected onto the plane normal to axis."""
    a = v0 - np.dot(v0, axis) * axis
    b = v1 - np.dot(v1, axis) * axis
    return float(np.arctan2(np.dot(np.cross(a, b), axis), np.dot(a, b)))


_signed_angle = signed_angle


@register_axis("bone_axis")
def axis_bone_axis(human, side, p):
    """Along the bone's long axis (rest pose bone[0] -> bone[1]); sign may be given per side ({L: , R: })."""
    return float(_sided(p.get("sign", 1), side)) * bone_dir(human, side, p["bone"])


@register_axis("plane_normal")
def axis_plane_normal(human, side, p):
    """Normal to the plane of two bone segments: normalize(dir(a) x dir(b))*sign (knees, interphalangeal joints and the like)."""
    return float(_sided(p.get("sign", 1), side)) * _unit(
        np.cross(bone_dir(human, side, p["a"]), bone_dir(human, side, p["b"]))
    )


@register_axis("fixed")
def axis_fixed(human, side, p):
    """A vector given directly (for debugging; on the right side mirrored in x as an axial vector: (-x, y, z) negated = (x, -y, -z),
    so that positive rotations on the left and right mirror each other)."""
    v = np.asarray(p["vec"], float)
    return _unit(v if side != ".R" else v * [1, -1, -1])


@register_zero("rest")
def zero_rest(human, side, axis_spec, axis):
    """The rest pose is anatomical 0 deg."""
    return 0.0


# ---------------------------------------------------------------- definition table -> the joints of each bone
class AxisDef:
    def __init__(self, **k):
        self.__dict__.update(k)

    def __repr__(self):
        return (
            f"AxisDef({self.name}, axis={np.round(self.axis, 4)}, ref={np.degrees(self.ref):.2f}°, "
            f"range={np.round(np.degrees(self.range), 2)}°, k={self.stiffness}, c={self.damping})"
        )


def bone_defs(human, spec=None):
    """{full bone name (with .L/.R): [AxisDef, ...]}, only for bones listed in the table. Cached per human."""
    spec = spec or load_spec()
    key = id(spec)
    cache = human.__dict__.setdefault("_jdefs", {})
    if key in cache:
        return cache[key]
    from . import body as dynamic  # reads only the rom of body.yaml

    rom = dynamic.config()["rom"]
    D = spec.get("defaults", {})
    out = {}
    for base, bs in (spec.get("bones") or {}).items():
        sides = [s for s in (".L", ".R") if base + s in human.labels] or [""]
        for side in sides:
            bone = base + side
            axes = []
            for a in bs["axes"]:
                algo = a["axis"]["algo"]
                if algo not in AXIS_ALGOS:
                    raise ValueError(
                        f"joints: {bone}: axis {a['name']} uses an unregistered algorithm {algo!r} "
                        f"(registered: {sorted(AXIS_ALGOS)})"
                    )
                ax = AXIS_ALGOS[algo](human, side, a["axis"])
                z = a.get("zero", {"algo": "rest"})
                ref = np.radians(z["deg"]) if "deg" in z else ZERO_ALGOS[z["algo"]](human, side, a["axis"], _unit(ax))
                r = a.get("rom") or {}
                if "range_deg" in a:
                    rng = np.radians(
                        _sided(a["range_deg"], side) if isinstance(a["range_deg"], dict) else a["range_deg"]
                    )
                else:
                    rng = np.sort(np.radians(rom[r["key"]][r["comp"]]) * _sided(r.get("sign", 1), side))
                # per-person range of motion (a household member's own, e.g. a child's flexibility: human.rom_override =
                # {base bone: {axis name: [lo, hi] deg}}); absent on the S01 resident, whose table is never changed
                ov = ((getattr(human, "rom_override", None) or {}).get(base) or {}).get(a["name"])
                if ov is not None:
                    rng = np.radians(np.asarray(ov, float))
                dmp = a.get("damping", {"ratio": D.get("damping_ratio", 0.7), "fallback": 0.0})
                kpoly = a.get("stiffness_poly")
                axes.append(
                    AxisDef(
                        name=a["name"],
                        bone=bone,
                        axis=_unit(ax),
                        ref=float(ref),
                        range=np.asarray(rng, float),
                        stiffness=float(kpoly[0] if kpoly else a.get("stiffness", 0.0)),
                        stiffness_poly=[float(x) for x in kpoly] if kpoly else None,
                        springref=float(np.radians(a["springref_deg"])) if "springref_deg" in a else float(ref),
                        damping=float(dmp["fallback"]) if isinstance(dmp, dict) else float(dmp),
                        damping_ratio=dmp.get("ratio") if isinstance(dmp, dict) else None,
                        armature=float(a.get("armature", D.get("armature", 0.0))),
                        solreflimit=solreflimit(a.get("solreflimit", D.get("solreflimit", [0.02, 1]))),
                        solimplimit=list(a.get("solimplimit", D.get("solimplimit", [0.9, 0.95, 0.001, 0.5, 2]))),
                        rom=dict(r, sign=_sided(r.get("sign", 1), side)) if r else None,
                    )
                )
            out[bone] = axes
    cache[key] = out
    return out


def joint_name(prefix, bone, axis_name):
    return f"{prefix}{bone}_{axis_name}"


def _num(x):
    return " ".join(f"{float(v):.10g}" for v in np.atleast_1d(x))


def joint_xml(human, bone, angle="degree", spec=None):
    """The <joint .../> elements of this bone (one hinge per axis; "" for a bone welded to its parent). Every bone must be in the table."""
    defs = bone_defs(human, spec).get(bone)
    if defs is None:
        raise ValueError(f"joints: bone {bone!r} is not in the joint definition table ({SPEC_PATH})")
    cv = (lambda x: np.degrees(x)) if angle == "degree" else (lambda x: x)
    s = ""
    for a in defs:
        lo, hi = cv(a.range)
        k = a.stiffness_poly if a.stiffness_poly else [a.stiffness]
        s += (
            f'<joint name="{joint_name(human.prefix, bone, a.name)}" type="hinge" pos="0 0 0" '
            f'axis="{a.axis[0]:.8f} {a.axis[1]:.8f} {a.axis[2]:.8f}" ref="{cv(a.ref):.8f}" '
            f'limited="true" range="{lo:.6f} {hi:.6f}" '
            f'solreflimit="{_num(a.solreflimit)}" solimplimit="{_num(a.solimplimit)}" '
            f'stiffness="{_num(k)}" springref="{cv(a.springref):.8f}" damping="{spring_damping(a.damping, k[0]):g}" armature="{a.armature:g}"/>'
        )
    return s


# ---------------- elements outside the body tree: couplings, tendon limits, passive resistance (Human.extra_xml -> world.build)
def _expand(names, human):
    """Expand the '{side}' placeholder into the .L / .R that exist; names without it as they are. Returns [(side, {names with the
    placeholder replaced...})]."""
    txt = " ".join(names)
    if "{side}" not in txt:
        return [("", None)]
    return [(s, s) for s in (".L", ".R")]


def _jfull(human, name, side):
    """'bone{side}_axis' -> full MJCF joint name; checks that it is a hinge built from the definition table."""
    n = name.replace("{side}", side)
    bone, ax = n.rsplit("_", 1)
    defs = bone_defs(human).get(bone)
    if defs is None or ax not in [a.name for a in defs]:
        raise ValueError(
            f"joints: reference to a single-axis joint that does not exist {n!r} "
            f"(bone not in the definition table, or wrong axis name)"
        )
    return joint_name(human.prefix, bone, ax), next(a for a in defs if a.name == ax)


def poly_about(c, x0, y0):
    """y = sum c_i x^i (anatomical angles) -> polycoef of a MuJoCo equality/joint: y - y0 = sum a_i (x - x0)^i (x0, y0 = qpos0 of the
    two joints)."""
    c = np.zeros(5) if c is None else np.r_[np.asarray(c, float), np.zeros(5)][:5]
    p = np.polynomial.Polynomial(c)
    shifted = p(np.polynomial.Polynomial([x0, 1.0]))  # p(x0 + u), expanded in u
    a = np.r_[shifted.coef, np.zeros(5)][:5]
    a[0] -= y0
    return a


def _tendon_joints(human, joints, side):
    out = ""
    for jn, coef in joints.items():
        full, _ = _jfull(human, jn, side)
        out += f'<joint joint="{full}" coef="{float(coef):.10g}"/>'
    return out


def extra_xml(human, spec=None):
    """{'tendon': '<fixed .../>...', 'equality': '<joint .../>...'} (without the outer tags; world.build inserts them). Everything is
    written in anatomical angles (rad), independent of compiler angle.

    couplings:
      - {type: equality_joint, joint1: "joint of y", joint2: "joint of x", poly: [c0, c1, ...],  # y = sum c_i x^i (rad); hard coupling
         solref: [.., ..], solimp: [...]}                                                      # softer values let it be pushed apart
      - {type: tendon_spring, joints: {joint: coef, ...}, stiffness: k or [a, b, c], damping: c,   # soft coupling: L = sum coef*q,
         springlength_deg: 0}                                                                  # spring zero (deg -> rad), default 0
    tendon_limits:
      - {name: ..., joints: {joint: coef, ...}, range_deg: [lo, hi], solreflimit: [...], solimplimit: [...]}   # lo <= sum coef*q <= hi
    passive:
      - {type: deadband_tendon, name: ..., joints: {joint: coef, ...}, springlength_deg: [lo, hi],   # dead band: no force within range,
         stiffness: [a, b, c], damping: c}                                                          # beyond it f = a*x + b*x^2 + c*x^3
      (the polynomial stiffness of a single joint is written directly in axes: stiffness_poly: [a, b, c])
    Names containing {side} produce one item per side; joint name = bone{side}_axisname (without prefix)."""
    spec = spec or load_spec()
    P = human.prefix
    ten, eq = "", ""
    # per-person changes of named items (a household member's own range of motion: human.tendon_override = {item name as written
    # in the table, e.g. "hip_er{side}": {field: value}}); absent on the S01 resident
    tov = getattr(human, "tendon_override", None) or {}
    for kind in LIST_KEYS:
        added = [dict(v, name=k) for k, v in tov.items() if v.get("add") == kind]  # a member's own extra items
        for it in [*(spec.get(kind) or []), *added]:
            if it.get("name") in tov and it.get("add") is None:
                it = dict(it, **tov[it["name"]])
            t = it.get("type", "tendon_limit" if kind == "tendon_limits" else None)
            names = [it.get("joint1", ""), it.get("joint2", ""), it.get("name", ""), *(it.get("joints") or {}).keys()]
            for side, _ in _expand(names, human):
                nm = (it.get("name") or f"{kind}_{len(ten) + len(eq)}").replace("{side}", side)
                if t == "equality_joint":
                    j1, a1 = _jfull(human, it["joint1"], side)
                    j2, a2 = _jfull(human, it["joint2"], side)
                    pc = poly_about(it.get("poly", [0, 1]), a2.ref, a1.ref)
                    eq += (
                        f'<joint name="{P}{nm}" joint1="{j1}" joint2="{j2}" polycoef="{_num(pc)}"'
                        + (f' solref="{_num(it["solref"])}"' if "solref" in it else "")
                        + (f' solimp="{_num(it["solimp"])}"' if "solimp" in it else "")
                        + "/>"
                    )
                elif t in ("tendon_spring", "deadband_tendon"):
                    sl = np.radians(np.atleast_1d(it.get("springlength_deg", 0.0)).astype(float))
                    if len(sl) == 1 and abs(sl[0] + 1) < 1e-9:
                        raise ValueError(
                            "joints: the springlength of a fixed tendon cannot be -1 "
                            '(MuJoCo reads it as "compute from qpos_spring"); write -0.99999'
                        )
                    k = np.atleast_1d(it.get("stiffness", 0.0)).astype(float)
                    ten += (
                        f'<fixed name="{P}{nm}" springlength="{_num(sl)}" stiffness="{_num(k)}" damping="{float(it.get("damping", 0.0)):g}">'
                        + _tendon_joints(human, it["joints"], side)
                        + "</fixed>"
                    )
                elif t == "tendon_limit":
                    # limit softness not given: the defaults, as for joint limits (MuJoCo's own default 0.02 s is rather soft)
                    lo, hi = np.radians(it["range_deg"])
                    D = spec.get("defaults", {})
                    srl, sil = it.get("solreflimit", D.get("solreflimit")), it.get("solimplimit", D.get("solimplimit"))
                    srl = None if srl is None else solreflimit(srl)
                    ten += (
                        f'<fixed name="{P}{nm}" limited="true" range="{lo:.10g} {hi:.10g}"'
                        + (f' solreflimit="{_num(srl)}"' if srl is not None else "")
                        + (f' solimplimit="{_num(sil)}"' if sil is not None else "")
                        + ">"
                        + _tendon_joints(human, it["joints"], side)
                        + "</fixed>"
                    )
                else:
                    raise ValueError(f"joints: section {it.get('_file')}, {kind}: unknown type {t!r}")
    return dict(tendon=ten, equality=eq)


def quat_of(axes, refs, vals):
    """R(a1, v1 - r1)*R(a2, v2 - r2)*..."""
    q = np.array([1.0, 0, 0, 0])
    for a, r, v in zip(axes, refs, vals):
        q = qmul(q, qaxis(a, v - r))
    return q


def _tmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _taxis(ax, ang):
    s = math.sin(ang / 2)
    return (math.cos(ang / 2), s * ax[0], s * ax[1], s * ax[2])


def _gn_fast(axes, refs, q, x0, iters):
    """Pure-float version of _gn (inverse solving took over half the time of building an opening): the same Gauss-Newton iteration
    (same Jacobian, step and stopping rule), with the small least-squares problem solved by normal equations (falling back to
    numpy.linalg.lstsq when ill-conditioned). Against _gn_ref on 150 random poses for each of 21 single-axis bones: solutions differ
    by <= 1.4e-14 rad, errors by <= 4e-15, none converges to a different solution; about 7 times faster."""
    n = len(axes)
    A = [tuple(float(v) for v in a) for a in axes]
    rf = [float(r) for r in refs]
    qw, qx_, qy, qz = (float(v) for v in q)
    x = [float(v) for v in x0]
    for _ in range(iters):
        Q = [_taxis(A[k], x[k] - rf[k]) for k in range(n)]
        qq = (1.0, 0.0, 0.0, 0.0)
        for k in range(n):
            qq = _tmul(qq, Q[k])
        # e = qlog(conj(qq) * q)
        rw, rx, ry, rz = _tmul((qq[0], -qq[1], -qq[2], -qq[3]), (qw, qx_, qy, qz))
        if rw < 0:
            rw, rx, ry, rz = -rw, -rx, -ry, -rz
        s = math.sqrt(rx * rx + ry * ry + rz * rz)
        if s < 1e-12:
            e = (0.0, 0.0, 0.0)
        else:
            f = 2 * math.atan2(s, rw) / s
            e = (rx * f, ry * f, rz * f)
        # Jacobian: column k = (R_{k+1}...R_n)^-1 a_k
        cols = [None] * n
        tw, tx, ty, tz = 1.0, 0.0, 0.0, 0.0
        for k in range(n - 1, -1, -1):
            # qrot(conj(tail), a_k)
            c = (tw, -tx, -ty, -tz)
            a = A[k]
            v = _tmul(_tmul(c, (0.0, a[0], a[1], a[2])), (tw, tx, ty, tz))
            cols[k] = (v[1], v[2], v[3])
            tw, tx, ty, tz = _tmul(Q[k], (tw, tx, ty, tz))
        dx = _lsq(cols, e)
        x = [x[k] + dx[k] for k in range(n)]
        if math.sqrt(sum(d * d for d in dx)) < 1e-12:
            break
    return np.array(x), _tangle(axes, refs, x, (qw, qx_, qy, qz))


def _lsq(cols, e):
    n = len(cols)
    G = [[sum(cols[i][r] * cols[j][r] for r in range(3)) for j in range(n)] for i in range(n)]
    b = [sum(cols[i][r] * e[r] for r in range(3)) for i in range(n)]
    if n == 1:
        if G[0][0] > 1e-24:
            return [b[0] / G[0][0]]
    elif n == 2:
        det = G[0][0] * G[1][1] - G[0][1] * G[1][0]
        if abs(det) > 1e-10 * (G[0][0] * G[1][1] + 1e-300):
            return [(b[0] * G[1][1] - G[0][1] * b[1]) / det, (G[0][0] * b[1] - G[1][0] * b[0]) / det]
    elif n == 3:
        a, bb, c = G[0]
        d, e_, f = G[1]
        g, h, i = G[2]
        c00, c01, c02 = e_ * i - f * h, -(d * i - f * g), d * h - e_ * g
        det = a * c00 + bb * c01 + c * c02
        if abs(det) > 1e-10 * (a * e_ * i + 1e-300):
            c10, c11, c12 = -(bb * i - c * h), a * i - c * g, -(a * h - bb * g)
            c20, c21, c22 = bb * f - c * e_, -(a * f - c * d), a * e_ - bb * d
            return [
                (c00 * b[0] + c10 * b[1] + c20 * b[2]) / det,
                (c01 * b[0] + c11 * b[1] + c21 * b[2]) / det,
                (c02 * b[0] + c12 * b[1] + c22 * b[2]) / det,
            ]
    J = np.array(cols).T
    return list(np.linalg.lstsq(J, np.array(e), rcond=None)[0])


def _tangle(axes, refs, x, q):
    qq = (1.0, 0.0, 0.0, 0.0)
    for a, r, v in zip(axes, refs, x):
        qq = _tmul(qq, _taxis(a, float(v) - float(r)))
    r = _tmul((qq[0], -qq[1], -qq[2], -qq[3]), q)
    return 2 * math.atan2(math.sqrt(r[1] * r[1] + r[2] * r[2] + r[3] * r[3]), abs(r[0]))


def _gn(axes, refs, q, x0, iters):
    return _gn_fast(axes, refs, q, x0, iters)


def _gn_ref(axes, refs, q, x0, iters):
    """The plain numpy version (for comparison and debugging)."""
    x = np.array(x0, float)
    for _ in range(iters):
        qx = quat_of(axes, refs, x)
        e = qlog(qmul(qconj(qx), q))  # remaining rotation in the child body frame
        # d/dx_k: direction of axis k in the child frame = (R_{k+1}...R_n)^-1 a_k
        J = np.zeros((3, len(axes)))
        tail = np.array([1.0, 0, 0, 0])
        for k in range(len(axes) - 1, -1, -1):
            J[:, k] = qrot(qconj(tail), axes[k])
            tail = qmul(qaxis(axes[k], x[k] - refs[k]), tail)
        dx = np.linalg.lstsq(J, e, rcond=None)[0]
        x = x + dx
        if np.linalg.norm(dx) < 1e-12:
            break
    return x, qangle(quat_of(axes, refs, x), q)


def _wrap(x, c):
    return (x - c + np.pi) % (2 * np.pi) - np.pi + c


def solve_angles(axes, refs, q, inits, centers=None, iters=30, ranges=None, prefer=None, alts=True):
    """Project the parent->child quaternion q onto the poses spanned by these axes (least rotation error, Gauss-Newton). Returns
    (angles, error rad).
    With several axes one pose may have several correct sets of angles (the "other branch" of Euler angles: with 3 axes
    (th1+pi, pi-th2, th3+pi) and the like). So after each initial value converges, the other branches derived from it are solved
    too; among the sets with equal error (difference < 1e-9) the ones within ranges win first, then the one nearest to prefer
    (default centers). Angles are wrapped to (centre - pi, centre + pi]."""
    axes = [np.asarray(a, float) for a in axes]
    q = np.asarray(q, float) / np.linalg.norm(q)
    n = len(axes)
    c = np.asarray(centers, float) if centers is not None else np.zeros(n)
    cands = []
    for x0 in inits:
        x, err = _gn(axes, refs, q, x0, iters)
        cands.append((x, err))
        # other branch: first and last axes plus pi, the middle one pi - th or -th (Tait-Bryan / proper Euler)
        if n >= 2 and alts:
            alts = []
            for mid in (np.pi - x[1], -x[1]):
                y = x.copy()
                y[0] += np.pi
                y[1] = mid
                if n >= 3:
                    y[2] += np.pi
                alts.append(y)
            for y in alts:
                cands.append(_gn(axes, refs, q, y, iters))
    best_err = min(e for _, e in cands)
    tie = [(_wrap(x, c), e) for x, e in cands if e <= best_err + 1e-9]
    ref = c if prefer is None else np.asarray(prefer, float)

    def key(xe):
        x, _ = xe
        inside = True if ranges is None else bool(np.all((x >= ranges[:, 0] - 1e-9) & (x <= ranges[:, 1] + 1e-9)))
        return (0 if inside else 1, float(np.linalg.norm(_wrap(x - ref, 0.0))))

    x, err = min(tie, key=key)
    return x, err


def closed_form_init(axes, refs, q, child_dir):
    """Closed-form initial value for two axes with the second along the child segment: the first aligns the segment direction, the
    second takes the remaining twist."""
    if len(axes) != 2 or abs(np.dot(axes[1], child_dir)) < 0.99:
        return None
    d = qrot(q, child_dir)
    a1 = refs[0] + _signed_angle(child_dir, d, axes[0])
    r = qmul(qconj(qaxis(axes[0], a1 - refs[0])), q)
    tw = 2 * np.arctan2(np.dot(r[1:], axes[1]), r[0])
    return [a1, refs[1] + tw]


# ---------------------------------------------------------------- unified interface
class JointIO:
    """The joints of one Human in one compiled model: hinge bones (one or more single-axis joints) and welded bones."""

    def __init__(self, human, model, data, prefix=None):
        """human may be None (only the model is at hand, e.g. dynamic.Body without a Human): the bones are then the bodies of the model
        that start with the prefix, carry joints and are not the root; tune_damping then uses the default damping ratio."""
        import mujoco

        self.h, self.model, self.data, self.mj = human, model, data, mujoco
        P = self.prefix = human.prefix if human is not None else (prefix or "p_")
        self.bones = {}
        self.order = []
        if human is not None:
            names = [human.labels[i] for i in human.kept if human.parent[i] >= 0]
        else:
            rj = resolve(model, "joint", "root", prefix=P)
            rb = int(model.jnt_bodyid[rj])
            names = [
                model.body(b).name[len(P) :]
                for b in range(model.nbody)
                if b != rb and model.body_rootid[b] == model.body_rootid[rb] and model.body(b).name.startswith(P)
            ]
        for bone in names:
            b = resolve(model, "body", bone, prefix=P)
            j0, nj = model.body_jntadr[b], model.body_jntnum[b]
            jids = list(range(j0, j0 + nj))
            types = [int(model.jnt_type[j]) for j in jids]
            if all(t == int(mujoco.mjtJoint.mjJNT_HINGE) for t in types) and nj:
                e = dict(
                    kind="hinge",
                    jids=jids,
                    qidx=np.array([model.jnt_qposadr[j] for j in jids]),
                    didx=np.array([model.jnt_dofadr[j] for j in jids]),
                    names=tuple(model.joint(j).name[len(P) + len(bone) + 1 :] for j in jids),
                    axes=[model.jnt_axis[j].copy() for j in jids],
                    refs=np.array([model.qpos0[model.jnt_qposadr[j]] for j in jids]),
                    ranges=np.array([model.jnt_range[j] for j in jids]),
                )
                e["centers"] = e["ranges"].mean(1)
            elif not types:
                # welded to the parent bone (axes: [] in the definition table, e.g. the 2nd and 3rd metacarpals)
                e = dict(
                    kind="fixed",
                    jids=[],
                    qidx=np.zeros(0, int),
                    didx=np.zeros(0, int),
                    names=(),
                    axes=[],
                    refs=np.zeros(0),
                    ranges=np.zeros((0, 2)),
                    centers=np.zeros(0),
                )
            else:
                raise ValueError(f"{bone}: unsupported joint combination {types}")
            e["body"] = b
            self.bones[bone] = e
            self.order.append(bone)
        self.order.sort(
            key=lambda b: self.bones[b]["qidx"][0] if len(self.bones[b]["qidx"]) else np.inf
        )  # welded bones go last
        rj = resolve(model, "joint", "root", prefix=P)
        q0, v0 = model.jnt_qposadr[rj], model.jnt_dofadr[rj]
        nq = 7 + sum(len(e["qidx"]) for e in self.bones.values())
        nv = 6 + sum(len(e["didx"]) for e in self.bones.values())
        self.qslice, self.vslice = slice(q0, q0 + nq), slice(v0, v0 + nv)

    # ---- queries
    def kind(self, bone):
        return self.bones[bone]["kind"]

    def dof_names(self, bone):
        return self.bones[bone]["names"]

    def qpos_idx(self, bone):
        return self.bones[bone]["qidx"]

    def dof_idx(self, bone):
        return self.bones[bone]["didx"]

    def axis_rom(self, bone):
        """Per hinge axis, the rom component of body.yaml it reads ('flex' | 'lateral' | 'twist', sign), from the table's rom entry (no geometry)."""
        e = self.bones[bone]
        if "rom" not in e:
            spec = load_spec()
            bs = (spec.get("bones") or {}).get(_base(bone), {})
            by = {a["name"]: a.get("rom") or {} for a in bs.get("axes", [])}
            e["rom"] = [
                ((by.get(n) or {}).get("comp", "flex"), float(_sided((by.get(n) or {}).get("sign", 1), _side(bone))))
                for n in e["names"]
            ]
        return e["rom"]

    def hinge_bones(self):
        return [b for b in self.order if self.bones[b]["kind"] == "hinge"]

    def layout(self):
        """[(bone, kind, qpos offset (from the start of qslice), count)] in qpos order; the root (7 values) is not included."""
        s = self.qslice.start
        return [
            (
                b,
                self.bones[b]["kind"],
                int(self.bones[b]["qidx"][0] - s) if len(self.bones[b]["qidx"]) else -1,
                len(self.bones[b]["qidx"]),
            )
            for b in self.order
        ]  # welded bones: offset -1, count 0

    # ---- pure conversions
    def quat_from_angles(self, bone, angles):
        e = self.bones[bone]
        if e["kind"] == "fixed":
            return np.array([1.0, 0, 0, 0])
        return quat_of(e["axes"], e["refs"], np.asarray(angles, float))

    def angles_from_quat(self, bone, q, init=None, fast=False):
        """(anatomical angles, projection error rad). fast=True: solve once from init only (for continuous sweeps; no other branch)."""
        e = self.bones[bone]
        q = np.asarray(q, float)
        if e["kind"] == "fixed":
            return np.zeros(0), qangle([1.0, 0, 0, 0], q / np.linalg.norm(q))
        if fast and init is not None:
            return solve_angles(
                e["axes"], e["refs"], q, [init], e["centers"], ranges=e["ranges"], prefer=init, alts=False
            )
        inits = [e["refs"]]
        if init is not None:
            inits.insert(0, init)
        cf = closed_form_init(e["axes"], e["refs"], q, e["axes"][1]) if len(e["axes"]) == 2 else None
        if cf is not None:
            inits.insert(0, cf)
        return solve_angles(e["axes"], e["refs"], q, inits, e["centers"], ranges=e["ranges"], prefer=init)

    # ---- reading and writing data
    def get_quat(self, bone):
        e = self.bones[bone]
        if e["kind"] == "fixed":
            return np.array([1.0, 0, 0, 0])
        return quat_of(e["axes"], e["refs"], self.data.qpos[e["qidx"]])

    def set_quat(self, bone, q, clip=False):
        """Write a parent->child rotation, projected onto the allowed degrees of freedom; returns the projection error (deg; with
        clip=True including the error from clamping into range)."""
        e = self.bones[bone]
        q = np.asarray(q, float)
        # welded: nothing written; returns how many degrees the requested rotation is from identity
        if e["kind"] == "fixed":
            return float(np.degrees(qangle([1.0, 0, 0, 0], q / np.linalg.norm(q))))
        x, err = self.angles_from_quat(bone, q, init=self.data.qpos[e["qidx"]].copy())
        if clip:
            x = np.clip(x, e["ranges"][:, 0], e["ranges"][:, 1])
            err = qangle(quat_of(e["axes"], e["refs"], x), q / np.linalg.norm(q))
        self.data.qpos[e["qidx"]] = x
        return float(np.degrees(err))

    def aim(self, bone, v0, t, clip=True, iters=40):
        """Turn this bone so that the child direction v0 (child body frame) points at t (parent body frame): per-axis least squares
        (axes that do not change the direction, such as forearm rotation, stay), clamped to range when clip=True. Returns the
        remaining direction error (deg). Does not call mj_kinematics."""
        e = self.bones[bone]
        v0, t = _unit(v0), _unit(t)
        if e["kind"] == "fixed":
            return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(v0, t)), np.dot(v0, t))))
        x = self.data.qpos[e["qidx"]].copy()
        for _ in range(iters):
            pre = np.array([1.0, 0, 0, 0])
            J = np.zeros((3, len(x)))
            for k, (a, r) in enumerate(zip(e["axes"], e["refs"])):
                J[:, k] = qrot(pre, a)  # direction of axis k in the parent frame (before its own rotation)
                pre = qmul(pre, qaxis(a, x[k] - r))
            d = qrot(pre, v0)
            J = np.cross(J.T, d).T  # dd/dx_k = axis x d
            dx = np.linalg.lstsq(J, t - d, rcond=1e-6)[0]
            x = x + dx
            if clip:
                x = np.clip(x, e["ranges"][:, 0], e["ranges"][:, 1])
            if np.linalg.norm(dx) < 1e-10:
                break
        self.data.qpos[e["qidx"]] = x
        d = qrot(quat_of(e["axes"], e["refs"], x), v0)
        return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(d, t)), np.dot(d, t))))

    def get_angles(self, bone):
        e = self.bones[bone]
        if e["kind"] == "fixed":
            return np.zeros(0)
        return self.data.qpos[e["qidx"]].copy()

    def set_angles(self, bone, angles):
        e = self.bones[bone]
        if e["kind"] == "fixed":
            return
        self.data.qpos[e["qidx"]] = np.asarray(angles, float)

    def reset(self):
        """All joints back to the rest pose (hinges get qpos0 = ref). The root stays."""
        for e in self.bones.values():
            if e["kind"] != "fixed":
                self.data.qpos[e["qidx"]] = self.model.qpos0[e["qidx"]]

    def set_springref(self, bone, angles=None, q=None):
        """Spring zero point: writes model.qpos_spring (anatomical angles)."""
        e = self.bones[bone]
        if e["kind"] == "fixed":
            return
        self.model.qpos_spring[e["qidx"]] = (
            np.asarray(angles, float) if q is None else self.angles_from_quat(bone, q)[0]
        )

    def tune_damping(self, bones=None, ratio=None):
        """Hinge damping c = 2*zeta*sqrt(k*M_ii) (M the diagonal of the current mass matrix, armature included); call after masses are
        assigned and mj_forward. Returns {joint name: c}."""
        import mujoco

        spec = load_spec()
        defs = bone_defs(self.h, spec) if self.h is not None else None
        dflt = spec.get("defaults", {}).get("damping_ratio", 0.7)
        out = {}
        M = np.zeros((self.model.nv, self.model.nv))
        mujoco.mj_fullM(self.model, self.data, M)  # MuJoCo 4's MjData has no qM; take the diagonal of the dense matrix
        for b in bones or self.hinge_bones():
            e = self.bones[b]
            for k, (j, d) in enumerate(zip(e["jids"], e["didx"])):
                z = ratio if ratio is not None else (defs[b][k].damping_ratio if defs is not None else dflt)
                if z is None:
                    continue
                Mii = M[d, d]
                k = max(self.model.jnt_stiffness[j], 0.0)
                c = spring_damping(2 * z * np.sqrt(k * Mii), k, float(self.model.opt.timestep))  # less the step's k·dt
                self.model.dof_damping[d] = c
                out[mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)] = float(c)
        return out

    def blend(self, qa, qb, t):
        """Transition between two whole-body qpos (the qslice part): root position linear, root orientation spherical, hinges linear;
        t eased in and out (as Human.blend)."""
        from .body_model import Human

        qa, qb = np.asarray(qa, float), np.asarray(qb, float)
        tt = t * t * (3 - 2 * t)
        out = Human.blend(qa[:7], qb[:7], t)
        for b, kind, off, n in self.layout():
            if n == 0:
                continue
            out = np.concatenate([out, (1 - tt) * qa[off : off + n] + tt * qb[off : off + n]])
        return out


# ---------------------------------------------------------------- the published openings (made by settling)
# One file per scene, one top-level key per posture (S01's: lying, semi, edge, armchair, wheelchair). It is the scene's data: the
# scene passes its file (the room poses the resident from it); remaking an opening rewrites that posture's key.


def opening_record(state, path):
    """The published opening of `state` (dict: state, joints_deg, spring_deg, root_qpos, support_qpos, anchor, checks, ...) read from
    the scene's openings file `path`; None when the file or the posture is not there."""
    import json

    if not state or not path or not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    if (
        isinstance(data.get("people"), dict) and "openings" in data["people"]
    ):  # a room's room_state.json: its people's records
        data = data["people"]["openings"]
    return data.get(state)


def apply_opening(human, state, path):
    """Put the resident into the settled opening pose of `state` (key `state` of the scene's openings file `path`: root pose, the anatomical angle of every hinge, the spring zero points). The joints in the record
    must be the hinges of the model; a missing record, a different joint set or a missing anchor body is an error. On success leaves
    human._opening = dict(state, spring={bone: zero (rad)}, file): dynamic.Body takes its spring zero points from it. A record may
    name the posture whose tone rules it uses ("posture": e.g. a room's toilet opening uses "edge"); _opening's state is then that
    posture, so that a Body made with that posture takes the file's zero points. Returns True."""
    rec = opening_record(state, path)
    if rec is None:
        raise FileNotFoundError(f"joints.apply_opening: no published opening for {state!r} ({path})")
    io = human.jio
    hinges = set(io.hinge_bones())
    if set(rec["joints_deg"]) != hinges:
        raise ValueError(
            f"joints.apply_opening: the opening of {state!r} and the model have different hinge sets "
            f"(file {len(rec['joints_deg'])}, model {len(hinges)})"
        )
    d = human.data
    root = np.asarray(rec["root_qpos"], float)
    anc = rec.get("anchor")
    # placed relative to an object (wheelchair: a robot may have pushed it elsewhere): root pose = the object's current pose composed with
    # the stored relative pose
    if anc:
        import mujoco

        bid = mujoco.mj_name2id(human.model, mujoco.mjtObj.mjOBJ_BODY, anc["body"])
        if bid < 0:
            raise ValueError(
                f"joints.apply_opening: the opening of {state!r} is placed relative to {anc['body']!r}, which is not in the model"
            )
        mujoco.mj_kinematics(human.model, d)
        from scipy.spatial.transform import Rotation as _R

        Ra0, pa0 = _R.from_quat(anc["quat"], scalar_first=True), np.asarray(anc["pos"], float)
        Ra1, pa1 = _R.from_quat(d.xquat[bid], scalar_first=True), d.xpos[bid].copy()
        Rr = _R.from_quat(root[3:7], scalar_first=True)
        root = np.r_[pa1 + (Ra1 * Ra0.inv()).apply(root[:3] - pa0), (Ra1 * Ra0.inv() * Rr).as_quat(scalar_first=True)]
    d.qpos[human.root_adr : human.root_adr + 7] = root
    spring = {}
    for bone, ax in rec["joints_deg"].items():
        names = io.dof_names(bone)
        d.qpos[io.qpos_idx(bone)] = np.radians([ax[n] for n in names])
        sp = rec.get("spring_deg", {}).get(bone, ax)
        spring[bone] = np.radians([sp[n] for n in names])
    # Where the supports settled under his weight: position-controlled joints such as the nursing bed's backrest section sink a
    # little below their commanded angle once he lies on them (the semi-reclined backrest sinks 16-19 mrad). The bed had already
    # sunk during settling and the opening file stores him against the sunken bed; a newly built scene starts the bed at its
    # commanded angle, and on release the bed sinks and he slides 7 mm. The file stores these joints' values "at the start of
    # settling -> settled": the settled value is applied only if the current value matches the start (same commanded angle); in
    # other cases (bed cranked to another angle) nothing changes.
    apply_support_qpos(human.model, d, rec.get("support_qpos") or {})
    human.mj.mj_kinematics(human.model, d)
    human._opening = dict(state=rec.get("posture", state), spring=spring, file=path)
    return True


def apply_support_qpos(m, d, sq, tol=2e-3, free_tol=0.01):
    """Apply the opening file's support_qpos ({joint name: [at the start of settling, settled]}) to the current model; returns
    {name: [current, set to]}.
    Single-DOF joints (bed backrest, leg sections, slide / hinge of the pillow mount): applied only if the current value lies in
    [start, settled] (tol of slack at both ends) - the whole-room apply_state first applies the object settle cache, whose values
    may lie in between (e.g. a backrest nobody lies on); outside that interval (the task cranked the bed elsewhere) nothing changes.
    Free joints (7 values, light supports such as the pillow when lying): applied only if the current position is within free_tol
    metres of the start or the settled value. Velocities are zeroed."""
    import mujoco as _mj

    out = {}
    for jn, (q_from, q_to) in (sq or {}).items():
        jid = _mj.mj_name2id(m, _mj.mjtObj.mjOBJ_JOINT, jn)
        if jid < 0:
            continue
        qa, da, t = m.jnt_qposadr[jid], m.jnt_dofadr[jid], int(m.jnt_type[jid])
        if t in (int(_mj.mjtJoint.mjJNT_HINGE), int(_mj.mjtJoint.mjJNT_SLIDE)) and np.ndim(q_from) == 0:
            cur = float(d.qpos[qa])
            if min(q_from, q_to) - tol <= cur <= max(q_from, q_to) + tol and abs(cur - q_to) > 1e-7:
                d.qpos[qa] = float(q_to)
                d.qvel[da] = 0.0
                out[jn] = [round(cur, 7), round(float(q_to), 7)]
        elif t == int(_mj.mjtJoint.mjJNT_FREE) and len(q_from) == 7:
            cur = d.qpos[qa : qa + 7].copy()
            if (
                min(np.linalg.norm(cur[:3] - np.asarray(q_from[:3])), np.linalg.norm(cur[:3] - np.asarray(q_to[:3])))
                <= free_tol
            ):
                d.qpos[qa : qa + 7] = np.asarray(q_to, float)
                d.qvel[da : da + 6] = 0.0
                out[jn] = [np.round(cur, 6).tolist(), list(q_to)]
    return out


def opening_if_at(io, state, path, tol_deg=0.5):
    """Fallback when dynamic.Body has no opening from its human: if state has an opening in the scene's file `path`
    whose single-axis joint set matches the model and every single-axis joint is now within tol_deg of the file's joints_deg
    (= the body sits in this opening), return the same dict(state, spring, file) that apply_opening leaves on human._opening;
    otherwise None.
    Without this fallback the spring zeros would be the current angles (losing the 2.5 deg hip preload sitting on the bed edge, the
    pelvis tilting 2.9 deg forward about the hips), and the per-posture offsets would be applied on top (semi-reclined neck
    -10 deg, head -7.5 deg, elbow -10 deg)."""
    rec = opening_record(state, path)
    if rec is None:
        return None
    if set(rec["joints_deg"]) != set(io.hinge_bones()):
        return None
    spring = {}
    for bone, ax in rec["joints_deg"].items():
        names = io.dof_names(bone)
        if np.max(np.abs(np.degrees(io.get_angles(bone)) - np.array([ax[n] for n in names]))) > tol_deg:
            return None
        sp = rec.get("spring_deg", {}).get(bone, ax)
        spring[bone] = np.radians([sp[n] for n in names])
    return dict(state=state, spring=spring, file=path, matched_without_human=True)


# ---------------------------------------------------------------- which joints keep their target zero point while settling (settle2, the opening checks)
UPRIGHT = ("spine05", "spine03", "spine01", "neck01", "head", "upperleg01.L", "upperleg01.R")
# Joints held by active tone whose zero point keeps the posture's target angle (bone name prefixes).
# Segments not supported (touching no support right now) keep their target zeros too. If every settling round reset their zeros
# to the current angles, each round would remove the preload that holds a hanging segment against gravity, and the upper body
# would sag forward round after round (a ratchet): barely visible in the small scene, but in the whole room the semi-reclined head
# drifts 22 mm in 10 s and the armchair 10 mm without converging.
#   armchair: the back does not reach the backrest cushion (spine03 settles 8.6 mm from it); trunk, head-neck and hips are held by
#     tone, the same set as sitting on the bed edge.
#   semi: only spine03 presses on the mattress; upper chest, neck and head hang (the pillow does not touch the head): spine01,
#     neck01 and head keep their targets. A set of only neck01 and head also passes in the small scene (head drifts 2.19 mm in
#     10 s), but in the whole room it is spine01 that creeps, so all three are held (head 0.42 mm).
# An alternative: decide by contact during settling, keeping the zero of a segment that has no support contact (normal force < 1 N).
ACTIVE_HOLD = {
    "edge": UPRIGHT,
    "armchair": ("spine05", "spine03", "spine01", "neck01", "head", "upperleg01"),
    "semi": ("spine01", "neck01", "head"),
    # the trunk too (when the back leaves the backrest while being pushed out of the door, resetting its zero each round leans it
    # forward until the upper body tips 11 cm; same cause as semi and armchair)
    "wheelchair": ("spine05", "spine03", "spine01", "neck01", "head"),
}


def rezero_names(body, state):
    """Which joints have their spring zero reset to the settled angle (= the parts held up by a support). Those in ACTIVE_HOLD keep
    the posture's target angles."""
    hold = ACTIVE_HOLD.get(state, ())
    return [n for n in body.joint_names() if not any(n == h or n.startswith(h + ".") for h in hold)]
