"""Physics rule switches: rules that come from tables instead of hand-written values, each behind a switch that
is OFF by default and bit-identical when off (proved on S01 and the home: every compiled model array and a 150-step trajectory hash).

Switches, per room: the "physics_rules" entry of benchmark/<room>/data/room_state.json (room_rules); the room's build and the home's
room assembly turn them on while that room's scene is made (scoped) and mark the scene (tag_scene) so scene_spec applies the
spec-level ones to that room's own elements only. set_switches() turns them on process-wide (tests, A/B tools). No option comes
from the environment (tests/system/test_layering.py):
  eq        every standard-form equality gets the one convention solref "0.004 1" / solimp "0.99 0.999 0.001 0.5 2" (hanging welds at
            MuJoCo's default 0.02 s sagged; two cables at 0.002 s were below two timesteps)
  condim    colliding geoms of movable bodies at condim 3 get 4 (condim 3 lets a point-contact grip swing 151 deg; movable
            objects already default to 4, this catches room-code bodies and descriptions that wrote 3). Priority >= 1 geoms (the
            resident's capsules, wheels, glides) and flex are left alone
  armature  a jointed part's armature is at least the I_MIN floor even where its description wrote a smaller armature (15 joints in
            the home had 0 on parts under 5 g)
  mu        sliding friction corrections: rubber 0.8, leather 0.4,
            plastic_soft 0.3, skin 0.7 (15 of 32 sourced material pairs were more than 3 deg off; 0 with these)
  roles     role rules sized to real hand forces: drawer start 5 N + 0.4 N per kg (5-12 N
            band; also recomputed for joints whose rule values are stored in the description), cabinet door 0.3 N m, room door hinge 0.5 N m, appliance knob 0.06 N m, rocker 0.045 N m (2-4 N at a 15 mm tip),
            pedal 1.5 N m at full travel. Only joints whose dynamics come from the rule change; hand-written joints change in the room
            pilots
"""
import contextlib
import json
import os
import re

ALL = ("eq", "condim", "armature", "mu", "roles")
_ON = set()
COUNTS = {}                                 # what apply_spec changed in this process (diagnostics; summed over specs)


def set_switches(names):
    """Set the switches in-process (tests, A/B tools). names: iterable of switch names, or "all"."""
    global _ON
    _ON = _names(names)


def _names(names):
    s = set(ALL) if names == "all" else set(names or ())
    bad = s - set(ALL)
    if bad:
        raise ValueError(f"rule switches: unknown {sorted(bad)}; known {ALL}")
    return s


def room_rules(room):
    """The switches a room has turned on for itself: the "physics_rules" entry of benchmark/<room>/data/room_state.json (a list of
    switch names, or "all"); empty when the file or the entry is missing. Per room, so a room's pilot changes nothing elsewhere."""
    from roboaide import paths
    f = os.path.join(paths.ROOT, "benchmark", room, "data", "room_state.json")
    try:
        v = json.load(open(f, encoding="utf-8")).get("physics_rules") or []
    except (OSError, ValueError, AttributeError):
        return []
    return sorted(_names(v))


@contextlib.contextmanager
def scoped(names):
    """The switches `names` are on (and only they) while a room's scene is made: the material-level rules (mu, roles, armature) act
    when its bodies are written. The previous state comes back afterwards."""
    global _ON
    old = _ON
    _ON = _names(names)
    try:
        yield
    finally:
        _ON = old


def scene_names(world):
    """Every body, joint and geom name of a scene's world XML (the elements a room's spec-level rules may touch)."""
    world = world if isinstance(world, str) else "".join(world)
    return sorted(set(re.findall(r'<(?:body|joint|freejoint|geom)\b[^>]*?\sname="([^"]+)"', world)))


def tag_scene(scene, rules):
    """Mark a room's scene dict with its rules and the names they apply to (read by roboaide.physics.model.scene_spec)."""
    if rules and scene is not None:
        scene["physics_rules"] = list(rules)
        scene["physics_rules_names"] = scene_names(scene.get("world", ""))
    return scene


def room_build(room):
    """Decorator for a room's build(): the room's switches (room_rules) are on while it builds, and the scene it returns is tagged
    (tag_scene: the dict itself when it has "world", else its "scene" entry). A room without "physics_rules" builds as before."""
    import functools

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **k):
            rules = room_rules(room)
            if not rules:
                return fn(*a, **k)
            with scoped(rules):
                out = fn(*a, **k)
            if isinstance(out, dict):
                sc = out if "world" in out else out.get("scene")
                if isinstance(sc, dict):
                    tag_scene(sc, rules)
            return out
        return wrapper
    return deco


def on(name):
    return name in _ON


def any_on():
    return bool(_ON)


EQ_SOLREF = (0.004, 1.0)
EQ_SOLIMP = (0.99, 0.999, 0.001, 0.5, 2.0)
MU = dict(rubber=0.80, leather=0.40, plastic_soft=0.30, skin=0.70)
ROLES = {                                   # overrides of materials.ROLES entries (only the keys given)
    "drawer":       dict(f0=5.0, fI=0.4),           # 5 N + 0.4 N/kg: every drawer starts inside 5-12 N (the drawer band)
    "cabinet_door": dict(f0=0.3),
    "door":         dict(f0=0.5),
    "knob":         dict(f0=0.06),
    "rocker":       dict(f0=0.045),
    "pedal":        dict(torque=1.5),
}


def apply_spec(spec, names=None):
    """Spec-level switches (eq, condim), applied to a parsed room spec before it is compiled (roboaide/physics/model.scene_spec).
    names: only equalities naming one of these bodies or joints and only geoms of these bodies (a room's own elements inside a spec
    that also holds the shell or the residents); None: the whole spec. Returns dict of counts. Does nothing (and touches nothing) when
    no spec-level switch is on."""
    out = {}
    keep = set(names) if names is not None else None
    if on("eq"):
        n = 0
        for e in spec.equalities:
            if keep is not None and e.name1 not in keep and e.name2 not in keep:
                continue
            sr = [float(x) for x in e.solref]
            if sr[0] > 0 and (abs(sr[0] - EQ_SOLREF[0]) > 1e-12 or abs(sr[1] - EQ_SOLREF[1]) > 1e-12):
                e.solref = list(EQ_SOLREF)
                e.solimp = list(EQ_SOLIMP)
                n += 1
        out["eq"] = n
        COUNTS["eq"] = COUNTS.get("eq", 0) + n
    if on("condim"):
        moving = {}

        def is_moving(b):
            # keyed by name: the spec's Python wrappers are made anew on each access, so id() of one can be reused by another
            k = b.name
            if k and k in moving:
                return moving[k]
            p = b.parent
            v = bool(len(b.joints)) or (p is not None and p.name != "world" and is_moving(p))
            if k:
                moving[k] = v
            return v
        n = 0
        from roboaide.physics.drag import _spec_geoms  # MjSpec.geoms is quadratic; the order does not matter here
        for g in _spec_geoms(spec):
            if keep is not None and (g.parent is None or g.parent.name not in keep):
                continue
            if int(g.condim) == 3 and (g.contype or g.conaffinity) and int(g.priority) < 1 and g.parent is not None and is_moving(g.parent):
                g.condim = 4
                n += 1
        out["condim"] = n
        COUNTS["condim"] = COUNTS.get("condim", 0) + n
    return out
