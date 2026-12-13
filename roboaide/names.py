"""Names in a compiled model: resolve a name to its id, or fail with the nearest names the model has.

resolve(model, "joint", "door_hinge") -> id. A missing name raises UnknownName (a KeyError) that lists up to five similar names, so a
typo in a binding table or a scene file is found at build time, not as a silent -1 later. prefix= is prepended to the name (an
instance's prefix: resolve(m, "body", "lid", prefix="kettle_")).
"""
import difflib

import mujoco

# kind -> (MuJoCo object type, model size field): the kinds a name can be resolved as
KINDS = [("body", mujoco.mjtObj.mjOBJ_BODY, "nbody"), ("joint", mujoco.mjtObj.mjOBJ_JOINT, "njnt"),
         ("geom", mujoco.mjtObj.mjOBJ_GEOM, "ngeom"), ("site", mujoco.mjtObj.mjOBJ_SITE, "nsite"),
         ("actuator", mujoco.mjtObj.mjOBJ_ACTUATOR, "nu"), ("equality", mujoco.mjtObj.mjOBJ_EQUALITY, "neq"),
         ("camera", mujoco.mjtObj.mjOBJ_CAMERA, "ncam"), ("tendon", mujoco.mjtObj.mjOBJ_TENDON, "ntendon")]


class UnknownName(KeyError):
    """A name the model does not have. str() is the message (KeyError's repr quoting is not used)."""

    def __str__(self):
        return str(self.args[0]) if self.args else ""


def _kind(kind):
    for k, obj, size in KINDS:
        if k == kind:
            return obj, size
    raise ValueError(f"no name kind {kind!r}; kinds: {[k for k, _, _ in KINDS]}")


def has(model, kind, name, prefix=""):
    """Whether the model has a kind object named prefix + name (for parts a scene or an asset may leave out)."""
    return mujoco.mj_name2id(model, _kind(kind)[0], prefix + name) >= 0


def resolve(model, kind, name, prefix=""):
    """The id of the model's kind object named prefix + name; UnknownName (with similar names) when there is none."""
    obj, size = _kind(kind)
    full = prefix + name if isinstance(name, str) else name
    i = mujoco.mj_name2id(model, obj, full) if isinstance(full, str) else -1
    if i < 0:
        n = int(getattr(model, size))
        near = difflib.get_close_matches(str(full), [mujoco.mj_id2name(model, obj, j) or "" for j in range(n)], 5, 0.5)
        raise UnknownName(f"the model has no {kind} {full!r}" + (f"; similar names: {near}" if near else f" (the model has {n} {kind}s)"))
    return i
