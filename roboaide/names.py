"""Names in a compiled model: resolve a name to its id, or fail with the nearest names the model has.

resolve(model, "joint", "door_hinge") -> id. A missing name raises UnknownName (a KeyError) that lists up to five similar names, so a
typo in a binding table or a scene file is found at build time, not as a silent -1 later. prefix= is prepended to the name (an
instance's prefix: resolve(m, "body", "lid", prefix="kettle_")).
"""

import difflib

import mujoco

from roboaide import room_view

# kind -> (MuJoCo object type, model size field): the kinds a name can be resolved as
KINDS = [
    ("body", mujoco.mjtObj.mjOBJ_BODY, "nbody"),
    ("joint", mujoco.mjtObj.mjOBJ_JOINT, "njnt"),
    ("geom", mujoco.mjtObj.mjOBJ_GEOM, "ngeom"),
    ("site", mujoco.mjtObj.mjOBJ_SITE, "nsite"),
    ("actuator", mujoco.mjtObj.mjOBJ_ACTUATOR, "nu"),
    ("equality", mujoco.mjtObj.mjOBJ_EQUALITY, "neq"),
    ("camera", mujoco.mjtObj.mjOBJ_CAMERA, "ncam"),
    ("tendon", mujoco.mjtObj.mjOBJ_TENDON, "ntendon"),
]


class UnknownName(KeyError):
    """A name the model does not have. str() is the message (KeyError's repr quoting is not used)."""

    def __str__(self):
        return str(self.args[0]) if self.args else ""


def _kind(kind):
    for kind_name, object_type, size_field in KINDS:
        if kind_name == kind:
            return object_type, size_field
    raise ValueError(f"no name kind {kind!r}; kinds: {[kind_name for kind_name, _, _ in KINDS]}")


def has(model, kind, name, prefix=""):
    """Whether the model has a kind object named prefix + name (for parts a scene or an asset may leave out)."""
    return room_view.name2id(model, _kind(kind)[0], prefix + name) >= 0


def resolve(model, kind, name, prefix=""):
    """The id of the model's kind object named prefix + name; UnknownName (with similar names) when there is none."""
    object_type, size_field = _kind(kind)
    full_name = prefix + name if isinstance(name, str) else name
    object_id = room_view.name2id(model, object_type, full_name) if isinstance(full_name, str) else -1
    if object_id >= 0:
        return object_id

    count = int(getattr(model, size_field))
    names = [room_view.id2name(model, object_type, index) or "" for index in range(count)]
    similar = difflib.get_close_matches(str(full_name), names, 5, 0.5)
    hint = f"; similar names: {similar}" if similar else f" (the model has {count} {kind}s)"
    raise UnknownName(f"the model has no {kind} {full_name!r}{hint}")
