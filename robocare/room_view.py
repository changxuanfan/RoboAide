"""Explicit room-local lookups on a compiled MuJoCo model.

A view translates names, keeping the original IDs, arrays and model ownership.
Binding code can use the same functions with a standalone model. Native MuJoCo
entry points see only the real model and data.
"""

from typing import Any

import mujoco

O = mujoco.mjtObj
SHARED_ASSETS = (
    O.mjOBJ_MESH,
    O.mjOBJ_MATERIAL,
    O.mjOBJ_TEXTURE,
)  # deduplicated in the home spec: may keep their plain names
ACCESSORS = dict(
    body=O.mjOBJ_BODY,
    joint=O.mjOBJ_JOINT,
    jnt=O.mjOBJ_JOINT,
    geom=O.mjOBJ_GEOM,
    site=O.mjOBJ_SITE,
    camera=O.mjOBJ_CAMERA,
    cam=O.mjOBJ_CAMERA,
    light=O.mjOBJ_LIGHT,
    actuator=O.mjOBJ_ACTUATOR,
    equality=O.mjOBJ_EQUALITY,
    eq=O.mjOBJ_EQUALITY,
    tendon=O.mjOBJ_TENDON,
    ten=O.mjOBJ_TENDON,
    sensor=O.mjOBJ_SENSOR,
    mesh=O.mjOBJ_MESH,
    material=O.mjOBJ_MATERIAL,
    mat=O.mjOBJ_MATERIAL,
    texture=O.mjOBJ_TEXTURE,
    tex=O.mjOBJ_TEXTURE,
    pair=O.mjOBJ_PAIR,
    exclude=O.mjOBJ_EXCLUDE,
    numeric=O.mjOBJ_NUMERIC,
    text=O.mjOBJ_TEXT,
    key=O.mjOBJ_KEY,
    keyframe=O.mjOBJ_KEY,
)
HIDDEN = "\x00"  # the name another room's element shows through a RoomView (matches nothing)


class _Named:
    """A model accessor (model.joint(i)) whose .name is the room-local name."""

    def __init__(self, acc, name):
        self._acc, self.name = acc, name

    def __getattr__(self, k: str) -> Any:
        return getattr(self._acc, k)


class RoomView:
    """The home model as one room sees it: names without the room's prefix, other rooms' elements hidden. Arrays and sizes are the home
    model's (ids are the home ids, so the bindings' ids and data match)."""

    _p: str
    _s: tuple[str, ...]
    binding_names: set[str]
    mesh_ids: list[int] | None

    def __init__(self, model, prefix, shared=()):
        object.__setattr__(self, "binding_names", set())
        object.__setattr__(self, "mesh_ids", None)
        object.__setattr__(self, "_m", model)
        object.__setattr__(self, "_p", prefix)
        object.__setattr__(self, "_s", tuple(shared))

    def __getattr__(self, k: str) -> Any:
        v = getattr(self._m, k)
        if k in ACCESSORS:
            return self._accessor(v, ACCESSORS[k])
        return v

    def __setattr__(self, k, v):
        setattr(self._m, k, v)

    @property
    def prefix(self):
        return self._p

    def data_view(self, data):
        return DataView(data, self._p, self._s)

    def local(self, name, obj=None):
        p = self._p
        if name and name.startswith(p):
            return name[len(p) :]
        return name if obj in SHARED_ASSETS or _is_shared(name, self._s) else HIDDEN + (name or "")

    def _accessor(self, fn, obj):
        def get(key):
            if isinstance(key, str):
                i = name2id(self, obj, key)
                if i < 0:
                    raise KeyError(f"Invalid name '{key}'")
                key = i
            a = fn(key)
            return _Named(a, self.local(a.name, obj))

        return get


class DataView:
    """The home MjData as one room sees it (names translated as in RoomView; the arrays are the home data's)."""

    def __init__(self, data, prefix, shared=()):
        object.__setattr__(self, "_d", data)
        object.__setattr__(self, "_p", prefix)
        object.__setattr__(self, "_s", tuple(shared))

    def __getattr__(self, k: str) -> Any:
        v = getattr(self._d, k)
        if k in ACCESSORS:
            obj, p, sh = ACCESSORS[k], self._p, self._s

            def get(key, v=v, obj=obj):
                if isinstance(key, str):
                    try:
                        return v(p + key)
                    except KeyError:
                        if not _is_shared(key, sh):
                            raise
                return v(key)

            return get
        return v

    def __setattr__(self, k, v):
        setattr(self._d, k, v)


def _unwrap(x):
    if isinstance(x, RoomView):
        return x._m
    return x._d if isinstance(x, DataView) else x


def _is_shared(name, shared):
    """A home-shell fixture of one of the room's own openings (instance shell_<opening id>, unprefixed in the home model)."""
    return bool(name) and any(name == s or name.startswith(s + "_") for s in shared)


def name2id(m, obj, name):
    if not isinstance(m, RoomView):
        return mujoco.mj_name2id(m, obj, name)
    i = mujoco.mj_name2id(m._m, obj, m._p + name)
    if i < 0 and (obj in SHARED_ASSETS or _is_shared(name, m._s)):
        i = mujoco.mj_name2id(m._m, obj, name)
    return i


def id2name(m, obj, i):
    if not isinstance(m, RoomView):
        return mujoco.mj_id2name(m, obj, i)
    n = mujoco.mj_id2name(m._m, obj, i)
    if n is None:
        return None
    return m.local(n, obj)


def make_data(model):
    data = mujoco.MjData(_unwrap(model))
    if isinstance(model, RoomView):
        return model.data_view(data)
    return data


def forward(model, data):
    """Run forward dynamics on the owning model, including when called from a room opening."""
    mujoco.mj_forward(_unwrap(model), _unwrap(data))


def kinematics(model, data):
    mujoco.mj_kinematics(_unwrap(model), _unwrap(data))


def index_rooms(model, rooms):
    """Index prefixed names and visible mesh IDs in model order, once per build.

    The shared shell is unprefixed. Its fixtures can belong to multiple rooms.
    Only prefixed names belong in binding_names for the later prefix rewrite.
    """
    views = {room: RoomView(model, room + "/", shared) for room, shared in rooms.items()}
    if not views:
        return views
    by_room: dict[str, list[int]] = {room: [] for room in views}
    meshes = (model.geom_dataid >= 0) & (model.geom_type == int(mujoco.mjtGeom.mjGEOM_MESH))
    sizes = {
        O.mjOBJ_BODY: model.nbody,
        O.mjOBJ_JOINT: model.njnt,
        O.mjOBJ_GEOM: model.ngeom,
        O.mjOBJ_SITE: model.nsite,
        O.mjOBJ_CAMERA: model.ncam,
        O.mjOBJ_LIGHT: model.nlight,
        O.mjOBJ_ACTUATOR: model.nu,
        O.mjOBJ_EQUALITY: model.neq,
        O.mjOBJ_TENDON: model.ntendon,
        O.mjOBJ_SENSOR: model.nsensor,
        O.mjOBJ_MESH: model.nmesh,
        O.mjOBJ_MATERIAL: model.nmat,
        O.mjOBJ_TEXTURE: model.ntex,
        O.mjOBJ_PAIR: model.npair,
        O.mjOBJ_EXCLUDE: model.nexclude,
        O.mjOBJ_NUMERIC: model.nnumeric,
        O.mjOBJ_TEXT: model.ntext,
        O.mjOBJ_KEY: model.nkey,
    }
    for obj, size in sizes.items():
        for i in range(size):
            name = mujoco.mj_id2name(model, obj, i)
            if not name:
                continue
            room, slash, local = name.partition("/")
            if slash:
                view = views.get(room)
                if view is not None:
                    view.binding_names.add(local)
                    if obj == O.mjOBJ_GEOM and meshes[i]:
                        by_room[room].append(i)
            elif obj == O.mjOBJ_GEOM and meshes[i]:
                for room, view in views.items():
                    if _is_shared(name, view._s):
                        by_room[room].append(i)
    for room, ids in by_room.items():
        object.__setattr__(views[room], "mesh_ids", ids)
    return views
