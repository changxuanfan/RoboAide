"""Saving and restoring the private state of a component (a robot driver, the resident's body) without code written per component.

A checkpoint must hold everything that decides how the simulation goes on. The engine's own state is easy (positions, velocities,
actuator states). The rest lives in Python objects: a driver's targets and controller memory, a walking policy's history, timers.
Listing those variables by hand is how state gets forgotten, so nothing is listed:

    save(obj, own)      pickles every attribute of `obj` and of every object it reaches whose class belongs to one of the `own`
                        packages. What cannot or must not be saved is left out and remembered only as a placeholder: the engine's
                        model and data, arrays that are views into the engine's memory, loaded policy networks, functions,
                        modules, locks, and objects of other packages (the scene, the backend: they are not this component's state).
    graft(obj, blob)    writes the saved attributes over a freshly built `obj`, keeping the fresh object wherever a placeholder was
                        saved. The fresh component therefore keeps its own handles and gets back all its private state. Objects,
                        dicts, lists, sets, deques and arrays of the fresh component are updated IN PLACE: code that holds one of
                        them directly (a closure made when the component was built) must see the restored content.

Large constant tables (meshes, skinning weights: tens of megabytes in the resident's body) are not copied into every checkpoint:
`baseline(obj, own)` fingerprints the large arrays once, when the episode begins, and save() writes a placeholder for each one whose
content is still the same. An array that did change is saved in full, so nothing depends on anyone declaring what is constant.

A new robot or a new kind of body needs no code here. To verify a new robot, restore into a freshly built room and compare
its subsequent state and Motion with the uninterrupted run.
"""

import collections
import io
import pickle
import types
import zlib

import numpy as np

_PLAIN_MODULES = (
    "builtins",
    "collections",
    "numpy",
    "enum",
    "dataclasses",
    "fractions",
    "decimal",
    "datetime",
    "pathlib",
)
# RM dispatch plans point into the live model and are rebuilt by the scene.
_NEVER = (
    "robocare.physics._accelerated",
    "onnxruntime",
    "mujoco",
    "threading",
    "_thread",
    "concurrent",
    "multiprocessing",
    "socket",
    "subprocess",
    "torch",
    "warp",
)


class Placeholder:
    """Stands in a saved state for something that was not saved."""

    def __init__(self, kind):
        self.kind = kind


def _array_root(a):
    while isinstance(a, np.ndarray) and a.base is not None:
        a = a.base
    return a


def _left_out(o, own):
    """Why `o` is not saved (a short label), or None when it is."""
    if isinstance(o, (types.MethodType, types.ModuleType, types.GeneratorType, types.CoroutineType, io.IOBase)):
        return type(o).__name__
    if isinstance(o, types.FunctionType) and "<" in getattr(o, "__qualname__", "<"):
        return "local_function"  # lambdas and closures; named functions pickle by name
    if (
        isinstance(o, types.BuiltinFunctionType)
        and getattr(o, "__self__", None) is not None
        and not isinstance(o.__self__, types.ModuleType)
    ):
        return "bound_builtin"
    if isinstance(o, np.ndarray):
        return None if isinstance(_array_root(o), np.ndarray) else "engine_view"
    mod = type(o).__module__ or ""
    if mod == "robocare.physics._accelerated" and type(o).__name__ == "Plan":
        # A zero-settle opening has no plan yet. Rebind native pointers lazily.
        return "dispatch_plan"
    if mod.startswith(_NEVER):
        return mod.split(".")[0]
    if (
        hasattr(o, "__dict__")
        and not isinstance(o, type)
        and not mod.startswith(_PLAIN_MODULES)
        and not mod.startswith(tuple(own))
    ):
        return "foreign:" + mod
    return None


_ALWAYS_SAVED = frozenset((int, float, str, bool, type(None), bytes, list, tuple, dict, set, frozenset, complex))
LARGE = 4096  # bytes: arrays at least this big are fingerprinted by baseline()


def _crc(a):
    return zlib.crc32(np.ascontiguousarray(a).view(np.uint8).reshape(-1)) if a.dtype != object else None


class _Saver(pickle.Pickler):
    def __init__(self, f, own, base=None, collect=None):
        super().__init__(f, protocol=5)
        self.own, self.left_out, self.base, self.collect = own, {}, base or {}, collect

    def reducer_override(self, o):
        # Pickle invokes this after memoization and handles the many ordinary
        # scalar values in C. Each shared array needs at most one fingerprint.
        if type(o) in _ALWAYS_SAVED:
            return NotImplemented
        why = _left_out(o, self.own)
        if why is None and isinstance(o, np.ndarray) and o.nbytes >= LARGE and o.dtype != object:
            if self.collect is not None:
                self.collect[id(o)] = (o, _crc(o))  # the array itself is kept, so its id stays its own
                why = "unchanged"
            else:
                known = self.base.get(id(o))
                if known is not None and known[0] is o and known[1] == _crc(o):
                    why = "unchanged"
        if why:
            self.left_out[why] = self.left_out.get(why, 0) + 1
            return _restore_placeholder, (why,)
        return NotImplemented


def _restore_placeholder(kind):
    return None if kind == "dispatch_plan" else Placeholder(kind)


class _Loader(pickle.Unpickler):
    def persistent_load(self, kind):
        return _restore_placeholder(kind)


def baseline(obj, own):
    """Fingerprints of the large arrays of `obj` as they are now. Pass the result to save() and they are written only if changed."""
    found = {}
    _Saver(io.BytesIO(), tuple(own), collect=found).dump(obj.__dict__)
    return found


def save(obj, own, base=None):
    """The private state of `obj` as bytes. `own`: the package prefixes whose objects belong to the component (the attributes of
    `obj` itself are always saved). `base`: a baseline() of the same object."""
    f = io.BytesIO()
    _Saver(f, tuple(own), base).dump(obj.__dict__)
    return f.getvalue()


def left_out(obj, own, base=None):
    """{label: count} of what save() leaves out of `obj` (diagnostics)."""
    s = _Saver(io.BytesIO(), tuple(own), base)
    s.dump(obj.__dict__)
    return s.left_out


class RestoreError(RuntimeError):
    """A saved state refers to something that was not saved and has no counterpart in the freshly built object."""


def _is_object(v):
    return hasattr(v, "__dict__") and not isinstance(v, (np.ndarray, type, types.FunctionType, types.ModuleType))


def _merge(cur, saved, memo, path, missing):
    """The value to put where `cur` (from the freshly built object, or None) is, given `saved`. Containers and objects of the fresh
    graph are updated in place, so every other reference to them sees the restored state; a placeholder keeps the fresh value."""
    if isinstance(saved, Placeholder):
        if cur is None and saved.kind != "NoneType":
            missing.append(f"{path} ({saved.kind})")
        return cur
    key = id(saved)
    if key in memo:
        return memo[key]
    if _is_object(saved):
        if cur is not None and type(cur) is type(saved):
            memo[key] = cur
            _merge_dict(cur.__dict__, saved.__dict__, memo, path, missing)
            return cur
        memo[key] = saved  # no fresh counterpart: the saved object itself, its parts merged against nothing
        _merge_dict(saved.__dict__, dict(saved.__dict__), memo, path, missing, fresh=False)
        return saved
    if isinstance(saved, dict):
        target = cur if type(cur) is type(saved) else saved
        memo[key] = target
        _merge_dict(target, dict(saved), memo, path, missing, fresh=target is cur)
        return target
    if isinstance(saved, list):
        fresh = cur if isinstance(cur, list) else []
        items = [
            _merge(fresh[i] if i < len(fresh) else None, v, memo, f"{path}[{i}]", missing) for i, v in enumerate(saved)
        ]
        target = cur if type(cur) is type(saved) else saved
        memo[key] = target
        target[:] = items
        return target
    if isinstance(saved, tuple):
        fresh = cur if isinstance(cur, tuple) else ()
        items = [
            _merge(fresh[i] if i < len(fresh) else None, v, memo, f"{path}[{i}]", missing) for i, v in enumerate(saved)
        ]
        out = type(saved)(*items) if hasattr(saved, "_fields") else type(saved)(items)
        memo[key] = out
        return out
    if isinstance(saved, np.ndarray):
        if isinstance(cur, np.ndarray) and cur.shape == saved.shape:
            if not isinstance(_array_root(cur), np.ndarray):
                return cur  # a live engine view is restored by the engine
            if cur.dtype == saved.dtype and cur.flags.writeable:
                np.copyto(cur, saved)
                return cur
        # Protocol 5 can load a lazily created array over a memoryview.
        # Give it owned storage or the next save will classify it as an
        # engine view, with no counterpart when a second restart occurs.
        if not isinstance(_array_root(saved), np.ndarray):
            array = saved.copy(order="K")
            array.setflags(write=saved.flags.writeable)
            memo[key] = array
            return array
        return saved
    if isinstance(saved, set) and type(cur) is type(
        saved
    ):  # in place for the same reason (a writer closure that adds to this very set)
        cur.clear()
        cur.update(saved)
        return cur
    if isinstance(saved, collections.deque) and type(cur) is type(saved) and cur.maxlen == saved.maxlen:
        cur.clear()
        cur.extend(saved)
        return cur
    return saved


def _merge_dict(target, saved, memo, path, missing, fresh=True):
    """Make dict `target` hold the saved items (merged with what it holds now); keys the saved state does not have are removed."""
    old = dict(target) if fresh else {}
    items = {
        k: _merge(old.get(k), v, memo, f"{path}.{k}" if isinstance(k, str) else f"{path}[{k!r}]", missing)
        for k, v in saved.items()
    }
    for k in [k for k in target if k not in items]:
        del target[k]
    for k, v in items.items():
        if isinstance(v, Placeholder):
            continue
        target[k] = v


def graft(obj, blob):
    """Write a state saved by save() over a freshly built `obj`. Raises RestoreError when the state needs something that was left
    out of it and that the fresh object does not have either."""
    missing = []
    _merge_dict(obj.__dict__, _Loader(io.BytesIO(blob)).load(), {}, type(obj).__name__, missing)
    if missing:
        raise RestoreError(
            "cannot restore, not saved and not rebuilt: "
            + "; ".join(missing[:12])
            + (f" ... {len(missing)} in all" if len(missing) > 12 else "")
        )
