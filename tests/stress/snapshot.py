"""An exact restore point of a room (every drops round starts from the same clean state).

    snap = Snapshot(model, data, hooks=[backend])     # once, after the build
    ...                                               # anything: steps, poses written, behaviours running
    snap.restore()                                    # the room is again exactly as it was

What it keeps (the mjSTATE_FULLPHYSICS state alone was not enough: rounds of a drops run depended on the rounds before them):
  - the whole MjData (mj_copyData): state, warm start, user inputs (ctrl, qfrc / xfrc_applied), MuJoCo's sleep / island arrays,
    warnings and every derived quantity;
  - MjOption and the small mutable model arrays (body / geom / dof / joint / actuator / equality / tendon / site fields that
    behaviours change, e.g. masses from amounts of liquid; not mesh, texture, height-field, skin or flex vertex data);
  - the physics modules' own history (step.capture_state: friction-cap averages, speculative-contact record, registered extras such
    as restitution, active region, resident contact age) and speed._WATCH (the last ctrl of watched actuators);
  - the numpy and Python global random states;
  - hooks: per-adapter Python state, any object with capture() / restore(st) or capture_state() / restore_state(st) (a room's
    MujocoBackend: its own complete checkpoint of the behaviour layer, resident, robot and private state).
Hooks are captured first and restored first; the engine part is restored last, so the engine ends bit for bit as captured.
"""
import copy
import random

import mujoco
import numpy as np

SKIP_PREFIX = ("mesh_", "tex_", "hfield_", "skin_", "flex_", "name_", "names", "paths", "text_", "tuple_", "key_", "plugin_attr",
               "bvh_", "oct_", "B_", "M_", "D_", "mapM2", "mapD2", "qLD_", "buffer")
KEEP_PREFIX = ("body_", "geom_", "dof_", "jnt_", "actuator_", "eq_", "tendon_", "site_", "pair_", "light_", "mat_", "cam_", "qpos0",
               "qpos_spring")
MAX_BYTES = 64 << 20


def _model_arrays(m):
    out = {}
    for k in dir(m):
        if k.startswith("_") or k.startswith(SKIP_PREFIX) or not k.startswith(KEEP_PREFIX):
            continue
        v = getattr(m, k, None)
        if isinstance(v, np.ndarray) and v.nbytes <= MAX_BYTES and v.flags.writeable:
            out[k] = v.copy()
    return out


def _opt(m):
    out = {}
    for k in dir(m.opt):
        if k.startswith("_"):
            continue
        v = getattr(m.opt, k)
        if callable(v):
            continue
        out[k] = v.copy() if isinstance(v, np.ndarray) else v
    return out


def _hook_capture(h):
    if hasattr(h, "capture") and hasattr(h, "restore"):
        return h.capture()
    return h.capture_state()


def _hook_restore(h, st):
    if hasattr(h, "capture") and hasattr(h, "restore"):
        h.restore(copy.deepcopy(st))
    else:
        h.restore_state(copy.deepcopy(st))


class Snapshot:
    def __init__(self, model, data, hooks=()):
        from roboaide.physics import speed, step
        self.m, self.d = model, data
        self.hooks = [h for h in hooks if h is not None]
        self.hook_states = [_hook_capture(h) for h in self.hooks]
        self.arrays = _model_arrays(model)
        self.opt = _opt(model)
        self.d0 = mujoco.MjData(model)
        mujoco.mj_copyData(self.d0, model, data)
        self.physics = step.capture_state(data)
        w = speed._WATCH.get(id(model))
        self.watch = copy.deepcopy(w)
        self.np_rng, self.py_rng = np.random.get_state(), random.getstate()

    def restore(self):
        from roboaide.physics import speed, step
        m, d = self.m, self.d
        for h, st in zip(self.hooks, self.hook_states):
            _hook_restore(h, st)
        for k, v in self.arrays.items():
            getattr(m, k)[...] = v
        for k, v in self.opt.items():
            cur = getattr(m.opt, k)
            if isinstance(cur, np.ndarray):
                cur[...] = v
            else:
                setattr(m.opt, k, v)
        mujoco.mj_copyData(d, m, self.d0)
        step.restore_state(d, copy.deepcopy(self.physics))
        if self.watch is None:
            speed._WATCH.pop(id(m), None)
        else:
            speed._WATCH[id(m)] = copy.deepcopy(self.watch)
        np.random.set_state(self.np_rng)
        random.setstate(self.py_rng)
