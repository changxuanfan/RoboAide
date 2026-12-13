"""A whole room's checkpoint round trip: the room restored from a checkpoint goes on exactly as the room that was never stopped.

    .venv/bin/python tests/unit/physics/test_room_snapshot.py <room>      # s01 .. s06, or home

Behaviour-level checks did not catch state kept outside the checkpoint (the drag medium switch in model.opt.density; the sleep
countdown in data.tree_asleep), so this runs the whole room: build, sleeping on, 2 s of steps (the free objects tossed up 0.1 s
before the end, so that things move at the checkpoint), checkpoint, 3 s (run A); restore, the same 3 s (run B). Required, bit for bit:
  - qpos, qvel, act and time after every step of B equal A's;
  - at the end, the behaviour layer's state (rooms: the backend's whole checkpoint; home: every World's) equals A's;
  - the model right after the restore equals the model at the checkpoint, in every array and option, and the model at the end of B
    equals A's. The fields any hook writes while the room runs are found generically (the model before and after A's steps) and
    printed: a field written at run time that the checkpoint does not bring back shows up here, whichever module writes it.
Rooms checkpoint with their backend (capture / restore, as an episode does). The home has no backend: its checkpoint here is what a
backend saves, per World (World.capture_state and its private state, roboaide.harness.capture), plus the physics modules' history
(step.capture_state) and the sleep watch, from the all-awake state (speed.wake_all), applied to itself as Backend.capture does."""
import collections
import copy
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
import mujoco
import numpy as np

from tests.helpers import Check

OWN = ("roboaide.behaviors",)              # the behaviour layer's private state, as MujocoBackend.PRIVATE_OWN["sim"]
SETTLE, RUN = 2000, 3000                  # steps at 1 ms: checkpoint at 2 s, then 3 s
KICK, KICK_V, KICK_KG = 1900, 0.2, 5.0    # 0.1 s before the checkpoint every free object under 5 kg is tossed up at 0.2 m/s


def model_fields(m):
    """Every array of the model (nested opt / stat / vis included) and every scalar option, copied."""
    from roboaide.physics import model_cache
    out = {n: np.array(v, copy=True) for n, v in model_cache._arrays(m, model_cache.MODEL_STRUCTS)}
    for k in dir(m.opt):
        v = getattr(m.opt, k)
        if not k.startswith("_") and isinstance(v, (int, float)):
            out["opt." + k] = v
    return out


def same(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or (a == b and math.copysign(1, a) == math.copysign(1, b))
    return type(a) is type(b) and a == b


def diff(a, b, path="", out=None, seen=None, limit=20):
    """Paths where two nested states differ (dicts, lists, tuples, sets, arrays, numbers, objects by their attributes), bit for bit."""
    out = [] if out is None else out
    seen = set() if seen is None else seen
    if len(out) >= limit or (id(a), id(b)) in seen:
        return out
    seen.add((id(a), id(b)))
    if type(a) is not type(b):
        out.append(f"{path} ({type(a).__name__} / {type(b).__name__})")
    elif isinstance(a, dict):
        for k in sorted(set(a) | set(b), key=repr):
            if k not in a or k not in b:
                out.append(f"{path}/{k} (only in one)")
            else:
                diff(a[k], b[k], f"{path}/{k}", out, seen, limit)
    elif isinstance(a, (list, tuple, collections.deque)):
        if len(a) != len(b) or getattr(a, "maxlen", None) != getattr(b, "maxlen", None):
            out.append(f"{path} (length {len(a)} / {len(b)})")
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out, seen, limit)
    elif isinstance(a, (set, frozenset)):
        if a != b:
            out.append(path)
    elif isinstance(a, (np.ndarray, float)):
        if not same(a, b):
            out.append(path)
    elif hasattr(a, "__dict__") and not isinstance(a, type):
        diff(vars(a), vars(b), path + "." + type(a).__name__, out, seen, limit)
    elif not _equal(a, b):
        out.append(path)
    return out


def _equal(a, b):
    try:
        return bool(a == b)
    except ValueError:                    # an array-like (numpy scalar arrays, array subclasses): bit for bit
        return same(np.asarray(a), np.asarray(b))


def _state(b):
    """A room's whole checkpoint (backend.capture) with its private parts (roboaide.harness.capture.save: pickled bytes) saved again
    in full and unpickled, so that they are compared by content: the checkpoint leaves out a large array that is the same object
    with the same content as at the first checkpoint, and a restored room holds new array objects."""
    import io

    from roboaide.harness import capture
    st = b.capture()
    own = b.PRIVATE_OWN

    def full(obj, o):
        return capture._Loader(io.BytesIO(capture.save(obj, o))).load()
    for which in ("resident", "robot", "sim"):
        if st.get(which + "_private") is not None:
            st[which + "_private"] = full(getattr(b, which), own[which])
    if st.get("members_private"):
        st["members_private"] = [None if x is None else full(mb, own["resident"]) for x, mb in zip(st["members_private"], b.members)]
    return st


def room(name):
    """(model, data, step, capture, restore, state) of a room: its backend; state() is the backend's whole checkpoint."""
    from tests.stress import common
    B = common.build(name)
    b = B.backend
    b.enable_sleep()
    return b.model, b.data, b.step, b.capture, (lambda st: b.restore(copy.deepcopy(st))), (lambda: _state(b))


def home():
    from benchmark.home import behaviors, cache
    from roboaide.harness import capture as capture_
    from roboaide.physics import speed
    from roboaide.physics import step as stepper
    H = cache.build(time="day")
    m, d, worlds = H["model"], H["data"], H.get("worlds") or {}
    speed.setup(m, d)
    speed.enable_sleep(m, speed.SLEEP_TOL)

    def step():
        speed.step(m, d)
        behaviors.step(worlds)

    def capture():
        speed.wake_all(m, d)
        st = copy.deepcopy(dict(worlds={n: w.capture_state() for n, w in worlds.items()}, physics=stepper.capture_state(d),
                                watch=speed._WATCH.get(id(m))))
        st["private"] = {n: capture_.save(w, OWN) for n, w in worlds.items()}
        restore(st)                       # as Backend.capture: the room that goes on applies its own checkpoint (derived masses)
        return st

    def restore(st):
        st = copy.deepcopy(st)
        for n, w in worlds.items():
            w.restore_state(st["worlds"][n])
            capture_.graft(w, st["private"][n])
        stepper.restore_state(d, st["physics"])
        if st["watch"] is None:
            speed._WATCH.pop(id(m), None)
        else:
            speed._WATCH[id(m)] = st["watch"]
        speed.wake_all(m, d)

    return m, d, step, capture, restore, (lambda: {n: w.capture_state() for n, w in worlds.items()})


def kick(m, d):
    """Something moving at the checkpoint: a resting room is all asleep and all alike, which hides history kept outside the state (the
    sleep countdown, contact records, the drag switch). Every free object of less than KICK_KG is tossed up at KICK_V; it lands
    (about 2 mm) and settles during the run."""
    from roboaide.physics import speed
    n = 0
    for j in range(m.njnt):
        b = int(m.jnt_bodyid[j])
        if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE) and m.body_parentid[b] == 0 and m.body_subtreemass[b] < KICK_KG:
            d.qvel[m.jnt_dofadr[j] + 2] += KICK_V
            n += 1
    speed.wake(m, d)
    print(f"tossed {n} free objects")


def run(d, step):
    out = []
    for _ in range(RUN):
        step()
        out.append(b"".join(np.ascontiguousarray(x).tobytes() for x in (d.qpos, d.qvel, d.act, np.array([d.time]))))
    return out


def main(name):
    C = Check(f"checkpoint round trip, {name}: capture at 2 s, 3 s on; restore, the same 3 s")
    m, d, step, capture, restore, state = home() if name == "home" else room(name)
    for i in range(SETTLE):
        if i == KICK:
            kick(m, d)
        step()
    ck = capture()
    M0 = model_fields(m)
    A = run(d, step)
    MA, SA = model_fields(m), state()
    written = sorted(k for k in M0 if not same(M0[k], MA[k]))
    print(f"model fields written while the room runs (2 s -> 5 s): {written}")
    restore(ck)
    MR = model_fields(m)
    back = sorted(k for k in M0 if not same(M0[k], MR[k]))
    C.ok("the restore brings back every model array and option of the checkpoint", not back, back)
    Bt = run(d, step)
    first = next((i for i, (x, y) in enumerate(zip(A, Bt)) if x != y), None)
    C.ok(f"qpos, qvel, act and time identical on each of {RUN} steps", first is None, f"first differing step {first}")
    MB, SB = model_fields(m), state()
    end = sorted(k for k in MA if not same(MA[k], MB[k]))
    C.ok("the model at the end identical (every field, the run-time written ones included)", not end, end)
    sd = diff(SA, SB)
    C.ok("the behaviour layer's state at the end identical", not sd, sd)
    C.done()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "s01")
