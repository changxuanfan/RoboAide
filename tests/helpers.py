"""Small tools shared by the tests: the checker, temporary folders, reference scripts of the toy-scene tasks."""
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("MUJOCO_GL", "egl")
TOY = os.path.join(ROOT, "tests", "scenes", "toy", "tasks")
S01 = os.path.join(ROOT, "benchmark", "s01", "tasks")


class Check:
    def __init__(self, title):
        self.fail = 0
        print(f"== {title}")

    def ok(self, name, cond, detail=""):
        self.fail += 0 if cond else 1
        print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{str(detail)[:200]}]" if detail != "" else ""))
        return bool(cond)

    def raises(self, name, fn, exc, must_contain=()):
        try:
            fn()
        except exc as e:
            msg = str(e)
            return self.ok(name, all(s in msg for s in must_contain), msg.replace("\n", " ")[:220])
        return self.ok(name, False, "no error raised")

    def done(self):
        print(f"== {'all passed' if not self.fail else f'{self.fail} failed'}")
        sys.exit(1 if self.fail else 0)


def full_room(state):
    """The whole S01 room in one posture of the resident, as an episode builds it but without a robot: settled positions applied, the
    resident a dynamic body, every behaviour bound. Returns (model, data, after_step, owner): call after_step() after every physics
    step; owner(body id) is the name of the object a body belongs to."""
    import mujoco

    from benchmark.s01 import bindings, room
    from roboaide.behaviors import World
    from roboaide.physics import speed
    from roboaide.physics.model import build
    scene = room.build(state=state)
    resident = room.make_resident(state)
    model, data = build(scene, [resident])
    speed.threads(data)
    room.apply_state(model, data, resident, state)
    resident_step = room.resident_stepper(model, data, resident)
    bound, frames, fields, _ = bindings.make(model, data)
    world = World(model, data, bound, frames=frames, fields=fields)
    mujoco.mj_forward(model, data)
    names = {}
    for prefix in sorted(scene["used"], key=len):
        for body in range(model.nbody):
            if model.body(body).name.startswith(prefix + "_"):
                names[body] = prefix

    def after_step():
        resident_step()
        room.hold(model, data)
        world.step()
    return model, data, after_step, lambda body: names.get(body, model.body(body).name or "world")


def tmpdir(name):
    d = tempfile.mkdtemp(prefix=f"roboaide_{name}_")
    return d


def _section(text, key):
    """(start, end) line indexes of section `key` of a private.yaml (the body lines after the `key:` line, up to the next section)."""
    lines = text.splitlines(keepends=True)
    start = next(i for i, l in enumerate(lines) if l.rstrip("\n") == key + ":") + 1
    end = next((i for i in range(start, len(lines)) if lines[i][:1] not in (" ", "\n", "")), len(lines))
    while end > start and lines[end - 1] == "\n":
        end -= 1
    return lines, start, end


def copy_task(src, dst_root, edits=None, name=None):
    """Copies a task folder to a temporary place and changes some text in it (to make broken tasks). edits: {relative path: [(old, new), ...] or a function}.
    The path may name one section of private.yaml ("private.yaml:grader"): the edit then sees that section's text without its
    two-space indentation, as the separate file it once was, and the result is indented back."""
    dst = os.path.join(dst_root, name or os.path.basename(src))
    shutil.copytree(src, dst)
    for rel, ed in (edits or {}).items():
        rel, _, sec = rel.partition(":")
        p = os.path.join(dst, rel)
        whole = open(p).read()
        if sec:
            lines, i, j = _section(whole, sec)
            t = "".join(l[2:] if l.startswith("  ") else l for l in lines[i:j])
        else:
            t = whole
        if callable(ed):
            t = ed(t)
        else:
            for a, b in ed:
                assert a in t, f"{rel}:{sec} does not contain {a!r}"
                t = t.replace(a, b)
        if sec:
            t = "".join(("  " + l if l != "\n" else l) for l in t.splitlines(keepends=True))
            t = "".join(lines[:i]) + t + ("" if t.endswith("\n") else "\n") + "".join(lines[j:])
        open(p, "w").write(t)
    return dst


def calls(seq):
    return [dict(tool=a, args=b) for a, b in seq]


SLOW = dict(speed="slow")
# Reference procedures of the toy-scene tasks (tools of the stand-in robot)
TOY_SCRIPTS = {
    "fetch-cup": calls([("goto", dict(place="table")), ("pick", dict(object="cup")), ("goto", dict(place="aisle")), ("goto", dict(place="bedside", **SLOW)),
                        ("place", dict(at="bed/side")), ("done", {})]),
    "call-button": calls([("observe", {})] * 5 + [("wait", dict(seconds=3)), ("goto", dict(place="bed_north", **SLOW)), ("pick", dict(object="call_button")),
                                                  ("place", dict(at="bed/side")), ("done", {})]),
    "morning-chain": calls([("operate", dict(device="bed_handset", setting="semi")), ("wait", dict(seconds=2)), ("goto", dict(place="table")), ("pick", dict(object="book")),
                            ("goto", dict(place="aisle")), ("goto", dict(place="bedside", **SLOW)), ("place", dict(at="bed/side")), ("goto", dict(place="aisle", **SLOW)),
                            ("goto", dict(place="table")), ("pick", dict(object="cup")), ("goto", dict(place="aisle")), ("goto", dict(place="bedside", **SLOW)),
                            ("place", dict(at="bed/side_r")), ("done", {})]),
    "wet-floor": calls([("goto", dict(place="aisle")), ("wipe", dict(region="floor/aisle")), ("goto", dict(place="home")), ("wait", dict(seconds=2)), ("done", {})]),
}


def steps(seconds, dt):
    """The number of physics steps of length dt in `seconds` of simulated time (at least 1): tests give how long, not how many steps,
    so that they hold at any timestep."""
    return max(1, round(seconds / dt))
