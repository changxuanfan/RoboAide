"""The batch configuration: validation, defaults, freezing and continuing.

    PYTHONPATH=. .venv/bin/python tests/harness/test_config.py
"""
import copy
import os
import sys
import tempfile

import yaml

from roboaide.harness import config as C

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TASKS, ROBOTS = ["fetch-cup", "open-door", "tidy"], ["g1", "stretch3", "tiago_dual", "rby1a"]
BASE = dict(name="t-01", select=dict(models=["a"], episodes=2), models=dict(a=dict(harness="claude_code", model="m-1", effort="high"), b=dict(harness="codex", model="m-2")))
fails = 0


def ok(what, cond, detail=""):
    global fails
    fails += not cond
    print(("PASS  " if cond else "FAIL  ") + what + (f"  [{detail}]" if detail and not cond else ""))


def bad(what, raw, where):
    try:
        C.validate(raw, TASKS, ROBOTS)
    except C.ConfigError as e:
        ok(what, any(w == where for w, _ in e.problems), str(e.problems))
        return
    ok(what, False, "no error")


def edit(**kw):
    d = copy.deepcopy(BASE)
    for k, v in kw.items():
        node = d
        *path, last = k.split("__")
        for p in path:
            node = node.setdefault(p, {})
        node[last] = v
    return d


cfg = C.validate(BASE, TASKS, ROBOTS)
ok("defaults: all tasks, all robots, every machine key present", cfg["select"]["tasks"] == TASKS and cfg["select"]["robots"] == ROBOTS and set(cfg["machine"]) == set(C.MACHINE_DEFAULTS))
ok("defaults: 3 resumes, compact motion, formal", cfg["machine"]["max_resumes"] == 3 and cfg["machine"]["motion"] == "compact" and cfg["formal"] is True)
ok("episodes: tasks x robots x models x episodes in a fixed order", len(C.episodes(cfg)) == 3 * 4 * 1 * 2 and C.episodes(cfg)[1] == dict(task="fetch-cup", robot="g1", model="a", episode=1))
ok("episode folder name says task, robot, model, number", C.episode_name(C.episodes(cfg)[1]) == "fetch-cup__g1__a__01")
bad("unknown top-level key", edit(paralel=2), "paralel")
bad("unknown machine key (a typo must not become a default)", edit(machine__paralel=2), "machine.paralel")
bad("unknown select key", edit(select__robot="g1"), "select.robot")
bad("unknown model key", edit(models__a__efort="high"), "models.a.efort")
bad("unknown task", edit(select__tasks=["nope"]), "select.tasks")
bad("unknown robot", edit(select__robots=["g2"]), "select.robots")
bad("model key not defined", edit(select__models=["zzz"]), "select.models")
bad("unknown harness", edit(models__a__harness="raw_api"), "models.a.harness")
bad("episodes must be a whole number >= 1", edit(select__episodes=0), "select.episodes")
bad("true is not a number", edit(machine__parallel=True), "machine.parallel")
bad("motion tier", edit(machine__motion="lossy"), "machine.motion")
bad("name with a slash", edit(name="a/b"), "name")
bad("the stand-in robot is refused in a formal batch", edit(select__robots=["standin"]), "select.robots")
d = C.validate(edit(dev__robot="standin"), TASKS, ROBOTS)
ok("the stand-in robot is accepted under dev, and the batch is then not formal", d["select"]["robots"] == ["standin"] and d["formal"] is False)
ok("any dev knob makes the batch not formal", C.validate(edit(dev__budget_h=1), TASKS, ROBOTS)["formal"] is False)
bad("unknown dev key", edit(dev__cheat=True), "dev.cheat")
try:
    C.validate(edit(machine__paralel=2, select__tasks=["nope"]), TASKS, ROBOTS)
    ok("all problems are reported at once", False)
except C.ConfigError as e:
    ok("all problems are reported at once", len(e.problems) == 2, str(e.problems))

with tempfile.TemporaryDirectory() as tmp:
    folder = os.path.join(tmp, "runs", "t-01")
    f1 = C.freeze(cfg, folder, release="r1")
    ok("freeze writes every effective value", C.load_frozen(folder) == f1 and f1["machine"]["threads"] == 1 and f1["select"]["tasks"] == TASKS and len(f1["segments"]) == 1)
    other = C.with_machine(cfg, dict(parallel=4, gpu=[0, 1]))
    f2 = C.freeze(other, folder, release="r1")
    ok("continuing may replace the machine section; each start is recorded", f2["machine"]["parallel"] == 4 and len(f2["segments"]) == 2 and f2["segments"][0]["machine"]["parallel"] == 1)
    for what, changed in (("episodes", C.validate(edit(select__episodes=5), TASKS, ROBOTS)), ("models", C.validate(edit(models__a__model="m-9"), TASKS, ROBOTS)),
                          ("dev", C.validate(edit(dev__budget_h=1), TASKS, ROBOTS))):
        try:
            C.freeze(changed, folder, release="r1")
            ok(f"continuing with different {what} is refused", False)
        except C.ConfigError:
            ok(f"continuing with different {what} is refused", True)
    try:
        C.freeze(cfg, folder, release="r2")
        ok("continuing under another benchmark version is refused", False)
    except C.ConfigError:
        ok("continuing under another benchmark version is refused", True)
    try:
        C.with_machine(cfg, dict(paralel=2))
        ok("unknown override key is an error", False)
    except C.ConfigError:
        ok("unknown override key is an error", True)

example = yaml.safe_load(open(os.path.join(ROOT, "batch.yaml"), encoding="utf-8"))
ex = C.validate(example, TASKS, ROBOTS)
ok("the example batch.yaml at the top of the repository is valid and spells out every machine default",
   set(example["machine"]) == set(C.MACHINE_DEFAULTS) and all(example["machine"][k] == v for k, v in C.MACHINE_DEFAULTS.items()) and ex["formal"])
ok("the plan text names the episode count", "= 12 episodes" in C.plan_text(ex), C.plan_text(ex))
# ---- GPU memory: the plan says what the episodes that run side by side take
from roboaide.harness import batch as B
P = lambda parallel: C.validate(dict(example, machine=dict(example["machine"], parallel=parallel)), TASKS, ROBOTS)
ok("CPU: the threads an episode uses for a depth picture are the cores shared among the episodes at a time, at most 4 and at least 1; the plan names cores, episodes at a time and those threads, "
   "and says when there are more episodes than cores",
   [B.depth_threads(P(k), cores=24) for k in (1, 4, 6, 8, 12, 24, 48)] == [4, 4, 4, 3, 2, 1, 1] and "24 cores; 4 episode(s) at a time" in B.cpu_notes(P(4), cores=24)[0]
   and "4 thread(s) for a depth picture" in B.cpu_notes(P(4), cores=24)[0] and "MORE EPISODES THAN CORES" not in B.cpu_notes(P(12), cores=24)[0] and "MORE EPISODES THAN CORES" in B.cpu_notes(P(12), cores=8)[0],
   B.cpu_notes(P(12), cores=8))
G = lambda parallel, gpu, table, **dev: B.gpu_notes(C.validate(dict(example, machine=dict(example["machine"], parallel=parallel, gpu=gpu),
                                                                    **({"dev": dev, "select": {k: v for k, v in example["select"].items() if k != "robots" or "robot" not in dev}} if dev else {})), TASKS, ROBOTS), table)
ok("GPU: the plan names the memory the episodes at a time take for rendering and what the GPU has; too many is said, with how many fit",
   "NOT ENOUGH" not in G(4, 0, {0: (80.0, 80.0)})[0] and "72 GB" in G(4, 0, {0: (80.0, 80.0)})[0] and "NOT ENOUGH: about 4 fit" in G(5, 0, {0: (80.0, 80.0)})[0]
   and "NOT ENOUGH: about 1 fit" in G(2, 0, {0: (80.0, 30.0)})[0], G(5, 0, {0: (80.0, 80.0)}))
ok("GPU: episodes are spread over the listed GPUs; a GPU nvidia-smi does not list is named; the stand-in robot and MuJoCo images take none; no nvidia-smi, no lines",
   len(G(4, [0, 1], {0: (48.0, 48.0), 1: (48.0, 48.0)})) == 2 and "not listed" in G(2, 3, {0: (80.0, 80.0)})[0] and G(8, 0, {0: (24.0, 24.0)}, robot="standin") == []
   and G(8, 0, {0: (24.0, 24.0)}, images="mujoco") == [] and G(8, 0, {}) == [])
print("== all pass" if not fails else f"== {fails} failed")
sys.exit(1 if fails else 0)
