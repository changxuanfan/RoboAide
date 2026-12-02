"""Run the public regression tests.

    MUJOCO_GL=egl .venv/bin/python tests/run.py [group ...] [-j N] [--s01] [--changed [REF]] [--list]

    groups   rules harness behaviors physics resident robots robots_in_room render (default: all but render)
    quick    instead of groups: the scripts that do not build the room (each under half a minute; about 60 % of all checks in a
             minute or two). For the loop of editing; it replaces nothing below
    --changed [REF]   the quick scripts plus the scripts that the files changed against REF (default HEAD, untracked files included)
             can affect; a change to the physics, the resident or the room selects everything. For a finished batch of edits
    --list   print what would run and stop
    -j N     run N lanes at a time (default: half the CPU cores). The scripts of rules, harness and robots run one after another in one
             lane each, because they share folders; every other script is a lane of its own
The whole default set with --s01 is what must pass before a commit.
    --s01    also build every S01 task and evaluate each of its predicates once (validate --deep), and run every task's hand-written
             traces through its grader (synthetic)

Each test is a script that prints PASS / FAIL lines and exits non-zero on failure; this runner starts them with the repository on the
import path, prints their PASS / FAIL lines when each script ends and a summary at the end, and exits non-zero if any failed.
"""
import concurrent.futures
import os
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(ROOT, ".venv", "bin", "python")
if not os.path.exists(PY):
    PY = sys.executable
T = lambda folder, *names: [(f"tests/{folder}/test_{n}.py" if folder else f"tests/test_{n}.py", []) for n in names]
GROUPS = dict(
    rules=T("", "layering", "visibility", "public_tree", "assets", "layout", "clean_checkout"),
    harness=T("harness", "core", "isolation", "rpc", "replay", "observe", "time", "attribution", "episode_rules", "resident_port", "config", "records", "model_tools", "hostile_calls"),
    behaviors=T("behaviors", "s01_bindings", "mechanisms", "electrical", "fields", "sleep_wake"),
    physics=T("physics", "gyro_fix", "monitor", "wheelchair_push")
            + [("tests/physics/test_rest.py", [t]) for t in ("asleep-tv-ac-ceiling", "fetch-cup-right-hand", "walk-to-window-folded-walker", "find-glasses-empty-case",
                                                           "wheelchair-out-the-door")],     # the room at rest, one opening for each of the resident's postures
    resident=T("resident", "body", "dynamics")                 # nothing sunk in or moving at a task's opening: one lane for each task
             + [("tests/resident/test_opening_overlap.py", [t]) for t in sorted(os.listdir(os.path.join(ROOT, "benchmark", "s01", "tasks")))],
    robots=T("robots", "stretch3_model", "stretch3_step", "stretch3_payload", "stretch3_gripper", "stretch3_interface", "tiago_dual_model", "tiago_dual_interface",
             "rby1a_model", "rby1a_interface", "rby1a_payload_gripper", "g1_model", "g1_interface", "g1_gripper", "g1_dynamics", "interface", "cameras"),
    robots_in_room=[("tests/robots/test_tool_layer.py", [r]) for r in ("stretch3", "tiago_dual", "rby1a", "g1")]       # every tool of each robot, in the whole room
                   + [("tests/robots/test_resume_in_room.py", [r]) for r in ("stretch3", "tiago_dual", "rby1a", "g1")],   # kill the simulation, resume, compare
    render=T("render", "agent_image"),
)
DEFAULT = ("rules", "harness", "behaviors", "physics", "resident", "robots", "robots_in_room")
ROBOTS = ("stretch3", "tiago_dual", "rby1a", "g1")
NO_ROOM = {"rules": ("layering", "visibility", "public_tree", "assets", "layout"), "harness": ("core", "isolation", "observe", "time", "attribution", "config", "records", "hostile_calls"),
           "behaviors": ("mechanisms", "electrical", "sleep_wake"), "physics": ("gyro_fix", "monitor"),
           "robots": ("stretch3_model", "stretch3_payload", "stretch3_interface", "tiago_dual_model", "rby1a_model", "rby1a_interface", "rby1a_payload_gripper", "g1_model",
                      "g1_interface", "g1_gripper", "g1_dynamics", "interface", "cameras")}
QUICK = [(g, s, a) for g in NO_ROOM for s, a in GROUPS[g] if os.path.basename(s)[5:-3] in NO_ROOM[g]]         # the scripts that do not build the room
SYNTHETIC = ("s01", "-m", ["roboaide.harness", "synthetic", os.path.join(ROOT, "benchmark", "s01", "tasks")])
PUBLIC = ("roboaide", "benchmark", "tests", "docs", "pyproject.toml", "README.md", "batch.yaml")      # what these tests cover
QUICK_LIMIT_S = 60.0                                            # a quick script that takes longer is reported: it no longer belongs there


def everything(s01=True):
    out = [(g, s, a) for g in DEFAULT for s, a in GROUPS[g]]
    if s01:
        out += [("s01", "-m", ["roboaide.harness", "validate", "--deep", os.path.join(ROOT, "benchmark", "s01", "tasks", t)]) for t in sorted(os.listdir(os.path.join(ROOT, "benchmark", "s01", "tasks")))]
        out.append(SYNTHETIC)
    return out


def affected(paths):
    """The scripts that changes to these files (paths relative to the repository) can affect, and the reason for each choice.
    Returns (scripts, notes); scripts is None when everything must run. The table errs towards more: what it does not know selects
    everything, and the whole set still has to pass before a commit."""
    by_group = lambda g, pick=lambda s, a: True: [(g, s, a) for s, a in GROUPS[g] if pick(s, a)]
    task_dir = os.path.join(ROOT, "benchmark", "s01", "tasks")
    chosen, notes = [], []

    def add(why, scripts):
        notes.append(why[why.rfind("(") + 1:-1] if why.endswith(")") else why)          # the kind of change; the caller counts them
        chosen.extend(x for x in scripts if x not in chosen)
    for path in sorted(set(paths)):
        part = path.split("/")
        if path.endswith(".md") and path != "benchmark/public.md" or part[0] not in PUBLIC:      # text, or a file outside what these tests cover
            add(f"{path} (text, or outside the public tree)", by_group("rules", lambda s, a: "clean_checkout" not in s))
        elif path == "benchmark/public.md" or path.startswith("roboaide/harness/"):
            add(f"{path} (harness or the texts for the model)", by_group("rules") + by_group("harness") + by_group("robots_in_room", lambda s, a: a == ["stretch3"]))
        elif path.startswith("benchmark/s01/tasks/") and len(part) > 4:
            t = part[3]
            add(f"{path} (one task)", [("s01", "-m", ["roboaide.harness", "validate", "--deep", os.path.join(task_dir, t)]), SYNTHETIC]
                + by_group("resident", lambda s, a: a == [t]) + by_group("physics", lambda s, a: a == [t]))
        elif path.startswith("roboaide/robots/") and len(part) > 3 and part[2] in ROBOTS:
            r = part[2]
            add(f"{path} (one robot)", by_group("robots", lambda s, a: f"test_{r}_" in s or s.endswith(("test_interface.py", "test_cameras.py"))) + by_group("robots_in_room", lambda s, a: a == [r]))
        elif path.startswith("roboaide/robots/"):
            add(f"{path} (all robots)", by_group("robots") + by_group("robots_in_room"))
        elif path.startswith("roboaide/render/"):
            add(f"{path} (renderer)", by_group("render") + by_group("harness", lambda s, a: "observe" in s))
        elif path.startswith("roboaide/behaviors/"):
            add(f"{path} (device behaviours)", by_group("behaviors") + [x for x in everything() if x[0] == "s01"])
        elif path == "tests/run.py":
            return None, notes + ["the test runner itself: everything"]
        elif path.startswith("tests/") and path.endswith(".py"):
            own = [x for x in everything() + by_group("render") if x[1] == path]
            if not own and os.path.basename(path).startswith("test_"):
                return None, notes + [f"{path}: a test this runner does not list: everything"]
            add(f"{path} (the test itself)", own or by_group(part[1]) if part[1] in GROUPS else own)
        elif path == "pyproject.toml" or path.startswith("roboaide/harness/run_code/requirements"):
            add(f"{path} (installation)", by_group("rules") + by_group("harness", lambda s, a: "observe" in s))
        else:                                                   # physics, the resident, the room and its data, paths, anything not listed
            return None, notes + [f"{path}: can affect every test: everything"]
    return chosen, notes

ONE_LANE = ("rules", "harness", "robots")                       # their scripts share run folders and ports
TASKS = os.path.join(ROOT, "benchmark", "s01", "tasks")
_print = threading.Lock()


def run_script(group, script, args, env):
    """One test script: (group, name, ok, passed, failed, seconds). Its PASS / FAIL lines are printed when it ends."""
    t = time.time()
    cmd = [PY, "-m", *args] if script == "-m" else [PY, os.path.join(ROOT, script), *args]
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    lines = (r.stdout + r.stderr).splitlines()
    n_pass = sum(l.startswith(("[PASS]", "PASS ")) for l in lines)
    n_fail = sum(l.startswith(("[FAIL]", "FAIL ")) for l in lines)
    ok = r.returncode == 0 and n_fail == 0
    name = " ".join(os.path.relpath(a, ROOT) if os.path.isabs(a) else a for a in args[:4]) if script == "-m" else script + (" " + " ".join(args) if args else "")
    with _print:
        for line in lines:
            if line.startswith(("[PASS]", "[FAIL]", "PASS ", "FAIL ", "KNOWN ")):
                print(line)
        if not ok and not n_fail:
            print(f"FAIL  {name}: exit code {r.returncode}: " + (r.stderr.strip().splitlines() or ["no output"])[-1][:300])
        print(f"== {group}: {name}: {'ok' if ok else 'FAILED'}, {n_pass} pass, {n_fail} fail, {time.time() - t:.0f} s", flush=True)
    return group, name, ok, n_pass, n_fail, time.time() - t


def main(argv):
    jobs = max(1, (os.cpu_count() or 2) // 2)
    if "-j" in argv:
        i = argv.index("-j")
        jobs, argv = int(argv[i + 1]), argv[:i] + argv[i + 2:]
    listing = "--list" in argv
    quick = [x for x in QUICK] + [SYNTHETIC]
    if "--changed" in argv:
        i = argv.index("--changed")
        ref = argv[i + 1] if len(argv) > i + 1 and not argv[i + 1].startswith("-") and argv[i + 1] not in GROUPS and argv[i + 1] != "quick" else "HEAD"
        git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
        paths = git("diff", "--name-only", ref) + git("ls-files", "--others", "--exclude-standard")
        chosen, notes = affected(paths)
        import collections
        for n, k in collections.Counter(notes).items():
            print(f"changed: {k} file(s): {n}")
        selected = everything() if chosen is None else quick + [x for x in chosen if x not in quick]
        print(f"changed: {len(paths)} file(s) against {ref}: {'everything' if chosen is None else str(len(selected)) + ' script(s), the quick ones included'}")
    elif "quick" in argv:
        selected = quick
    else:
        groups = [a for a in argv if not a.startswith("--")] or list(DEFAULT)
        unknown = [g for g in groups if g not in GROUPS]
        if unknown:
            raise SystemExit(f"unknown group {unknown}; groups: {', '.join(GROUPS)}, or quick")
        selected = [(g, s, a) for g in groups for s, a in GROUPS[g]] + ([x for x in everything() if x[0] == "s01"] if "--s01" in argv else [])
    lanes = []                                                  # a lane is a list of scripts run one after another
    for g in dict.fromkeys(x[0] for x in selected):
        scripts = [x for x in selected if x[0] == g]
        lanes += [scripts] if g in ONE_LANE else [[x] for x in scripts]
    if listing:
        for lane in lanes:
            print("lane:", "; ".join((s if s != "-m" else " ".join(os.path.relpath(x, ROOT) if os.path.isabs(x) else x for x in a[1:4])) + (" " + " ".join(a) if s != "-m" and a else "") for g, s, a in lane))
        print(f"{len(selected)} script(s) in {len(lanes)} lane(s)")
        return 0
    env = dict(os.environ, MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"), PYTHONPATH=ROOT)
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        rows = [row for lane in pool.map(lambda lane: [run_script(*x, env) for x in lane], lanes) for row in lane]
    names = {(s if s != "-m" else "") + " ".join(a) for g, s, a in quick}
    for r in rows:                                              # a quick script that has become slow is said so
        if r[5] > QUICK_LIMIT_S and any(r[1].startswith(s) for g, s, a in QUICK):
            print(f"NOTE  {r[1]} took {r[5]:.0f} s: over {QUICK_LIMIT_S:.0f} s, it should leave the quick set (NO_ROOM in tests/run.py)")
    print(f"\n{sum(r[2] for r in rows)} of {len(rows)} test scripts ok, {sum(r[3] for r in rows)} checks passed, {sum(r[4] for r in rows)} failed, "
          f"{(time.time() - t0) / 60:.0f} min with {jobs} lanes at a time")
    return 0 if all(r[2] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
