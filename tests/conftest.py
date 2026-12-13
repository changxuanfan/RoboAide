"""pytest configuration: the single test runner of the repository.

    pip install -e ".[dev]"
    pytest                         # everything except the render tests (need Blender's bpy and a GPU) and the stress tests
    pytest -n 16                   # in 16 processes (pytest-xdist; tests that share a folder or a port stay in one process)
    pytest -m quick -n 16          # while developing: about 5% of the default run's CPU time, about 2 minutes (see QUICK below)
    pytest -m "unit or system"     # no scene tests
    pytest tests/unit/harness      # one folder
    pytest -m render               # the render tests
    pytest -m stress               # the drop / stress tests (long)

Most test files are scripts: each runs as its own process (python <file> [args]) and prints PASS / FAIL lines; it passes when it
exits 0 and prints no FAIL line. Files with test_* functions are ordinary pytest modules. A script that is run once per argument
(a task, a robot, a part) is listed in VARIANTS below. Markers come from the folder: unit, scene, system, stress; render for
tests/unit/render (bpy and a GPU).
Every test writes only under the system's temporary folder (tempfile.gettempdir()).
"""
import ast
import os
import subprocess
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
TESTS = os.path.join(ROOT, "tests")
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")
SCRIPT_TIMEOUT_S = 3600
# what the run time derives for itself (roboaide.paths.USER_CACHE) goes to a temporary folder shared by the tests, not ~/.cache
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(tempfile.gettempdir(), "roboaide-test-cache"))


def _s01_tasks():
    return sorted(os.listdir(os.path.join(ROOT, "benchmark", "s01", "tasks")))


ROBOTS = ("stretch3", "tiago_dual", "rby1a", "g1")
# script (relative to tests/) -> the argument lists it runs with, one test each
VARIANTS = {
    # the room at rest, one opening for each of the resident's postures
    "unit/physics/test_rest.py": [[t] for t in ("asleep-tv-ac-ceiling", "fetch-cup-right-hand", "walk-to-window-folded-walker",
                                                "find-glasses-empty-case", "wheelchair-out-the-door")],
    "unit/resident/test_household.py": [["members"], ["three", "backend"]] + [[f"openings:{k}/8"] for k in range(8)],
    "unit/resident/test_opening_overlap.py": [[t] for t in _s01_tasks()],      # nothing sunk in or moving at a task's opening
    "unit/robots/test_tool_layer.py": [[r] for r in ROBOTS],                    # every tool of each robot, in the whole room
    "unit/robots/test_resume_in_room.py": [[r] for r in ROBOTS],                # kill the simulation, resume, compare
    "unit/physics/test_room_snapshot.py": [[r] for r in ("s01", "s02", "s03", "s04", "s05", "s06", "home")],   # checkpoint round trip
    "unit/behaviors/test_every_type.py": lambda: _type_lanes(),     # every behaviour type, by name, a few per test
}


def _type_lanes(per=8):
    """test_every_type's argument lists, from the type registry: the sorted type names in runs of `per`, so a failing test names its
    types and a new type joins a lane without moving the others' names much."""
    sys.path.insert(0, os.path.join(TESTS, "unit", "behaviors"))
    try:
        import test_every_type
    finally:
        sys.path.pop(0)
    names = sorted(test_every_type.types())
    return [["--types", ",".join(names[k:k + per])] for k in range(0, len(names), per)]
# The quick tier (-m quick): every test that takes under 20 s, and of the heavier ones only a typical case or two. HEAVY lists the
# tests measured above 20 s (a whole file, or file::test for every parametrisation of one test function); QUICK_SAMPLE puts single
# heavy cases back. A quick test that takes more than QUICK_WARN_S is named at the end of the run, to be moved to HEAVY.
HEAVY = {
    "scenes/home/test_cap_proxy.py", "scenes/home/test_load_cache.py", "scenes/home/test_robot_cache.py",
    "scenes/home/test_robot_places.py", "scenes/home/test_room_lights.py", "scenes/home/test_s01_lights.py", "scenes/s01/test_determinism.py", "scenes/s01/test_tasks.py::test_validate_deep",
    "scenes/s01/test_world_openings.py", "scenes/s03/test_world_openings.py", "scenes/s04/test_column.py",
    "scenes/s04/test_fx_behaviours.py", "scenes/s04/test_vanity.py", "scenes/s05/test_window_room.py",
    "scenes/s05/test_world_openings.py", "scenes/s06/test_crib.py", "scenes/s06/test_diaper_pail.py", "scenes/s06/test_humidifier.py",
    "scenes/s06/test_objects.py", "scenes/s06/test_room_devices.py", "scenes/s06/test_steriliser.py", "scenes/s06/test_warmer.py",
    "scenes/s06/test_wipes_warmer.py", "scenes/s06/test_world_openings.py", "system/test_clean_checkout.py",
    "unit/behaviors/test_every_type.py", "unit/behaviors/test_fields.py", "unit/behaviors/test_s01_bindings.py", "unit/harness/test_episode_rules.py", "unit/harness/test_holding_read.py",
    "unit/harness/test_model_tools.py", "unit/harness/test_replay.py", "unit/harness/test_resident_port.py",
    "unit/harness/test_rpc.py", "unit/physics/test_asset_rest_contacts.py", "unit/physics/test_contacts_hold.py", "unit/physics/test_rest.py", "unit/physics/test_room_snapshot.py", "unit/physics/test_wheelchair_push.py", "unit/resident/test_body.py", "unit/resident/test_cavity.py",
    "unit/resident/test_dynamics.py", "unit/resident/test_handover.py", "unit/resident/test_household.py",
    "unit/resident/test_household_determinism.py", "unit/resident/test_nearest.py", "unit/resident/test_opening_overlap.py", "unit/robots/test_g1_dynamics.py",
    "unit/robots/test_interface.py", "unit/robots/test_rby1a_interface.py", "unit/robots/test_rby1a_payload_gripper.py",
    "unit/robots/test_resume_in_room.py", "unit/robots/test_stretch3_gripper.py", "unit/robots/test_stretch3_payload.py",
    "unit/robots/test_stretch3_step.py", "unit/robots/test_tiago_dual_interface.py", "unit/robots/test_tool_layer.py",
}
QUICK_SAMPLE = {
    "unit/resident/test_opening_overlap.py::script[spilled-tea-kettle]",       # one task's opening: nothing sunk in or moving
    "unit/physics/test_rest.py::script[find-glasses-empty-case]",              # the room at rest, resident seated
    "unit/resident/test_household.py::script[members]",
    "scenes/s01/test_tasks.py::test_validate_deep[call-button-blocked]",       # one task validated end to end
    "unit/robots/test_g1_dynamics.py",                                         # hard cases: the legged robot,
    "scenes/s06/test_diaper_pail.py",                                          # a lid mechanism sensitive to contact parameters
    "unit/physics/test_asset_rest_contacts.py::test_no_jam_at_rest[wheelchair]",   # the asset with the most internal contacts
}
QUICK_WARN_S = 30
FOLDER_MARKS = {"unit": "unit", "scenes": "scene", "system": "system", "stress": "stress"}
# Known failures, each with its reason; they run and are reported as xfail (an unexpected pass is reported too). A key is a file
# (every test in it) or file::test name.
KNOWN_FAILURES = {}
# Four old_person receive cases fail: grip_rx+cup, table_rx+cup and table_rx+towel on every seed, lap_up+towel on some.
# They use person poses recorded before the freeze (CHAIR_STALE). After the re-settle all four must pass on 5 seeds.
KNOWN_FAILURES["unit/resident/test_handover.py::script"] = (
    "post-freeze re-settle: 3 cases fail on every seed, 1 on some; all 4 must pass on 5 seeds")
# Scripts that need an argument no default can supply: skipped, with how to run them.
NEEDS_ARGS = {"stress/test_home_cache.py": "needs a case plan: python3 tests/stress/test_home_cache.py --plan PLAN.json "
                                            "(one cold and two cached home builds, ~10 min and ~15 GB per process)"}


def _group(rel, args):
    """Tests that share a folder or a port run in one process under pytest-xdist (--dist loadgroup)."""
    parts = rel.split("/")
    if parts[0] == "system" or parts[:2] == ["unit", "harness"]:
        return "/".join(parts[:2])
    if parts[:2] == ["unit", "robots"]:
        name = parts[2][5:-3] if parts[2].startswith("test_") else parts[2]
        if args:
            return None
        robot = next((r for r in ROBOTS if name.startswith(r)), "shared")
        return "robots/" + robot
    return None


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    if getattr(config.option, "dist", None) == "load":          # -n N: keep the groups below together
        config.option.dist = "loadgroup"
    for name, doc in (("unit", "engine and harness tests"), ("scene", "tests of one scene of the benchmark"),
                      ("system", "repository-wide checks (layering, public tree, clean checkout, visibility)"),
                      ("stress", "drop and stress tests (long)"), ("render", "needs Blender's bpy module and a GPU"),
                      ("slow", "takes more than a few minutes"), ("quick", "the quick tier: see HEAVY and QUICK_SAMPLE in conftest.py")):
        config.addinivalue_line("markers", f"{name}: {doc}")


def _is_script(path):
    """A test file without test_* functions: it runs as a script."""
    try:
        tree = ast.parse(open(path, encoding="utf-8").read())
    except SyntaxError:
        return True
    return not any(isinstance(n, ast.FunctionDef) and n.name.startswith("test_") for n in tree.body)


def _marks(rel):
    parts = rel.split("/")
    if parts[:2] == ["unit", "render"]:
        return ["render"]                                      # not "unit": -m "unit or system" stays the fast part
    return [FOLDER_MARKS[parts[0]]] if parts[0] in FOLDER_MARKS else []


@pytest.hookimpl(tryfirst=True)
def pytest_pycollect_makemodule(module_path, parent):
    """A script is collected as one test per argument list instead of being imported."""
    if _is_script(str(module_path)):
        return ScriptFile.from_parent(parent, path=module_path)
    return None


def _quick(rel, name):
    key = f"{rel}::{name}"
    if key in QUICK_SAMPLE or rel in QUICK_SAMPLE:
        return True
    return not any(h == rel or key.startswith(h + "[") or key == h for h in HEAVY)


def pytest_collection_modifyitems(config, items):
    for item in items:
        rel = os.path.relpath(str(item.path), TESTS).replace(os.sep, "/")
        if _quick(rel, item.name) and rel.split("/")[:2] != ["unit", "render"] and not rel.startswith("stress/"):
            item.add_marker(pytest.mark.quick)
        for m in _marks(rel):
            item.add_marker(getattr(pytest.mark, m))
        group = _group(rel, getattr(item, "args", None))
        if group:
            item.add_marker(pytest.mark.xdist_group(group))
        if rel in NEEDS_ARGS:
            item.add_marker(pytest.mark.skip(reason=NEEDS_ARGS[rel]))
        known = KNOWN_FAILURES.get(rel) or KNOWN_FAILURES.get(f"{rel}::{item.name}")
        if known:
            item.add_marker(pytest.mark.xfail(reason=known, strict=False))


class ScriptFile(pytest.File):
    def collect(self):
        rel = os.path.relpath(str(self.path), TESTS).replace(os.sep, "/")
        variants = VARIANTS.get(rel, [[]])
        for args in variants() if callable(variants) else variants:
            yield ScriptItem.from_parent(self, name="script" + ("[" + " ".join(args) + "]" if args else ""), args=args)


class ScriptFailed(Exception):
    pass


class ScriptItem(pytest.Item):
    def __init__(self, *, args, **kw):
        super().__init__(**kw)
        self.args = args

    def runtest(self):
        env = dict(os.environ, MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"),
                   PYTHONPATH=ROOT + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""))
        env.update({k: "1" for k in THREAD_ENV})        # one numeric thread per script: parallelism comes from running scripts side by side
        r = subprocess.run([sys.executable, str(self.path), *self.args], cwd=ROOT, env=env, capture_output=True, text=True,
                           timeout=SCRIPT_TIMEOUT_S)
        lines = (r.stdout + r.stderr).splitlines()
        failed = [line for line in lines if line.startswith(("FAIL ", "FAIL\t", "[FAIL]"))]
        if r.returncode != 0 or failed:
            raise ScriptFailed("\n".join(failed[:40] + [f"exit code {r.returncode}"] + lines[-30:]))

    def repr_failure(self, excinfo):
        if isinstance(excinfo.value, ScriptFailed):
            return str(excinfo.value)
        return super().repr_failure(excinfo)

    def reportinfo(self):
        return self.path, 0, f"{os.path.relpath(str(self.path), ROOT)} {' '.join(self.args)}".strip()


def pytest_terminal_summary(terminalreporter, config):
    sampled = lambda nodeid: nodeid.removeprefix("tests/") in QUICK_SAMPLE or nodeid.removeprefix("tests/").split("::")[0] in QUICK_SAMPLE
    slow = [(r.duration, r.nodeid) for r in terminalreporter.stats.get("passed", []) + terminalreporter.stats.get("failed", [])
            if r.when == "call" and r.duration > QUICK_WARN_S and "quick" in r.keywords and not sampled(r.nodeid)]
    if slow:
        terminalreporter.write_line(f"quick tests that took more than {QUICK_WARN_S} s (add them to HEAVY in tests/conftest.py):")
        for d, n in sorted(slow, reverse=True):
            terminalreporter.write_line(f"  {d:.0f} s  {n}")
