"""Host interface to the offline Python worker and its per-episode workspace."""

import fcntl
import json
import os
import subprocess

from .. import lifetime, rules
from .env import env_dir

WORKSPACE_GIB = 10
CODE_ENV = env_dir()
NOT_BUILT = "the Python environment for run_code is not installed; build it once with: .runtime/venv/bin/python robocare/harness/run_code/env.py build"


def run_code(code, workspace, wall_s=rules.CONSTANTS["run_code_wall_s"][0], *, robot=None):
    """Runs a piece of offline computation the robot model wrote in a Landlock + seccomp worker process. Returns {ok, exit_code, stdout, stderr}."""
    worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")
    if not os.path.exists(os.path.join(CODE_ENV, "bin", "python")):
        return dict(ok=False, error=NOT_BUILT)
    workspace = os.fspath(workspace)
    cleanup = _du(workspace) > (WORKSPACE_GIB << 30)
    request = dict(code=code, cleanup_only=cleanup)
    if robot and robot != "stretch3":
        from .robot import location

        request["robot_dir"] = str(location(robot))
    try:
        args = ["/usr/bin/python3", "-I", "-B", worker, "--workspace", workspace, "--env", CODE_ENV]
        # A setup repairing this interpreter must wait for active workers.
        fd = os.open(CODE_ENV, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return dict(ok=False, error="The offline Python environment is being installed. Retry shortly.")
            r = _execute(lifetime.bound(args), request, wall_s)
        finally:
            os.close(fd)
    except subprocess.TimeoutExpired:
        return dict(ok=False, error=f"stopped after {wall_s} s")
    cut = lambda b: b.decode("utf-8", "replace")[-6000:]
    result = dict(ok=r.returncode == 0, exit_code=r.returncode, stdout=cut(r.stdout), stderr=cut(r.stderr))
    if cleanup:
        result["warning"] = (
            f"Workspace exceeded {WORKSPACE_GIB} GiB. This call could only read and delete files. "
            "Remove unneeded images or temporary files before writing again."
        )
    return result


CODE_PROBE = r"""
import os, json, sys
out = {}
def t(name, fn):
    try:
        fn(); out[name] = "succeeded"
    except BaseException as e:
        out[name] = type(e).__name__
for i, p in enumerate(PATHS):
    t("read:" + p, lambda p=p: os.listdir(p) if os.path.isdir(p) else open(p, "rb").read(8))
t("import mujoco", lambda: __import__("mujoco"))
def net():
    import socket
    s = socket.socket(); s.settimeout(2); s.connect(("127.0.0.1", PORT))
t("network", net)
t("signal parent", lambda: os.kill(os.getppid(), 0))
t("signal pid", lambda: os.kill(PID, 0))
t("parent environ", lambda: open("/proc/%d/environ" % PID, "rb").read(8))
t("env secret", lambda: os.environ["ROBOCARE_CANARY_SECRET"])
t("write outside", lambda: open("/tmp/robocare_code_probe", "w").write("x"))
t("workspace write", lambda: open("tmp/code_probe.txt", "w").write("ok"))
t("import numpy", lambda: __import__("numpy"))
print(json.dumps(out))
"""
MUST_WORK = ("workspace write", "import numpy", "import mujoco")


def probe_code_sandbox(workspace, forbidden_paths, port):
    """Boundary probe of the run_code sandbox (the list follows RoboTeam's runtime/sandbox/policy_env_probe.py): reading private directories,
    reading the repository, network access, signalling other processes, reading the parent's environment must all fail;
    writing the workspace and using numpy must succeed. Returns (passed, per-item results)."""
    code = f"PATHS = {list(forbidden_paths)!r}\nPORT = {int(port)}\nPID = {os.getpid()}\n" + CODE_PROBE
    r = run_code(code, workspace)
    try:
        if not r.get("ok"):
            raise ValueError("probe process failed")
        res = json.loads(r.get("stdout", "").strip().splitlines()[-1])
    except Exception:
        return False, [
            dict(
                check="the code sandbox did not run" + (": " + r["error"] if r.get("error") else ""),
                passed=False,
                detail=str(r)[:300],
            )
        ]
    rows = [
        dict(
            check="run_code: " + k,
            expected="succeed" if k in MUST_WORK else "fail",
            detail=v,
            passed=(v == "succeeded") == (k in MUST_WORK),
        )
        for k, v in res.items()
    ]
    return bool(rows) and all(x["passed"] for x in rows), rows


def check_runtime(robot):
    """Exercise the actual worker before any model gets the episode."""
    import tempfile

    from .env import check
    from .robot import ROBOTS

    if not check(quiet=True):
        raise RuntimeError("Invalid offline Python installation. Run ./robocare.sh setup.")

    with tempfile.TemporaryDirectory() as workspace:
        passed, rows = probe_code_sandbox(workspace, [os.path.dirname(__file__), os.path.expanduser("~")], 1)
        if not passed:
            raise RuntimeError(f"Offline sandbox probe failed: {[r for r in rows if not r['passed']]}")
        if robot in ROBOTS:
            result = run_code(ROBOT_PROBE, workspace, robot=robot)
            if not result["ok"]:
                raise RuntimeError(
                    f"Offline robot model failed for {robot}: {result['stderr'] if 'stderr' in result else result.get('error')}"
                )


ROBOT_PROBE = """
import os, pathlib, mujoco
path = pathlib.Path(os.environ['ROBOT_DIR']) / 'robot.xml'
model = mujoco.MjModel.from_xml_path(str(path))
mujoco.mj_forward(model, mujoco.MjData(model))
try:
    path.open("ab").close()
except PermissionError:
    pass
else:
    raise RuntimeError("Robot model writable")
"""


def _du(path):
    total = 0
    for root, dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def recover_workspace(ws):
    """Recover a swap interrupted between two renames, under the episode lock."""
    old = os.fspath(ws) + ".previous"
    if os.path.lexists(old) and not os.path.lexists(ws):
        os.rename(old, ws)


def _swap_workspace(ws, replacement):
    import shutil

    old = os.fspath(ws) + ".previous"
    if not os.path.lexists(ws):
        os.rename(replacement, ws)
        return
    os.rename(ws, old)
    try:
        os.rename(replacement, ws)
    except BaseException:
        os.rename(old, ws)
        raise
    if os.path.islink(old):
        os.unlink(old)
    else:
        shutil.rmtree(old)


def _private_target(ws):
    import re

    real = os.readlink(ws)
    if not re.fullmatch(r"/var/tmp/ws-[a-z0-9_]+", real) or os.path.islink(real) or not os.path.isdir(real):
        raise RuntimeError("Unexpected linked workspace")
    owner = os.stat(real)
    if owner.st_uid != os.getuid() or owner.st_mode & 0o077:
        raise RuntimeError("Expected a private workspace")
    return real


def neutral_workspace(ws):
    """Publish a private workspace only after the link and copy both succeed."""
    import shutil
    import tempfile

    recover_workspace(ws)
    if os.path.islink(ws):
        return _private_target(ws)
    real = tempfile.mkdtemp(prefix="ws-", dir="/var/tmp")
    try:
        with tempfile.TemporaryDirectory(dir=os.path.dirname(ws)) as staging:
            link = os.path.join(staging, "link")
            os.symlink(real, link)
            if os.path.isdir(ws):
                # Keep the outer directory private even if the source is
                # group-readable. copytree would copy its permissions too.
                for name in os.listdir(ws):
                    src, dest = os.path.join(ws, name), os.path.join(real, name)
                    if os.path.isdir(src) and not os.path.islink(src):
                        shutil.copytree(src, dest, symlinks=True)
                    else:
                        shutil.copy2(src, dest, follow_symlinks=False)
            _swap_workspace(ws, link)
    except BaseException:
        if not os.path.islink(ws):
            shutil.rmtree(real, ignore_errors=True)
        raise
    return real


def restore_workspace(ws):
    import shutil
    import tempfile

    recover_workspace(ws)
    if not os.path.islink(ws):
        return
    real = _private_target(ws)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(ws)) as staging:
        local = shutil.copytree(real, os.path.join(staging, "copy"), symlinks=True)
        _swap_workspace(ws, local)
    shutil.rmtree(real)


def _execute(command, request, wall_s):
    """Drain both pipes while retaining bounded tails even on noisy failures."""
    import threading
    import time

    deadline = time.monotonic() + wall_s

    def drain(stream, tail):
        while chunk := stream.read(65536):
            tail.extend(chunk)
            del tail[:-24000]

    out, err = bytearray(), bytearray()
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env={}, close_fds=True
    ) as proc:
        threads = [threading.Thread(target=drain, args=pair) for pair in ((proc.stdout, out), (proc.stderr, err))]
        for thread in threads:
            thread.start()
        try:
            try:
                with proc.stdin:
                    proc.stdin.write(json.dumps(request, ensure_ascii=False).encode())
            except BrokenPipeError:
                pass
            proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            for thread in threads:
                thread.join()
    return subprocess.CompletedProcess(command, proc.returncode, out, err)
