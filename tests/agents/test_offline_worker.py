"""Contract tests for the exact interpreter used by run_code."""

import os
import resource
import subprocess
import sys
from pathlib import Path

import pytest

from robocare.harness import run_code
from robocare.harness.run_code import robot, worker


def test_access_table(tmp_path):
    rules = worker.access_table(str(tmp_path), "/var/tmp/env")
    assert rules[str(tmp_path)] == "write"
    assert rules["/var/tmp/env"] == "interpreter"
    assert not any(p.startswith(("/dev/nvidia", "/proc", "/home")) for p in rules if p != str(tmp_path))


def test_bounded_output():
    result = run_code._execute(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys; sys.stdin.read(); print('x'*500000); print('y'*500000,file=sys.stderr)",
        ],
        {},
        10,
    )
    assert result.returncode == 0
    assert len(result.stdout) == len(result.stderr) == 24000


def test_reject_arbitrary_robots():
    with pytest.raises(ValueError):
        robot.location("../scene")


installed = pytest.mark.skipif(
    not Path(run_code.CODE_ENV, "MANIFEST.json").is_file(), reason="Requires ./robocare.sh setup"
)


@installed
def test_worker_cannot_change_other_processes(tmp_path):
    outside = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    try:
        before = resource.prlimit(outside.pid, resource.RLIMIT_NOFILE), os.sched_getaffinity(outside.pid)
        reply = run_code.run_code(
            f"""
import os, resource
import numpy
pid = {outside.pid}
for call in (
    lambda: resource.prlimit(pid, resource.RLIMIT_NOFILE, (7, 7)),
    lambda: os.setpriority(os.PRIO_PROCESS, pid, 5),
    lambda: os.setpriority(os.PRIO_USER, 0, 5),
    lambda: os.sched_setaffinity(pid, {{0}}),
):
    try:
        call()
        print("allowed")
    except PermissionError:
        print("denied")
print(resource.getrlimit(resource.RLIMIT_NOFILE)[0] > 0, numpy.eye(2).sum())
""",
            str(tmp_path),
        )
        assert reply["stdout"].split() == ["denied"] * 4 + ["True", "2.0"], reply
        assert before == (resource.prlimit(outside.pid, resource.RLIMIT_NOFILE), os.sched_getaffinity(outside.pid))
        assert os.getpriority(os.PRIO_PROCESS, outside.pid) == os.getpriority(os.PRIO_PROCESS, 0)
    finally:
        outside.communicate(b"\n", timeout=10)


@installed
def test_python_boundary(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOCARE_CANARY_SECRET", "dummy")
    private = tmp_path / "private"
    private.write_text("unavailable")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    passed, checks = run_code.probe_code_sandbox(workspace, [str(private), str(Path.cwd())], 1)
    assert passed, checks
    for source in (
        "import socket; socket.socket()",
        "import os; os.fork()",
        "import os; os.symlink('tmp', 'alias')",
        "import os; os.mkfifo('pipe')",
        "import os; open('new','w').close(); os.link('new','alias')",
        "import subprocess; subprocess.run(['true'])",
        "import robocare",
        "import pip",
        "import torch",
        "open('/dev/nvidia0','rb')",
    ):
        result = run_code.run_code(source, workspace)
        assert not result["ok"] and result.get("exit_code") == 1, result


@installed
@pytest.mark.parametrize("name", robot.ROBOTS)
def test_standalone_mechanics(name, tmp_path):
    if not robot._target(name).exists():
        pytest.skip("Robot models are built during setup")
    result = run_code.run_code(run_code.ROBOT_PROBE + "\nprint(model.njnt,model.ncam)", tmp_path, robot=name)
    assert result["ok"], result
    assert result["stdout"].strip() == {"g1": "44 6", "rby1a": "35 6", "tiago_dual": "66 6"}[name]


@installed
def test_public_packages(tmp_path):
    r = run_code.run_code(
        "import numpy, scipy, PIL, cv2, mujoco, lxml.etree, cvxpy, matplotlib, sympy, numba, pandas, networkx, trimesh, shapely, skimage, sklearn, rtree, transforms3d, imageio, joblib",
        tmp_path,
    )
    assert r["ok"], r


def test_relocated_workspace_rejects_an_unexpected_target(tmp_path):
    ws = tmp_path / "workspace"
    ws.symlink_to(tmp_path / "client", target_is_directory=True)
    with pytest.raises(RuntimeError, match="Unexpected linked workspace"):
        run_code.neutral_workspace(ws)


def test_api_client_only_reads_shared_images(tmp_path):
    import subprocess

    client = tmp_path / "client"
    ws = tmp_path / "workspace"
    client.mkdir()
    (ws / "images").mkdir(parents=True)
    (ws / "images/image.jpg").write_bytes(b"RGB")
    (ws / "secret").write_text("private")
    code = """
from pathlib import Path
import sys
from robocare.harness.agent.jail import install_jail
client = Path(sys.argv[1])
ws = client.parent / 'workspace'
install_jail(str(client))
assert (ws/'images/image.jpg').read_bytes()==b'RGB'
for f in [lambda: (ws/'secret').read_text(),lambda: (ws/'images/image.jpg').write_bytes(b'x')]:
    try:f()
    except PermissionError:continue
    raise AssertionError("Unexpected shared path permission")
"""
    try:
        run_code.neutral_workspace(ws)
        subprocess.run([sys.executable, "-c", code, str(client)], check=True)
    finally:
        run_code.restore_workspace(ws)


@installed
def test_workspace_over_quota_allows_only_read_and_delete(tmp_path):
    workspace = tmp_path / "workspace"
    images = workspace / "images"
    images.mkdir(parents=True)
    depth = images / "depth_0001_head.npy"
    with depth.open("wb") as f:
        f.truncate((2 << 30) + 1)
    upload = tmp_path / "archived"
    upload.write_bytes(b"original")
    for source in ["open('new', 'w')", "open('images/depth_0001_head.npy', 'wb')", "import os; os.mkdir('new')"]:
        result = run_code.run_code(source, workspace)
        assert not result["ok"] and "2 GiB" in result["warning"]
        assert "PermissionError" in result["stderr"]
    assert depth.stat().st_size > 2 << 30
    result = run_code.run_code(
        "from pathlib import Path; p = next(Path('images').iterdir()); assert p.stat().st_size > 0; p.unlink()",
        workspace,
    )
    assert result["ok"] and not depth.exists() and upload.read_bytes() == b"original"
    result = run_code.run_code("open('new', 'w').close()", workspace)
    assert result["ok"] and "warning" not in result
