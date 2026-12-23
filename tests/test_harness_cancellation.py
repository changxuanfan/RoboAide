"""Subprocess cancellation, queue shutdown and failure containment with local stubs."""
import errno
import os
import select
import signal
import subprocess
import sys

import pytest

from roboaide.harness import batch

QUEUE = r"""
import runpy, signal, sys
from roboaide.harness import batch, cli

# A background test runner can inherit SIG_IGN from the shell. Exercise
# the same Python interrupt handler as a foreground terminal launch.
signal.signal(signal.SIGINT, signal.default_int_handler)

def substitute(*a, **kw):
    print("start", flush=True)
    if a[1]["episode"] == 0:
        # Hold the active slot until the launcher has actually handled Ctrl+C.
        if not kw["stop"].wait(10):
            raise RuntimeError("The first worker never received cancellation")
        print("cancelled", flush=True)

def fake_main():
    cfg = dict(models={"model": {"harness": "codex"}}, formal=True,
               machine=dict(parallel=1, gpu=[0], render_device="cpu"))
    eps = [dict(model="model", task="stub", robot="demo", episode=i) for i in range(3)]
    batch.run_episode = substitute
    batch._run_pending(cfg, "", ".", eps, {}, None, lambda msg: None)

cli.main = fake_main
sys.argv = ["roboaide.harness", "run", "batch.yaml"]
runpy.run_module("roboaide.harness", run_name="__main__")
"""

WRAPPER = r"""
import inspect, subprocess, sys
from roboaide.harness import lifetime
leaf = "import time; print('ready', flush=True); time.sleep(3)"
wrap = f"import subprocess, sys; sys.exit(subprocess.call([sys.executable, '-c', {leaf!r}]))"
cmd = [sys.executable, "-c", wrap]
if "group" in inspect.signature(lifetime.bound).parameters:
    cmd = lifetime.bound(cmd, group=True)
else:
    cmd = lifetime.bound(cmd)
proc = subprocess.Popen(cmd, start_new_session=True)
sys.stdin.readline()
"""


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process supervision")
def test_ctrl_c_stops_queued_jobs(tmp_path):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    with subprocess.Popen([sys.executable, "-c", QUEUE], cwd=tmp_path, env=env, stdout=subprocess.PIPE) as proc:
        try:
            assert select.select([proc.stdout], [], [], 5)[0]
            assert proc.stdout.readline() == b"start\n"
            proc.send_signal(signal.SIGINT)
            out, _ = proc.communicate(timeout=12)
            assert proc.returncode in (-signal.SIGINT, 128 + signal.SIGINT)
            assert out == b"cancelled\n", "Expected only the active worker to observe cancellation"
        finally:
            if proc.poll() is None:
                proc.kill()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process supervision")
def test_unexpected_exit_stops_cli_grandchild():
    with subprocess.Popen([sys.executable, "-c", WRAPPER], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as parent:
        try:
            assert select.select([parent.stdout], [], [], 5)[0]
            assert parent.stdout.readline() == b"ready\n"
        finally:
            parent.kill()
            parent.wait(timeout=5)
        eof = bool(select.select([parent.stdout], [], [], 1.5)[0])
        # A broken supervisor leaves this local 3-second child behind. Let it end before returning.
        assert select.select([parent.stdout], [], [], 4)[0]
        assert parent.stdout.read() == b""
        assert eof, "A CLI wrapper's child survived launcher death"


@pytest.mark.parametrize("fault", [errno.ENOSPC, errno.EDQUOT, errno.EROFS])
def test_storage_failure_aborts_pending_jobs(tmp_path, monkeypatch, fault):
    launched = []
    def substitute(*a, **kw):
        launched.append(a[1]["episode"])
        raise OSError(fault, "simulated storage failure")
    monkeypatch.setattr(batch, "run_episode", substitute)
    cfg = dict(models={"model": {"harness": "codex"}}, formal=True,
               machine=dict(parallel=1, gpu=[0], render_device="cpu"))
    eps = [dict(model="model", task="stub", robot="demo", episode=i) for i in range(4)]
    try:
        batch._run_pending(cfg, "", str(tmp_path), eps, {}, None, lambda msg: None)
    except OSError as exc:
        assert exc.errno == fault
    assert launched == [0], launched


def test_local_failure_does_not_stop_sibling_jobs(tmp_path, monkeypatch):
    launched = []
    def substitute(*a, **kw):
        launched.append(a[1]["episode"])
        raise RuntimeError("one scene failed")
    monkeypatch.setattr(batch, "run_episode", substitute)
    cfg = dict(models={"model": {"harness": "codex"}}, formal=True,
               machine=dict(parallel=2, gpu=[0], render_device="cpu"))
    eps = [dict(model="model", task="stub", robot="demo", episode=i) for i in range(4)]
    batch._run_pending(cfg, "", str(tmp_path), eps, {}, None, lambda msg: None)
    assert sorted(launched) == list(range(4))


def test_cancellation_unblocks_an_unanswered_control_rpc():
    import socket
    from concurrent.futures import ThreadPoolExecutor

    from roboaide.harness.agent import rpc

    stop = batch._BatchStop()
    a, b = socket.socketpair()
    with ThreadPoolExecutor(1) as pool, a, b:
        client = rpc.RobotClient(rpc.Channel(a), timeout=15, stop=stop)
        response = pool.submit(client.hello)
        assert rpc.Channel(b).recv(2)["op"] == "hello"
        stop.set()
        with pytest.raises(rpc.Closed, match="interrupted"):
            response.result(timeout=3)
