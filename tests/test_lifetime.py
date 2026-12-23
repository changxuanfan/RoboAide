"""Model and simulator children should stop even when the launcher cannot run cleanup."""

import select
import subprocess
import sys

import pytest

from roboaide.harness import lifetime


@pytest.mark.skipif(sys.platform != "linux", reason="Linux parent death signal")
def test_supervised_child_dies_on_abrupt_parent_exit():
    program = """
import subprocess, sys
from roboaide.harness import lifetime
cmd = [sys.executable, "-c", "import time; print('ready', flush=True); time.sleep(15)"]
subprocess.Popen(lifetime.bound(cmd), start_new_session=True)
sys.stdin.readline()
"""
    with subprocess.Popen([sys.executable, "-c", program], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as parent:
        try:
            assert select.select([parent.stdout], [], [], 10)[0]
            assert parent.stdout.readline() == b"ready\n"
        finally:
            parent.kill()
            parent.wait(timeout=5)
        # The supervised child inherited the pipe and would otherwise still have it open.
        assert select.select([parent.stdout], [], [], 5)[0]
        assert parent.stdout.read() == b""


def test_bound_command_retains_arguments():
    cmd = [sys.executable, "-c", "import sys; print(sys.argv[1])", "a path with spaces"]
    assert subprocess.check_output(lifetime.bound(cmd), text=True).strip() == cmd[-1]
