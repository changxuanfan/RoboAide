"""Keep a live model and its simulation under their launching process on Linux."""

import os
import sys


def bound(command, *, group=False):
    # Running prctl in preexec_fn would be unsafe in the threaded batch runner.
    if sys.platform != "linux":
        return command
    mode = "group" if group else "exec"
    return [sys.executable, "-I", "-S", os.path.abspath(__file__), str(os.getpid()), mode, *command]


def _watch_group(command, stopped):
    """A CLI can be a wrapper around another process. Stop the whole private group."""
    import signal
    import subprocess
    import time

    proc = subprocess.Popen(command, start_new_session=True)
    try:
        # Retain the leader until cleanup. Its PID cannot be reused as a different group.
        flags = os.WEXITED | os.WNOHANG | os.WNOWAIT
        while not stopped() and os.waitid(os.P_PID, proc.pid, flags) is None:
            time.sleep(0.05)
        if stopped():
            # Let the CLI flush session metadata, then bound shutdown for a stuck tool.
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            limit = time.monotonic() + 1
            while time.monotonic() < limit and os.waitid(os.P_PID, proc.pid, flags) is None:
                time.sleep(0.05)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        status = proc.wait()
    return status if status >= 0 else 128 - status


if __name__ == "__main__":
    import ctypes
    import signal

    group = sys.argv[2] == "group"
    stopping = False
    if group:

        def stop(*_):
            global stopping
            stopping = True

        signal.signal(signal.SIGTERM, stop)

    # The caller thread owns this child for its entire lifetime. A CLI group
    # supervisor needs a catchable signal to clean up the wrapper's descendants.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM if group else signal.SIGKILL, 0, 0, 0) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    if stopping or os.getppid() != int(sys.argv[1]):
        sys.exit("Launcher already stopped")
    if group:
        sys.exit(_watch_group(sys.argv[3:], lambda: stopping))
    os.execvp(sys.argv[3], sys.argv[3:])
