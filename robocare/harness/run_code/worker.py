# Adapted from main(), drop_capabilities() and standard_stream() of RoboTeam (github.com/changxuanfan/RoboTeam) roboteam/harness/shared/tool_worker.py.
# License: MIT License, Copyright (c) 2026 The RoboTeam Authors. Changes: the access table is derived from the episode folder given on the
# command line; it runs one piece of Python and opens no shell.
"""Apply restrictions before executing the isolated interpreter with no inherited credentials."""

import ctypes
import json
import os
import resource
import socket
import stat
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_LIMIT = 200_000


def drop_capabilities():
    class Header(ctypes.Structure):
        _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]

    class Data(ctypes.Structure):
        _fields_ = [("effective", ctypes.c_uint32), ("permitted", ctypes.c_uint32), ("inheritable", ctypes.c_uint32)]

    libc = ctypes.CDLL(None, use_errno=True)
    header, data = Header(0x20080522, 0), (Data * 2)()
    if libc.capset(ctypes.byref(header), ctypes.byref(data)):
        raise RuntimeError("Cannot drop worker capabilities")


def standard_stream(fd):
    kind = os.fstat(fd).st_mode
    if stat.S_ISFIFO(kind):
        return True
    if not stat.S_ISSOCK(kind):
        return False
    try:
        with socket.socket(fileno=os.dup(fd)) as stream:
            return (
                stream.family == socket.AF_UNIX
                and stream.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE) == socket.SOCK_STREAM
                and not stream.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)
                and stream.getsockname() in ("", b"")
                and stream.getpeername() in ("", b"")
            )
    except OSError:
        return False


def access_table(workspace, env):
    table = {
        workspace: "write",
        env: "interpreter",
        "/usr/lib": "read",
        "/usr/share/fonts": "read",
        "/usr/share/zoneinfo": "read",
        "/usr/share/fontconfig": "read",
        "/etc/ld.so.cache": "read",
    }
    for p in ("/lib", "/lib64", "/usr/lib64"):
        if os.path.isdir(p) and not os.path.islink(p):
            table[p] = "read"
    return table


def main():
    a = sys.argv[1:]
    if len(a) != 4 or a[0] != "--workspace" or a[2] != "--env" or not sys.platform.startswith("linux"):
        raise ValueError("usage: worker.py --workspace DIR --env DIR")
    workspace, env = os.path.realpath(a[1]), os.path.realpath(a[3])
    if any(
        not standard_stream(fd) for fd in (0, 1, 2)
    ):  # an inherited plain file descriptor would bypass the checks on opening files
        raise ValueError("standard descriptors must be pipes")
    sys.path.insert(0, HERE)
    from landlock import restrict, seccomp_filter

    request = json.loads(sys.stdin.buffer.read(6 * CODE_LIMIT))
    code = request.get("code")
    if not isinstance(code, str) or not 0 < len(code.encode()) <= CODE_LIMIT:
        raise ValueError("invalid code")
    python = os.path.join(env, "bin", "python")
    tmp = os.path.join(workspace, "tmp")
    table = access_table(workspace, env)
    if request.get("cleanup_only"):
        table[workspace] = "cleanup"
    else:
        os.makedirs(tmp, exist_ok=True)
    robot = request.get("robot_dir")
    if robot:
        table[robot] = "read"
    table["/dev/urandom"] = "read"
    table["/dev/null"] = "write"
    table[os.path.realpath("/lib64/ld-linux-x86-64.so.2")] = "interpreter"
    os.closerange(3, resource.getrlimit(resource.RLIMIT_NOFILE)[0])
    os.environ.clear()
    os.environ.update(
        PATH=os.path.join(env, "bin") + ":/usr/bin:/bin",
        LANG="C.UTF-8",
        TMPDIR=tmp,
        HOME=workspace,
        MPLCONFIGDIR=tmp,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MUJOCO_GL="disable",
        NUMBA_NUM_THREADS="1",
        NUMBA_CACHE_DIR=tmp,
        XDG_CACHE_HOME=tmp,
    )
    if robot:
        os.environ["ROBOT_DIR"] = robot
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    # Keep the CPU selected by the scheduler within the launcher’s cpuset.
    # Native libraries can start threads, but they share this logical CPU.
    cpu = ctypes.CDLL(None).sched_getcpu()
    if cpu < 0:
        raise RuntimeError("Cannot select a worker CPU")
    os.sched_setaffinity(0, {cpu})
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (256 << 20, 256 << 20))
    seccomp_filter()
    restrict(table.items())
    drop_capabilities()
    os.chdir(workspace)
    os.execve(python, [python, "-I", "-c", code], dict(os.environ))


if __name__ == "__main__":
    main()
