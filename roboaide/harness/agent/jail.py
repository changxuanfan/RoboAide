"""Isolation: how the agent process is started, what it may touch, and the boundary probe before every episode.

Default level (jail, no root needed), three layers:
  1. A separate OS process. It gets one inherited socket descriptor; the simulation, the grader and the private task files are not in its
     address space.
  2. A cleared environment: only a whitelist (PATH, language, the temporary directory pointing into the workspace), plus the one model-key
     variable the manifest names.
  3. A path jail inside the process: at start a Python audit hook is installed (sys.addaudithook; once installed it cannot be removed).
     Opening files, listing and changing directories are allowed only inside the whitelist (the interpreter and standard library, the few
     agent-side source files, its own workspace); starting subprocesses, exec, fork and loading dynamic libraries (ctypes) are all refused,
     and network connections are allowed only to the hosts listed in the manifest.
Besides, the default tool profiles give the model no file tools: the model can only send tool calls and cannot read any file itself.

What these three layers stop: the model (it cannot execute code) and mistakes of the agent-side Python code, or that code trying to read files
after a prompt injection. What they do not stop: native code in the agent process (C extensions, ctypes already loaded) bypassing the Python
audit events. A tool profile that lets the model write code or run a shell needs the stronger level: bubblewrap / unshare / a container takes
the private directories out of the file-system view and cuts the network.
detect() reports whether these tools exist and work on this machine; bwrap_command() gives the start command of the stronger level. The
harness does not depend on them.
"""
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
AGENT_SIDE = ("__init__.py", "util.py", "schema.py", "rpc.py", "jail.py", "models.py", "main.py")   # the agent-side source files the agent process may read
CANARY_ENV = "ROBOAIDE_CANARY_SECRET"
ENV_KEEP = ("LANG", "LC_ALL", "LC_CTYPE", "TZ")


def clean_env(workspace, role, pass_vars=()):
    """The agent process's environment: a whitelist. pass_vars are the variables the manifest names to pass (model keys), passed only to the
    process that needs them."""
    env = {k: os.environ[k] for k in ENV_KEEP if k in os.environ}
    env.update(PATH="/usr/bin:/bin", HOME=workspace, TMPDIR=os.path.join(workspace, "tmp"), PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0",
               PYTHONIOENCODING="utf-8", ROBOAIDE_ROLE=role)
    for k in pass_vars:
        if k in os.environ:
            env[k] = os.environ[k]
    return env


def agent_command(role, fd, workspace, mode="run", net_hosts=()):
    """The command that starts the agent process. -I: ignore PYTHON* environment variables and keep the current and user directories out of
    the module search path."""
    boot = ("import sys; sys.path.insert(0, %r); from roboaide.harness.agent import main; main.main()" % ROOT)
    return [sys.executable, "-I", "-c", boot, "--role", role, "--fd", str(fd), "--workspace", workspace, "--mode", mode, "--net", ",".join(net_hosts)]


def spawn_agent(role, sock, workspace, mode="run", pass_vars=(), net_hosts=(), stderr=None, wrapper=None):
    os.makedirs(os.path.join(workspace, "tmp"), exist_ok=True)
    cmd = agent_command(role, sock.fileno(), workspace, mode, net_hosts)
    if wrapper:
        cmd = wrapper + cmd
    return subprocess.Popen(cmd, env=clean_env(workspace, role, pass_vars), cwd=workspace, pass_fds=[sock.fileno()], stdin=subprocess.DEVNULL,
                            stdout=stderr, stderr=stderr, close_fds=True, start_new_session=True)


# ---------------------------------------------------------------- the path jail inside the process
def read_roots():
    """What the agent process may read: path prefixes (interpreter, standard library, the venv's packages) plus the one file benchmark/public.md
    (the texts given to the model; kept with the roots, not the source files, so that no __pycache__ beside it becomes readable), the
    agent-side source files of the engine, and a few system files."""
    import sysconfig
    roots = {os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix, sysconfig.get_paths()["stdlib"], sysconfig.get_paths()["platstdlib"],
                                           sysconfig.get_paths()["purelib"]) if p}
    roots.add(os.path.realpath(os.path.join(ROOT, "benchmark", "public.md")))      # the texts the model is given (no private content)
    harness = os.path.join(ROOT, "roboaide", "harness")          # the agent process may read this one folder of the engine and the two package markers above it
    files = {os.path.join(ROOT, "roboaide", "__init__.py"), os.path.join(harness, "__init__.py")} | {os.path.join(harness, "agent", f) for f in AGENT_SIDE}
    system = ("/etc/ssl", "/etc/ca-certificates", "/usr/share/ca-certificates", "/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf", "/etc/gai.conf",
              "/etc/localtime", "/usr/share/zoneinfo", "/dev/null", "/dev/urandom", "/usr/lib/ssl", "/etc/host.conf", "/etc/mime.types")
    return sorted(roots), sorted(files), system


def install_jail(workspace, net_hosts=()):
    """Installs the audit hook. From then on in this process: reads only from the whitelist, writes only into the workspace; no subprocesses,
    no dynamic libraries; network only to net_hosts."""
    ws = os.path.realpath(workspace)
    roots, files, system = read_roots()
    read_ok = tuple(r + os.sep for r in roots) + tuple(s + os.sep for s in system)
    exact = set(files) | set(system) | set(roots)
    pyc_dirs = {os.path.join(os.path.dirname(f), "__pycache__") + os.sep for f in files}
    hosts = set(net_hosts)
    realpath, fspath = os.path.realpath, os.fspath
    DENY = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty", "ctypes.dlopen", "ctypes.dlsym", "ctypes.cdata",
            "os.putenv", "os.kill", "os.chroot", "os.chown", "os.chmod", "pty.spawn", "os.startfile", "os.symlink", "os.link", "os.mkfifo", "os.mknod")
    PATH_EVENTS = {"open": 0, "os.listdir": 0, "os.scandir": 0, "os.chdir": 0, "os.mkdir": 0, "os.rmdir": 0, "os.remove": 0, "os.rename": 0, "os.truncate": 0,
                   "os.walk": 0, "glob.glob": 0, "shutil.copyfile": 0, "shutil.copytree": 0, "shutil.rmtree": 0, "shutil.move": 0, "os.utime": 0, "os.readlink": 0,
                   "pathlib.Path.glob": 0, "pathlib.Path.rglob": 0, "os.getxattr": 0, "os.listxattr": 0}
    WRITE_EVENTS = ("os.mkdir", "os.rmdir", "os.remove", "os.rename", "os.truncate", "shutil.copyfile", "shutil.copytree", "shutil.rmtree", "shutil.move", "os.utime")

    def inside(p, base):
        return p == base or p.startswith(base + os.sep)

    def check_path(event, path, writing):
        if isinstance(path, int):                              # an already open descriptor
            return
        try:
            p = realpath(fspath(path))
        except TypeError:
            return
        if inside(p, ws):
            return
        if not writing and (p in exact or p.startswith(read_ok) or p.startswith(tuple(pyc_dirs))):
            return
        raise PermissionError(f"[isolation] the agent process may not {'write' if writing else 'read'} {p} ({event})")

    def hook(event, args):
        if event in PATH_EVENTS:
            writing = event in WRITE_EVENTS
            if event == "open":
                mode, flags = (args[1], args[2]) if len(args) > 2 else (None, 0)
                writing = bool(mode and any(c in str(mode) for c in "wax+")) or bool(isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC))
            check_path(event, args[0] if args else None, writing)
            if event in ("os.rename", "shutil.copyfile", "shutil.copytree", "shutil.move") and len(args) > 1:
                check_path(event, args[1], True)
        elif event.startswith(DENY):
            raise PermissionError(f"[isolation] the agent process may not do {event}")
        elif event in ("socket.connect", "socket.bind", "socket.sendto"):
            addr = args[1] if len(args) > 1 else None
            host = addr[0] if isinstance(addr, tuple) and addr else addr
            if host not in hosts and not (isinstance(host, str) and host in getattr(hook, "resolved", ())):
                raise PermissionError(f"[isolation] the agent process may not connect to {addr!r} ({event})")
        elif event == "socket.getaddrinfo":
            if args[0] not in hosts:
                raise PermissionError(f"[isolation] the agent process may not resolve the host {args[0]!r}")
        elif event == "socket.gethostbyname" and args[0] not in hosts:
            raise PermissionError(f"[isolation] the agent process may not resolve the host {args[0]!r}")

    if hosts:                                                  # the allowed hosts are resolved first; connections are let through by address
        import socket
        res = set()
        for h in hosts:
            try:
                res |= {a[4][0] for a in socket.getaddrinfo(h, 443)}
            except OSError:
                pass
        hook.resolved = res
    sys.addaudithook(hook)


# ---------------------------------------------------------------- the stronger level: detection and command
def detect():
    """Which stronger isolation means are available on this machine. Detection only; nothing depends on them."""
    out = {}
    for tool in ("bwrap", "unshare", "docker", "podman", "firejail", "nsjail"):
        out[tool] = dict(path=shutil.which(tool), usable=False, note="")
    def trial(cmd):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            return r.returncode == 0, (r.stderr or r.stdout).strip().splitlines()[-1:] or [""]
        except Exception as e:                                 # noqa
            return False, [str(e)]
    if out["bwrap"]["path"]:
        okk, note = trial(["bwrap", "--ro-bind", "/", "/", "--unshare-net", "--dev", "/dev", "--proc", "/proc", "true"])
        out["bwrap"].update(usable=okk, note=note[0])
    if out["unshare"]["path"]:
        okk, note = trial(["unshare", "--user", "--map-root-user", "--mount", "--net", "true"])
        out["unshare"].update(usable=okk, note=note[0])
    if out["docker"]["path"]:
        okk, note = trial(["docker", "info", "--format", "{{.ServerVersion}}"])
        out["docker"].update(usable=okk, note=note[0])
    return out


def bwrap_command(workspace, hide=(), net=False):
    """The wrapper command of the stronger level: the whole file system mounted read-only, private directories covered by empty tmpfs, the
    workspace writable, no network by default. Put in front of agent_command().
    Needs the kernel to allow unprivileged user namespaces (Ubuntu 24.04 turns them off through AppArmor by default:
    sysctl kernel.apparmor_restrict_unprivileged_userns=0, or a profile for bwrap)."""
    cmd = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--bind", workspace, workspace,
           "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--die-with-parent", "--new-session"]
    for p in hide:
        cmd += ["--tmpfs", p]
    if not net:
        cmd += ["--unshare-net"]
    return cmd
