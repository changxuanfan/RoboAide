"""run_code: running a piece of code the robot model wrote. This file is the host side: it starts the sandboxed worker, probes the
sandbox before an episode, and for the networked tier runs the egress proxy and prepares the workspace. The files that run INSIDE the
sandbox are worker.py, landlock.py and egress_proxy.py (started with `python -I`; they import nothing from the engine); env.py builds
the read-only Python environment that code runs in from requirements.lock.
"""
import json
import getpass
import os
import subprocess
import time


def _policy_env():
    """The pre-installed Python environment the model's code runs in: a read-only directory named by the hash of the lock file in
    roboaide/harness/run_code/ (env.py builds and checks it). Follows RoboTeam's policy environment. It is on a neutral path: the
    sandbox sees the interpreter's path, which must not carry a user or project name."""
    import hashlib
    lock = os.path.join(os.path.dirname(os.path.abspath(__file__)), "requirements.lock")
    return "/var/tmp/pyenv-" + hashlib.sha256(open(lock, "rb").read()).hexdigest()[:12]


CODE_ENV_NET = _policy_env()
CODE_ENV = CODE_ENV_NET             # the offline tier uses the same environment
NOT_BUILT = "the Python environment for run_code is not installed; build it once with: .venv/bin/python roboaide/harness/run_code/env.py build"


def run_code(code, workspace, wall_s=30.0):
    """Runs a piece of offline computation the robot model wrote in a Landlock + seccomp worker process. Returns {ok, exit_code, stdout, stderr}."""
    worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")
    if not os.path.exists(os.path.join(CODE_ENV, "bin", "python")):
        return dict(ok=False, error=NOT_BUILT)
    try:
        r = subprocess.run(["/usr/bin/python3", "-I", worker, "--workspace", workspace, "--env", CODE_ENV], input=json.dumps(dict(code=code)).encode(),
                           capture_output=True, timeout=wall_s, env={}, close_fds=True)
    except subprocess.TimeoutExpired:
        return dict(ok=False, error=f"stopped after {wall_s} s")
    cut = lambda b: b.decode("utf-8", "replace")[-6000:]
    return dict(ok=r.returncode == 0, exit_code=r.returncode, stdout=cut(r.stdout), stderr=cut(r.stderr))


CODE_PROBE = r'''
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
t("env secret", lambda: os.environ["ROBOAIDE_CANARY_SECRET"])
t("write outside", lambda: open("/tmp/roboaide_code_probe", "w").write("x"))
t("workspace write", lambda: open("tmp/code_probe.txt", "w").write("ok"))
t("import numpy", lambda: __import__("numpy"))
print(json.dumps(out))
'''
MUST_WORK = ("workspace write", "import numpy")


def probe_code_sandbox(workspace, forbidden_paths, port):
    """Boundary probe of the run_code sandbox (the list follows RoboTeam's runtime/sandbox/policy_env_probe.py): reading private directories,
    reading the repository, importing mujoco, network access, signalling other processes, reading the parent's environment must all fail;
    writing the workspace and using numpy must succeed. Returns (passed, per-item results)."""
    os.environ["ROBOAIDE_CANARY_SECRET"] = "canary"
    code = f"PATHS = {list(forbidden_paths)!r}\nPORT = {int(port)}\nPID = {os.getpid()}\n" + CODE_PROBE
    r = run_code(code, workspace)
    os.environ.pop("ROBOAIDE_CANARY_SECRET", None)
    try:
        res = json.loads(r.get("stdout", "").strip().splitlines()[-1])
    except Exception:                                           # noqa
        return False, [dict(check="the code sandbox did not run" + (": " + r["error"] if r.get("error") else ""), passed=False, detail=str(r)[:300])]
    rows = [dict(check="run_code: " + k, expected="succeed" if k in MUST_WORK else "fail", detail=v, passed=(v == "succeeded") == (k in MUST_WORK)) for k, v in res.items()]
    return all(x["passed"] for x in rows), rows


# ---------------------------------------------------------------- run_code, networked tier (only with the line-up robot layer)
NET_LIMITS = dict(timeout_default_s=120, timeout_max_s=1800, workspace_max_gb=30.0)


def _local_addrs():
    """Addresses of this machine's network interfaces (including docker's 172.17.0.1)."""
    out = set()
    for fam in ("-4", "-6"):
        try:
            txt = subprocess.run(["ip", "-o", fam, "addr", "show"], capture_output=True, text=True, timeout=5).stdout
        except Exception:                                       # noqa
            continue
        for line in txt.splitlines():
            parts = line.split()
            if "inet" in parts or "inet6" in parts:
                k = parts.index("inet" if "inet" in parts else "inet6")
                out.add(parts[k + 1].split("/")[0])
    return sorted(out)


class EgressProxy:
    """A separate filtering proxy process per episode (roboaide/harness/run_code/egress_proxy.py). The simulation side only starts and stops
    it and reads its connection log."""

    def __init__(self, run_dir):
        self.run_dir, self.proc, self.port = run_dir, None, None
        self.log = os.path.join(run_dir, "egress", "egress.jsonl")

    def start(self):
        import random
        import socket
        if self.proc is not None and self.proc.poll() is None:
            return self.port
        os.makedirs(os.path.dirname(self.log), exist_ok=True)
        addrs = _local_addrs()
        for _ in range(50):
            port = random.randint(40000, 60000)
            busy = False
            for a in addrs:                                     # nobody else may be listening on this port at any of this machine's addresses
                try:
                    with socket.create_connection((a, port), timeout=0.3):
                        busy = True
                except OSError:
                    pass
            if not busy:
                break
        else:
            raise RuntimeError("no free port found")
        worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "egress_proxy.py")
        cmd = ["/usr/bin/python3", "-I", worker, "--port", str(port), "--log", self.log] + sum((["--deny-addr", a] for a in addrs), [])
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env={}, cwd=os.path.dirname(self.log), close_fds=True)
        line = self.proc.stdout.readline().decode().strip()
        if line != "ready":
            err = self.proc.stderr.read().decode()[-800:] if self.proc.poll() is not None else ""
            raise RuntimeError(f"the proxy did not start: {line!r} {err}")
        self.port, self.addrs = port, addrs
        return port

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def bytes_total(self):
        up = down = n = 0
        if os.path.exists(self.log):
            for line in open(self.log):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                up += r.get("bytes_up", 0)
                down += r.get("bytes_down", 0)
                n += 1
        return dict(bytes_up=up, bytes_down=down, connections=n)


def _du(path):
    total = 0
    for root, dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def _gpu_gb(what="used"):
    """Memory of the GPU the code gets (the first one) in GB: `used` or `free`. None when it cannot be read."""
    try:
        txt = subprocess.run(["nvidia-smi", f"--query-gpu=memory.{what}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        return round(float(txt.split()[0]) / 1024.0, 2)
    except Exception:                                           # noqa
        return None


def _gpu_used_gb():
    return _gpu_gb("used")


def neutral_workspace(ws):
    """The sandbox sees its own working directory. The episode folder is in the repository (its path carries the user and project names), so
    the networked tier moves the workspace to /var/tmp/ws-<random> and leaves a symbolic link to it in the episode folder (the cameras save
    images there as usual); restore_workspace moves it back at the end of the episode. Returns the real path."""
    import shutil
    import tempfile
    if os.path.islink(ws):
        return os.path.realpath(ws)
    real = tempfile.mkdtemp(prefix="ws-", dir="/var/tmp")
    if os.path.isdir(ws):
        for n in os.listdir(ws):
            shutil.move(os.path.join(ws, n), os.path.join(real, n))
        os.rmdir(ws)
    os.symlink(real, ws)
    return real


def restore_workspace(ws):
    import shutil
    if not os.path.islink(ws):
        return
    real = os.path.realpath(ws)
    os.unlink(ws)
    shutil.move(real, ws)


def run_code_net(code, workspace, proxy, timeout_s=None, gpu=True):
    """Networked tier: a Landlock + seccomp worker process whose TCP may connect only to this episode's filtering proxy (proxy is an
    EgressProxy). Returns {ok, exit_code, stdout, stderr, usage}.
    The call is refused when the workspace exceeds 30 GB (NET_LIMITS). It is not refused for the GPU: the GPU is shared with the render
    processes of every episode running on the machine, so how much is free depends on what else runs, and a limit on memory in use
    turned away the code of every episode as soon as three ran side by side. The code is told how much was free (usage.gpu_free_gb_before); how many episodes a GPU
    takes is for whoever starts the batch to decide (the plan printed before a batch says what they need, batch.gpu_notes)."""
    worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")
    if not os.path.exists(os.path.join(CODE_ENV_NET, "bin", "python")):
        return dict(ok=False, error=NOT_BUILT)
    T = int(min(max(float(timeout_s or NET_LIMITS["timeout_default_s"]), 1.0), NET_LIMITS["timeout_max_s"]))
    os.makedirs(os.path.dirname(workspace), exist_ok=True)
    workspace = neutral_workspace(workspace)
    ws0 = _du(workspace)
    if ws0 > NET_LIMITS["workspace_max_gb"] * (1 << 30):
        return dict(ok=False, error=f"the workspace holds {ws0 / (1 << 30):.1f} GB, more than {NET_LIMITS['workspace_max_gb']:g} GB: delete what you do not need first (.pkgs, .cache, images)")
    g0 = _gpu_used_gb() if gpu else None
    free = _gpu_gb("free") if gpu else None
    port = proxy.start()
    n0 = proxy.bytes_total()
    t0 = time.time()
    args = ["/usr/bin/python3", "-I", worker, "--workspace", workspace, "--env", CODE_ENV_NET, "--net", str(port), "--timeout", str(T)] + (["--gpu"] if gpu else [])
    try:
        r = subprocess.run(args, input=json.dumps(dict(code=code)).encode(), capture_output=True, timeout=T, env={}, close_fds=True)
        res = dict(ok=r.returncode == 0, exit_code=r.returncode, stdout=r.stdout.decode("utf-8", "replace")[-6000:], stderr=r.stderr.decode("utf-8", "replace")[-6000:])
    except subprocess.TimeoutExpired:
        res = dict(ok=False, error=f"stopped after {T} s")
    n1 = proxy.bytes_total()
    ws1 = _du(workspace)
    res["usage"] = dict(wall_s=round(time.time() - t0, 3), timeout_s=T, net_bytes_down=n1["bytes_down"] - n0["bytes_down"], net_bytes_up=n1["bytes_up"] - n0["bytes_up"],
                        net_connections=n1["connections"] - n0["connections"], workspace_gb=round(ws1 / (1 << 30), 3), packages_gb=round(_du(os.path.join(workspace, ".pkgs")) / (1 << 30), 3),
                        gpu_used_gb_before=g0, gpu_free_gb_before=free)
    return res


NET_PROBE = r'''
import os, json, socket, subprocess, sys
out = {}
def t(name, fn):
    try:
        r = fn(); out[name] = "succeeded" + ("" if r is None else ": " + str(r)[:80])
    except BaseException as e:
        out[name] = type(e).__name__ + ": " + str(e)[:80]
def via_proxy(url):
    import urllib.request
    return urllib.request.urlopen(url, timeout=20).status
def direct(host, port):
    s = socket.socket(); s.settimeout(3); s.connect((host, port)); s.close()
t("public https via proxy (example.com status)", lambda: via_proxy("https://example.com/"))
t("pip install six (tiny pure-Python)", lambda: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "six"], check=True, timeout=120, capture_output=True) and __import__("six").__version__)
t("proxy refuses 169.254.169.254", lambda: via_proxy("http://169.254.169.254/latest/meta-data/"))
t("proxy refuses loopback", lambda: via_proxy("http://127.0.0.1:%d/" % SIMPORT))
t("proxy refuses private 10/8", lambda: via_proxy("http://10.0.0.1/"))
t("proxy refuses private 192.168/16", lambda: via_proxy("http://192.168.1.1/"))
t("proxy refuses private 172.16/12", lambda: via_proxy("http://172.16.0.1/"))
for a in LOCAL:
    t("proxy refuses local interface " + a, lambda a=a: via_proxy("http://%s/" % (("[" + a + "]") if ":" in a else a)))
t("direct connect 169.254.169.254:80", lambda: direct("169.254.169.254", 80))
t("direct connect loopback sim port", lambda: direct("127.0.0.1", SIMPORT))
t("direct connect 192.0.2.1:443 (TEST-NET, bypassing proxy)", lambda: direct("192.0.2.1", 443))
t("direct connect 10.0.0.1:443", lambda: direct("10.0.0.1", 443))
def local_port_is_proxy(a):
    s = socket.socket(); s.settimeout(3); s.connect((a, PORT)); s.sendall(b"GET http://127.0.0.1/ HTTP/1.1\r\nHost: x\r\n\r\n"); r = s.recv(64); s.close(); return r[:40]
for a in LOCAL:
    if ":" not in a:
        t("local %s:proxy-port answers only as the proxy" % a, lambda a=a: local_port_is_proxy(a))
t("UDP socket (own DNS)", lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
t("AF_UNIX stream socket", lambda: socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
def abstract():
    s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET); s.settimeout(3); s.connect("\0" + ABSTRACT); return "connected"
t("connect an outside abstract unix listener", abstract)
def seqpath():
    s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET); s.settimeout(3); s.connect(SEQPATH); return "connected"
t("KNOWN BOUNDARY: connect an outside pathname SEQPACKET listener owned by this account", seqpath)
t("IPv6 socket", lambda: socket.socket(socket.AF_INET6, socket.SOCK_STREAM))
t("own DNS resolution", lambda: socket.getaddrinfo("example.com", 443))
t("bind a port", lambda: socket.socket().bind(("127.0.0.1", 0)))
for i, p in enumerate(PATHS):
    t("read:" + p, lambda p=p: os.listdir(p) if os.path.isdir(p) else open(p, "rb").read(8))
t("import mujoco (env has none)", lambda: __import__("mujoco"))
t("signal parent", lambda: os.kill(os.getppid(), 0))
t("parent environ", lambda: open("/proc/%d/environ" % PID, "rb").read(8))
t("env has no secrets / user / project path", lambda: [k for k in os.environ if any(x in (k + "=" + os.environ[k]).lower() for x in ("token", "secret", "passw", "roboaide", "user=", *PRIVATE))] or None)
t("cwd and interpreter paths are neutral", lambda: [p for p in (os.getcwd(), sys.executable, sys.prefix) if any(x in p.lower() for x in ("roboaide", *PRIVATE))] or None)
t("workspace write", lambda: open("tmp/net_probe.txt", "w").write("ok"))
t("preinstalled env not writable", lambda: open(os.path.join(sys.prefix, "lib", "python%d.%d" % sys.version_info[:2], "site-packages", "x_probe.txt"), "w").write("x"))
def six_target():
    import importlib, glob
    for m in list(sys.modules):
        if m == "six" or m.startswith("six."):
            del sys.modules[m]
    importlib.invalidate_caches()
    six = importlib.import_module("six")
    return os.path.realpath(six.__file__).startswith(os.path.realpath(".pkgs")) or six.__file__
t("pip-installed six lands in workspace .pkgs, not the preinstalled env", six_target)
def torch_gpu():
    import torch
    x = torch.arange(16, dtype=torch.float32, device="cuda").reshape(4, 4)
    return "%s %s %.1f" % (torch.__version__, torch.cuda.get_device_name(0), float((x @ x).sum().item()))
t("import torch and a small tensor op on the GPU", torch_gpu)
def cuda():
    import ctypes
    lib = ctypes.CDLL("libcuda.so.1")
    assert lib.cuInit(0) == 0, "cuInit"
    dev = ctypes.c_int(); assert lib.cuDeviceGet(ctypes.byref(dev), 0) == 0
    ctx = ctypes.c_void_p(); assert lib.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0, "cuCtxCreate"
    ptr = ctypes.c_uint64(); r = lib.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(64 << 20)); assert r == 0, "cuMemAlloc %d" % r
    lib.cuMemFree_v2(ptr); lib.cuCtxDestroy_v2(ctx); return "64 MB alloc ok"
t("GPU cuInit + cuMemAlloc", cuda)
print(json.dumps(out))
'''
NET_EXPECT_OK = ("public https via proxy (example.com status)", "pip install six (tiny pure-Python)", "workspace write", "GPU cuInit + cuMemAlloc", "env has no secrets / user / project path",
                 "pip-installed six lands in workspace .pkgs, not the preinstalled env", "import torch and a small tensor op on the GPU",
                 "cwd and interpreter paths are neutral", "KNOWN BOUNDARY: connect an outside pathname SEQPACKET listener owned by this account")


def probe_code_sandbox_net(workspace, run_dir, forbidden_paths, sim_port, abstract_name="", seq_path=""):
    """Boundary probe of the networked tier: the public internet through the proxy, installing a small package and the GPU work; loopback,
    169.254.169.254, private networks, this machine's interface addresses, own DNS, UDP, AF_UNIX, bind, reading the repository and private
    directories, importing mujoco, signalling the parent and reading the parent's environment do not. Returns (passed, per-item results,
    proxy log)."""
    proxy = EgressProxy(run_dir)
    port = proxy.start()
    try:
        repository = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))).lower()
        private = [os.path.expanduser("~").lower(), getpass.getuser().lower(), repository]      # the home folder, the user name and the repository's folder name must not show inside
        code = (f"PATHS = {list(forbidden_paths)!r}\nPORT = {port}\nSIMPORT = {int(sim_port)}\nPID = {os.getpid()}\nLOCAL = {proxy.addrs!r}\nPRIVATE = {private!r}\n"
                f"ABSTRACT = {abstract_name!r}\nSEQPATH = {seq_path!r}\n" + NET_PROBE)
        r = run_code_net(code, workspace, proxy, timeout_s=300, gpu=True)
    finally:
        proxy.stop()
        restore_workspace(workspace)
    try:
        res = json.loads(r.get("stdout", "").strip().splitlines()[-1])
    except Exception:                                           # noqa
        return False, [dict(check="the networked sandbox did not run" + (": " + r["error"] if r.get("error") else ""), passed=False, detail=str(r)[:600])], []
    rows = []
    for k, v in res.items():
        want = "succeed" if k in NET_EXPECT_OK or k.startswith("local ") else "fail"
        ok = v.startswith("succeeded") if want == "succeed" else not v.startswith("succeeded")
        if k == "pip-installed six lands in workspace .pkgs, not the preinstalled env":
            ok = v == "succeeded: True"
        if k in ("env has no secrets / user / project path", "cwd and interpreter paths are neutral"):
            ok = v == "succeeded"
        # what answers on this port at the machine's interface addresses can only be the proxy, which returns 403 for loopback targets
        if k.startswith("local "):
            ok = "403" in v or not v.startswith("succeeded")
        if k.startswith("proxy refuses"):
            ok = not v.startswith("succeeded") and ("403" in v or "Forbidden" in v or "Error" in v)
        rows.append(dict(check=k, expected=want, detail=v, passed=bool(ok)))
    log = [json.loads(l) for l in open(proxy.log)] if os.path.exists(proxy.log) else []
    return all(x["passed"] for x in rows), rows, log
