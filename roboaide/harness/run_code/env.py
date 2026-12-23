"""The pre-installed Python environment the model's code runs in (run_code): build it once per host, check it before use.
Needs `uv` (https://docs.astral.sh/uv/); downloads about 6 GB (it includes PyTorch's CUDA build).

    .venv/bin/python roboaide/harness/run_code/env.py build [--root /var/tmp]
    .venv/bin/python roboaide/harness/run_code/env.py check

- Where: <root>/pyenv-<account and lock digest>. A neutral path on purpose: the sandbox can see the interpreter's
  path, so it must not contain a user name or the project's name. On this host systemd-tmpfiles cleans /tmp after 30 days but has no
  time-based rule for /var/tmp (/usr/lib/tmpfiles.d/tmp.conf, looked up 2026-11-27); `check` verifies the folder is still there and
  its lock matches. Inspect any damaged installation before rebuilding.
- The interpreter is the environment's own (CPython PYTHON, python-build-standalone through uv, in <env>/python), so the folder does
  not depend on the host's Python and nothing outside it has to be shown to the sandbox for it.
- Installed from PyPI (on Linux x86_64 torch is PyTorch's official CUDA build); `uv pip sync --require-hashes` checks every file
  against requirements.lock.
- After the build MANIFEST.json is written (name, version, licence fields and licence file paths of every package) and the whole
  folder is made read-only (chmod -R a-w).
The scheme follows RoboTeam's scripts/release/build_policy_env.py.
"""
import argparse
import fcntl
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
LOCK = os.path.join(HERE, "requirements.lock")
UV = shutil.which("uv") or os.path.expanduser("~/.local/bin/uv")
PYTHON = "3.13"             # the version requirements.lock was compiled for (uv pip compile --python-version)


def env_dir(root="/var/tmp"):
    key = hashlib.sha256(Path(LOCK).read_bytes()).hexdigest()
    # Reuse an earlier installation only for its owner. Fresh accounts
    # must not compete for the same directory on a shared machine.
    legacy = Path(root) / ("pyenv-" + key[:12])
    private = Path(root) / ("pyenv-" + hashlib.sha256(f"{os.getuid()}:{key}".encode()).hexdigest()[:20])
    if not os.path.lexists(private) and owned_folder(legacy) and (legacy / "MANIFEST.json").is_file():
        return str(legacy)
    return str(private)


def manifest(env):
    from importlib.metadata import distributions
    sp = [os.path.join(env, "lib", "python" + PYTHON, "site-packages")]
    rows = []
    for dist in distributions(path=sp):
        md = dist.metadata
        files = [str(f) for f in (dist.files or []) if any(k in str(f).upper() for k in ("LICENSE", "LICENCE", "COPYING", "NOTICE"))]
        classifiers = [c for c in md.get_all("Classifier") or [] if c.startswith("License")]
        rows.append(dict(name=md["Name"], version=md["Version"], license=md.get("License"), license_expression=md.get("License-Expression"),
                         classifiers=classifiers, license_files=[os.path.join(sp[0], f) for f in files]))
    return sorted(rows, key=lambda r: r["name"].lower())


def owned_folder(folder):
    """Do not reuse a different user's Python under the shared temporary root."""
    return (folder.is_dir() and not folder.is_symlink()
            and folder.stat().st_uid == os.getuid() and not folder.stat().st_mode & 0o022)


def build(root):
    env = env_dir(root)
    folder = Path(env)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not owned_folder(folder):
        raise SystemExit(f"Expected a private environment owned by this user at {env}")
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return _install(folder, env)
    finally:
        os.close(fd)


def _install(folder, env):
    if (folder / "MANIFEST.json").exists():
        print("already built:", env)
        return env
    os.umask(0o022)
    subprocess.run([UV, "python", "install", PYTHON, "--install-dir", os.path.join(env, "python"), "--no-bin"], check=True)
    base = sorted(glob.glob(os.path.join(env, "python", "cpython-" + PYTHON + "*", "bin", "python" + PYTHON)))[-1]
    subprocess.run([UV, "venv", "--allow-existing", "--python", base, env], check=True)
    subprocess.run([UV, "pip", "sync", "--python", os.path.join(env, "bin", "python"), "--require-hashes", "--index-url", "https://pypi.org/simple", LOCK], check=True)
    m = manifest(env)
    json.dump(dict(lock_sha256=hashlib.sha256(open(LOCK, "rb").read()).hexdigest(), packages=m), open(os.path.join(env, "MANIFEST.json"), "w"), ensure_ascii=False, indent=1)
    subprocess.run(["chmod", "-R", "a-w", env], check=True)
    print("built:", env, len(m), "packages")
    return env


def check(root="/var/tmp"):
    """Folder present, hash in its name matches the lock file, MANIFEST present, read-only, every pre-installed package can be found
    (torch's CUDA part is not imported), and no simulator is installed. Returns True when all hold."""
    env = env_dir(root)
    ok = True

    def say(k, v):
        nonlocal ok
        ok &= bool(v)
        print(("ok " if v else "BAD"), k)
    folder = Path(env)
    say("environment owned by this user " + env, owned_folder(folder))
    if not ok:
        return False
    try:
        recorded = json.loads((folder / "MANIFEST.json").read_bytes())
        say("agent lock matches manifest", isinstance(recorded, dict) and
            recorded.get("lock_sha256") == hashlib.sha256(Path(LOCK).read_bytes()).hexdigest())
        say("read-only environment", all(not p.stat().st_mode & 0o222 for p in (folder, folder / "lib")))
        interpreter = (folder / "bin/python").resolve(strict=True)
        say("self-contained interpreter", interpreter.is_relative_to(folder.resolve() / "python"))
    except (OSError, ValueError, RuntimeError) as exc:
        say(str(exc), False)
    if not ok:
        return False
    mods = "matplotlib numpy cv2 PIL scipy cvxpy imageio joblib networkx numba pandas rtree skimage sklearn shapely sympy transforms3d trimesh torch torchvision".split()
    r = subprocess.run([os.path.join(env, "bin", "python"), "-I", "-c", "import importlib.util,sys\nbad=[m for m in sys.argv[1:] if not importlib.util.find_spec(m)]\nprint(bad)"] + mods, capture_output=True, text=True)
    say("every pre-installed package found " + r.stdout.strip(), r.returncode == 0 and r.stdout.strip() == "[]")
    for bad in ("mujoco", "pybullet"):
        r = subprocess.run([os.path.join(env, "bin", "python"), "-I", "-c", f"import importlib.util;print(importlib.util.find_spec('{bad}') is None)"], capture_output=True, text=True)
        say(f"not installed: {bad}", r.stdout.strip() == "True")
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build or check the agent Python environment")
    parser.add_argument("action", choices=("build", "check"), default="build", nargs="?")
    parser.add_argument("--root", default="/var/tmp")
    args = parser.parse_args()
    if args.action == "build":
        build(os.path.abspath(args.root))
    sys.exit(0 if check(os.path.abspath(args.root)) else 1)
