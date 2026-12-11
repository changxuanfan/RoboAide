"""The pre-installed Python environment the model's code runs in (run_code): build it once per host, check it before use.
Needs `uv` (https://docs.astral.sh/uv/); downloads about 6 GB (it includes PyTorch's CUDA build).

    .venv/bin/python roboaide/harness/run_code/env.py build [--root /var/tmp]
    .venv/bin/python roboaide/harness/run_code/env.py check

- Where: <root>/pyenv-<first 12 hex digits of the lock file's sha256>. A neutral path on purpose: the sandbox can see the interpreter's
  path, so it must not contain a user name or the project's name. On this host systemd-tmpfiles cleans /tmp after 30 days but has no
  time-based rule for /var/tmp (/usr/lib/tmpfiles.d/tmp.conf, looked up 2026-11-27); `check` verifies the folder is still there and
  its hash matches, and `build` rebuilds it when it is not.
- The interpreter is the environment's own (CPython PYTHON, python-build-standalone through uv, in <env>/python), so the folder does
  not depend on the host's Python and nothing outside it has to be shown to the sandbox for it.
- Installed from PyPI (on Linux x86_64 torch is PyTorch's official CUDA build); `uv pip sync --require-hashes` checks every file
  against requirements.lock.
- After the build MANIFEST.json is written (name, version, licence fields and licence file paths of every package) and the whole
  folder is made read-only (chmod -R a-w).
The scheme follows RoboTeam's scripts/release/build_policy_env.py.
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LOCK = os.path.join(HERE, "requirements.lock")
UV = shutil.which("uv") or os.path.expanduser("~/.local/bin/uv")
PYTHON = "3.13"             # the version requirements.lock was compiled for (uv pip compile --python-version)


def env_dir(root="/var/tmp"):
    h = hashlib.sha256(open(LOCK, "rb").read()).hexdigest()[:12]
    return os.path.join(root, "pyenv-" + h)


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


def build(argv):
    root = argv[argv.index("--root") + 1] if "--root" in argv else "/var/tmp"
    env = env_dir(root)
    if os.path.exists(os.path.join(env, "MANIFEST.json")):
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


def check():
    """Folder present, hash in its name matches the lock file, MANIFEST present, read-only, every pre-installed package can be found
    (torch's CUDA part is not imported), and no simulator is installed. Returns True when all hold."""
    env = env_dir()
    ok = True

    def say(k, v):
        nonlocal ok
        ok &= bool(v)
        print(("ok " if v else "BAD"), k)
    say("folder exists " + env, os.path.isdir(env))
    say("MANIFEST.json exists", os.path.exists(os.path.join(env, "MANIFEST.json")))
    say("folder read-only (not writable even by the owner)", not os.access(env, os.W_OK) and not (os.stat(os.path.join(env, "lib")).st_mode & 0o222))
    mods = "matplotlib numpy cv2 PIL scipy cvxpy imageio joblib networkx numba pandas rtree skimage sklearn shapely sympy transforms3d trimesh torch torchvision".split()
    r = subprocess.run([os.path.join(env, "bin", "python"), "-c", "import importlib.util,sys\nbad=[m for m in sys.argv[1:] if not importlib.util.find_spec(m)]\nprint(bad)"] + mods, capture_output=True, text=True)
    say("every pre-installed package found " + r.stdout.strip(), r.returncode == 0 and r.stdout.strip() == "[]")
    for bad in ("mujoco", "pybullet"):
        r = subprocess.run([os.path.join(env, "bin", "python"), "-c", f"import importlib.util;print(importlib.util.find_spec('{bad}') is None)"], capture_output=True, text=True)
        say(f"not installed: {bad}", r.stdout.strip() == "True")
    return ok


if __name__ == "__main__":
    if sys.argv[1:2] == ["check"]:
        sys.exit(0 if check() else 1)
    build([a for a in sys.argv[1:] if a != "build"])
