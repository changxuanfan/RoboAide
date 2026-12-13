"""Home-build cache key: the environment part is an allowlist (benchmark/home/cache.py ENV_KEYS).

With a blocklist, any new per-job variable (a scheduler's job id or flag path) would make every job miss the cache.
Checks: per-job and unrelated variables leave the key's environment unchanged; a listed variable changes it; every ROBOAIDE_* /
MUJOCO_* name the code under roboaide/ and benchmark/ mentions is classified (ENV_KEYS or ENV_NOT_BUILD), so a new variable forces a
decision. No build here.
Run: PYTHONPATH=. .venv/bin/python tests/scenes/home/test_cache_env.py"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from benchmark.home import cache
from tests.helpers import Check

NAME = re.compile(r"\b((?:ROBOAIDE|MUJOCO)_[A-Z0-9_]*[A-Z0-9])\b")


def main():
    c = Check("cache_env")
    base = {"PATH": "/usr/bin", "HOME": "/h"}
    e0 = cache.key_env(base)
    noisy = dict(base, SCHEDULER_JOB_ID="x", ROBOAIDE_UNKNOWN_SETTING="42", MUJOCO_GL="egl")
    c.ok("per-job and unrelated new variables do not change the key's environment", cache.key_env(noisy) == e0, cache.key_env(noisy))
    keys = cache.ENV_KEYS
    cache.ENV_KEYS = ("ROBOAIDE_BUILD_SETTING",)
    try:
        c.ok("a listed variable (one that changes a build) does", cache.key_env(dict(base, ROBOAIDE_BUILD_SETTING="0")) != cache.key_env(base))
    finally:
        cache.ENV_KEYS = keys
    names = set()
    for d in cache.CODE_DIRS:
        for dirpath, _, files in os.walk(os.path.join(ROOT, d)):
            for f in files:
                if f.endswith(".py"):
                    names |= set(NAME.findall(open(os.path.join(dirpath, f), errors="replace").read()))
    loose = sorted(n for n in names if n not in cache.ENV_KEYS and n not in cache.ENV_NOT_BUILD)
    c.ok("every ROBOAIDE_* / MUJOCO_* name in the code is classified (ENV_KEYS or ENV_NOT_BUILD)", not loose, loose)
    c.done()


if __name__ == "__main__":
    main()
