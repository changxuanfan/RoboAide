"""Build the optional HOME scheduler locally with Cython 3 and setuptools."""

from pathlib import Path

from Cython.Build import cythonize
from setuptools import Extension, setup

if not Path("benchmark/home/bindings.py").is_file():
    raise SystemExit("Run from the RoboCare checkout root.")
# Omit path-dependent compiler debug sections from the fingerprinted binary.
module = Extension(
    "robocare.physics._accelerated",
    ["accelerators/devices/dispatch.pyx"],
    extra_compile_args=["-O3", "-ffp-contract=off", "-fno-fast-math", "-g0"],
)
setup(
    name="robocare-local-dispatch",
    packages=[],
    package_dir={"robocare": "src/robocare"},
    ext_modules=cythonize([module], language_level=3, build_dir="build/cython"),
)
