"""Build an isolated Python 3.13/Linux development wheel from the pinned input kit."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEPS = ("ccd", "qhull", "tinyxml2", "tinyobjloader", "miniz", "lodepng", "marchingcubecpp")


def download(inputs):
    """Download the public source archives, validating each before making it available."""
    lock = json.loads((HERE / "lock.json").read_text())
    inputs.mkdir(parents=True, exist_ok=True)
    for name, url in lock["urls"].items():
        dest = inputs / name
        if dest.exists():
            if hashlib.sha256(dest.read_bytes()).hexdigest() != lock["sha256"][name]:
                raise ValueError(f"Unexpected cached input {name}")
            continue
        with tempfile.TemporaryDirectory(dir=inputs) as tmp:
            path = Path(tmp) / name
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--proto",
                    "=https",
                    "--retry",
                    "3",
                    "--max-time",
                    "300",
                    "--output",
                    path,
                    url,
                ],
                check=True,
            )
            if hashlib.sha256(path.read_bytes()).hexdigest() != lock["sha256"][name]:
                raise ValueError(f"Unexpected download {name}")
            path.rename(dest)


def build(inputs, out, arm, jobs, native_only, sysroot):
    config = json.loads((HERE / "lock.json").read_text())
    out.mkdir(parents=True, exist_ok=False)
    for name, expected in config["sha256"].items():
        path = (HERE if name.endswith(".patch") else inputs) / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected input {name}")
        if path.parent == inputs:
            with tarfile.open(path) as archive:
                archive.extractall(out / "sources", filter="data")
                package = name.removesuffix(".tar.gz")
                if package in (*DEPS, "mujoco"):
                    (folder,) = {Path(m.name).parts[0] for m in archive.getmembers()}
                    (out / "sources" / folder).rename(out / "sources" / package)
    src = out / "sources"
    if arm == "RM":
        subprocess.run(["patch", "-p1", "--fuzz=0", "-i", HERE / "A-to-RM.patch"], cwd=src / "mujoco", check=True)
        for name, expected in config["patched"].items():
            if hashlib.sha256((src / "mujoco/src/engine" / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Unexpected patched file {name}")
        # Limit cross-file optimization to the engine. Keep the Python bindings,
        # plugins, dependency archives and the stock control build unchanged.
        with (src / "mujoco/CMakeLists.txt").open("a") as cmake:
            print(
                f"""
find_program(ROBOCARE_LLD ld.lld-20)
if(ROBOCARE_LLD AND CMAKE_C_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  message(STATUS "RM engine: ThinLTO with ${{ROBOCARE_LLD}}")
  target_compile_options(mujoco PRIVATE -flto=thin -fno-semantic-interposition)
  # ThinLTO's private symbol suffixes depend on the checkout path. Drop
  # those before computing the build ID, keeping the exported dynamic API.
  target_link_options(mujoco PRIVATE "-fuse-ld=${{ROBOCARE_LLD}}" -Wl,--thinlto-jobs={jobs} -Wl,--strip-all)
else()
  message(STATUS "RM engine: standard link (install lld-20 with Clang 20 for ThinLTO)")
endif()
""",
                file=cmake,
            )
    # No relaxed floating-point semantics, no inherited global CPU targeting.
    # Engine diagnostics contain __FILE__. Keep them useful without
    # embedding a local checkout path in the native batch fingerprint.
    flags = f"-O3 -DNDEBUG -fno-fast-math -ffp-contract=off -ffile-prefix-map={out}=."
    common = [
        "-DCMAKE_POLICY_VERSION_MINIMUM=3.16",
        "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
        "-DBUILD_TESTING=OFF",
        "-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF",
        "-DMUJOCO_HARDEN=OFF",
    ]
    if sysroot:
        common.append(f"-DCMAKE_SYSROOT={sysroot.resolve()}")
    native = out / "native"
    subprocess.run(
        [
            "cmake",
            "-S",
            src / "mujoco",
            "-B",
            native,
            "-GNinja",
            *common,
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_BUILD_RPATH_USE_ORIGIN=ON",
            "-DCMAKE_C_FLAGS_RELEASE=" + flags,
            "-DCMAKE_CXX_FLAGS_RELEASE=" + flags,
            "-DMUJOCO_ENABLE_AVX=ON",
            "-DMUJOCO_ENABLE_AVX_INTRINSICS=ON",
            "-DMUJOCO_ENABLE_LTO=OFF",
            "-DMUJOCO_BUILD_EXAMPLES=OFF",
            "-DMUJOCO_BUILD_TESTS=OFF",
            "-DMUJOCO_BUILD_SIMULATE=OFF",
            "-DMUJOCO_BUILD_STUDIO=OFF",
            "-DMUJOCO_WITH_USD=OFF",
            "-DMUJOCO_USE_FILAMENT=OFF",
            "-DTINYOBJLOADER_WITH_PYTHON=OFF",
            "-DBUILD_EXAMPLES=OFF",
            "-DBUILD_FUZZERS=OFF",
            *[f"-DFETCHCONTENT_SOURCE_DIR_{dep.upper()}={src / dep}" for dep in DEPS],
        ],
        check=True,
    )
    subprocess.run(["cmake", "--build", native, f"-j{jobs}"], check=True)
    if native_only:
        return
    sdk = out / "sdk"
    shutil.copytree(src / "mujoco/include", sdk / "include")
    library = "libmujoco.so." + config["version"]
    shutil.copyfile(native / "lib" / library, sdk / library)
    (sdk / "libmujoco.so").symlink_to(library)
    core = src / ("mujoco_core-" + config["version"])
    project = core / "pyproject.toml"
    base = config["version"]
    project.write_text(project.read_text().replace(f'version = "{base}"', f'version = "{base}+robocare.{arm.lower()}"'))
    with (core / "mujoco/CMakeLists.txt").open("a") as cmake:
        for target in ("_simulate", "platform_ui_adapter", "libmujoco_simulate"):
            print(f"\ntarget_compile_definitions({target} PRIVATE GLFW_INCLUDE_NONE)", file=cmake)
    common = [arg for arg in common if not arg.startswith("-DCMAKE_SYSROOT=")]
    flags = [
        "-GNinja",
        *common,
        "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
        "-DGLFW_BUILD_X11=OFF",
        "-DGLFW_BUILD_WAYLAND=OFF",
        f"-DCMAKE_JOB_POOLS=compilepool={jobs}",
        "-DCMAKE_JOB_POOL_COMPILE=compilepool",
    ]
    for key, glob in [
        ("ABSEIL-CPP", "abseil-cpp-*"),
        ("EIGEN", "eigen-*"),
        ("PYBIND11", "pybind11-*"),
        ("GLFW3", "glfw-*"),
        ("LODEPNG", "lodepng"),
    ]:
        (dep,) = src.glob(glob)
        flags.append(f"-DFETCHCONTENT_SOURCE_DIR_{key}={dep}")
    env = dict(
        os.environ,
        MUJOCO_PATH=str(sdk),
        MUJOCO_PLUGIN_PATH=str(native / "lib/mujoco_plugin"),
        MUJOCO_CMAKE_ARGS=" ".join(flags),
    )
    subprocess.run(
        [sys.executable, "setup.py", "bdist_wheel", "--dist-dir", out / "dist"], cwd=core, check=True, env=env
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", choices=["A", "RM"], required=True)
    parser.add_argument("-j", type=int, default=8)
    parser.add_argument("--sysroot", type=Path)
    parser.add_argument("--fetch", action="store_true", help="download missing pinned public inputs")
    parser.add_argument("--native-only", action="store_true")
    args = parser.parse_args()
    if args.j < 1 or any(c.isspace() for c in str(args.out.resolve())):
        parser.error("Use a positive job count and a build path without spaces")
    if args.fetch:
        download(args.inputs.resolve())
    build(args.inputs.resolve(), args.out.resolve(), args.arm, args.j, args.native_only, args.sysroot)
