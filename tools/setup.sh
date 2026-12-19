#!/usr/bin/env bash
# Install into a clean source checkout. No sudo, model login or model requests.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$(pwd -P)
case ${1:-} in
    -h|--help) echo "Usage: bash tools/setup.sh [--check|--lumen-only|--with-blender]    See docs/install.md"; exit 0 ;;
    ""|--check|--lumen-only|--with-blender) ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
esac
(( $# <= 1 )) || exit 2

# A machine with an installed native library only needs the UE runtime inputs.
# A fresh authoring checkout still needs bpy for conversion of the source assets.
if [[ -z ${1:-} && -f out/lumen-library/library.json ]]; then
    set -- --lumen-only
fi

fail() { echo "RoboAide: $*" >&2; exit 1; }
[[ $(uname -sm) == "Linux x86_64" ]] || fail "Linux x86-64 is required."
grep -qw avx /proc/cpuinfo || fail "RM requires AVX."
[[ "$root" != *[[:space:]]* ]] || fail "Choose a checkout path without whitespace."
[[ $EUID != 0 ]] || fail "Run as an unprivileged user."
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV UV_PROJECT_ENVIRONMENT UV_PYTHON_INSTALL_DIR
export PYTHONNOUSERSITE=1 MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PATH="$root/.venv/bin:$PATH"
for dir in .venv .python .rm assets third_party .cache build; do
    [[ ! -L $dir ]] || fail "$dir is a symbolic link. Start in a fresh checkout."
done
py=$root/.venv/bin/python
policy=roboaide/harness/run_code/env.py
if [[ ${1:-} != --check ]]; then
    export CC=clang-20 CXX="$root/accelerators/rm/clang++.sh"
    if ! command -v uv >/dev/null; then
        if [[ ! -x .cache/bootstrap/bin/uv ]]; then
            python3 -m venv .cache/bootstrap
            .cache/bootstrap/bin/python -m pip install --only-binary :all: uv==0.13.7
        fi
        export PATH="$root/.cache/bootstrap/bin:$PATH"
    fi
    tools=(uv git curl patch)
    if [[ ! -d .rm ]]; then tools+=("$CC" clang++-20 "$CXX"); fi
    for tool in "${tools[@]}"; do
        command -v "$tool" >/dev/null || fail "Missing $tool. See docs/install.md."
    done
    if [[ ! -x $py ]]; then
        [[ ! -e .venv ]] || fail "Incomplete .venv. Use a fresh checkout."
        uv python install 3.13.18 --install-dir "$root/.python" --no-bin
        uv venv --seed --python "$root/.python/cpython-3.13.18-linux-x86_64-gnu/bin/python3.13" .venv
    fi
fi

[[ -x $py ]] || fail "Run bash tools/setup.sh first."
"$py" -c 'import sys, pathlib
root = pathlib.Path.cwd()
if (sys.version_info[:3] != (3, 13, 18) or pathlib.Path(sys.prefix) != root / ".venv"
        or not pathlib.Path(sys.base_prefix).resolve().is_relative_to(root / ".python")):
    sys.exit("Expected the checkout-local Python. Start in a fresh clone.")'

if [[ -f .rm/build.sha256 ]]; then
    sha256sum --quiet -c .rm/build.sha256 || fail "Native sources or scheduler changed. Rebuild in a fresh checkout."
fi
if [[ ${1:-} != --check ]]; then
    if [[ ${1:-} == --lumen-only ]]; then
        grep -v '^bpy==' requirements-lock.txt | uv pip install --python "$py" --only-binary :all: -r -
    else
        uv pip install --python "$py" --only-binary :all: -r requirements-lock.txt
    fi
    if [[ ! -d .rm ]]; then
        mkdir -p .cache
        work=$(mktemp -d "$root/.cache/build.XXXXXXXX")
        trap 'rm -rf -- "$work"' EXIT
        "$py" accelerators/rm/build.py .cache/rm "$work/build" --arm RM --fetch -j "${JOBS:-4}"
        "$py" accelerators/install.py "$work"/build/dist/mujoco_core-*.whl
        cp "$work"/build/dist/mujoco_core-*.whl .rm/
        sha256sum accelerators/rm/{build.py,clang++.sh,lock.json,A-to-RM.patch} accelerators/devices/{build.py,dispatch.pyx} \
            roboaide/physics/_accelerated*.so > .rm/build.sha256
    fi
    UV_LINK_MODE=copy "$py" "$policy" build
    if [[ ${1:-} == --lumen-only ]]; then
        "$py" -u -m roboaide.harness fetch --lumen-only
        touch .venv/.lumen-only
    else
        "$py" -u -m roboaide.harness fetch
        rm -f .venv/.lumen-only
    fi
else
    "$py" "$policy" check
fi

"$py" -m pip check
"$py" -m roboaide.catalog --check
fetch_args=(--check)
if [[ -f .venv/.lumen-only ]]; then fetch_args+=(--lumen-only); fi
"$py" -m roboaide.harness fetch "${fetch_args[@]}"
for engine in rm official; do
    "$py" -c 'import sys
from roboaide.acceleration import configure
print(configure(sys.argv[1]))' "$engine"
done
"$py" -c 'import imageio_ffmpeg; print("FFmpeg", imageio_ffmpeg.get_ffmpeg_version())'
if [[ ! -f .venv/.lumen-only ]]; then
    "$py" -c 'import bpy; print("Blender", bpy.app.version_string)'
fi
"$py" - <<'PYTHON'
import tempfile
from roboaide.harness.run_code import run_code

with tempfile.TemporaryDirectory() as workspace:
    result = run_code("print(6 * 7)", workspace)
if not result["ok"] or result["stdout"].strip() != "42":
    raise SystemExit(f"Agent Python worker failed. Check Linux sandbox support. {result}")
PYTHON
if [[ ${1:-} != --check ]]; then
    ln -sfn ../../ra .venv/bin/roboaide
fi
echo "Ready. Run ./ra verify for the engine tests or ./ra plan for the Codex task list."
