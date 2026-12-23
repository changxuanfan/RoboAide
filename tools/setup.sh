#!/usr/bin/env bash
# Install in a clean checkout. No sudo, model login or model requests.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$(pwd -P)
mode=${1:-}
offline=false
case ${UV_OFFLINE:-} in 1|true|yes) offline=true ;; esac
case $mode in
    -h|--help) echo "Usage: ./ra setup [--check]    See docs/install.md"; exit 0 ;;
    ""|--check) ;;
    *) echo "Unknown option: $mode" >&2; exit 2 ;;
esac
(( $# <= 1 )) || exit 2

fail() { echo "RoboAide: $*" >&2; exit 1; }
[[ $(uname -sm) == "Linux x86_64" ]] || fail "Linux x86-64 is required."
grep -qw avx /proc/cpuinfo || fail "RM requires AVX."
[[ "$root" != *[[:space:]]* ]] || fail "Choose a checkout path without whitespace."
[[ $EUID != 0 ]] || fail "Run as an unprivileged user."
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV UV_PROJECT_ENVIRONMENT UV_PYTHON_INSTALL_DIR
unset CFLAGS CPPFLAGS CXXFLAGS LDFLAGS
export PYTHONNOUSERSITE=1 MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for dir in .venv .python .rm assets third_party .cache build; do
    [[ ! -L $dir ]] || fail "$dir is a symbolic link. Start in a fresh checkout."
done
export PATH="$root/.cache/bootstrap/bin:$root/.venv/bin:$PATH"
py=$root/.venv/bin/python
policy=roboaide/harness/run_code/env.py
/usr/bin/python3 -I -c 'import ctypes; ctypes.CDLL("libseccomp.so.2")' ||
    fail "The agent worker needs /usr/bin/python3 and libseccomp2. See docs/install.md."

if [[ -d .rm ]]; then
    [[ -s .rm/build.sha256 ]] || fail "Incomplete .rm. Use a fresh checkout."
    sha256sum --quiet -c .rm/build.sha256 || fail "Native inputs or binaries changed. Rebuild in a fresh checkout."
fi
if [[ "$mode" != --check ]]; then
    tools=()
    if $offline; then
        export PIP_NO_INDEX=1
    else
        tools+=(git curl)
    fi
    if [[ ! -d .rm ]]; then
        export CC=clang-20 CXX="$root/accelerators/rm/clang++.sh"
        tools+=("$CC" clang++-20 "$CXX" patch)
        if ! command -v ld.lld-20 >/dev/null; then
            echo "Warning: lld-20 not found. Standard linking changes the RM build identity and may reduce speed." >&2
        fi
    fi
    for tool in "${tools[@]}"; do
        command -v "$tool" >/dev/null || fail "Missing $tool. See docs/install.md."
    done
    if [[ ! -d .rm ]]; then
        printf '#include <vector>\nint main() { std::vector<int> v{1}; return v[0]; }\n' |
            "$CXX" -x c++ - -x none -o /dev/null || fail "Check the Clang 20 and libc++ development packages in docs/install.md."
    fi
    # Pin the Python distribution as well as the Python version.
    if [[ "$(uv --version 2>/dev/null || :)" != "uv 0.13.7 "* ]]; then
        ! $offline || fail "Install uv 0.13.7 before offline setup."
        mkdir -p .cache/bootstrap/bin
        archive=$(mktemp "$root/.cache/bootstrap/uv.XXXXXXXX")
        trap 'rm -f -- "$archive"' EXIT
        curl --fail --location --proto '=https' --retry 3 --retry-all-errors --max-time 300 \
            -o "$archive" https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz
        echo "c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83  $archive" | sha256sum --quiet -c -
        tar -xzf "$archive" -C .cache/bootstrap/bin --strip-components=1 uv-x86_64-unknown-linux-gnu/uv
        rm -f -- "$archive"
        trap - EXIT
        hash -r
    fi
    if [[ ! -x $py ]]; then
        [[ ! -e .venv ]] || fail "Incomplete .venv. Use a fresh checkout."
        uv python install 3.13.18 --install-dir "$root/.python" --no-bin
        uv venv --python "$root/.python/cpython-3.13.18-linux-x86_64-gnu/bin/python3.13" .venv
    fi
fi

[[ -x $py ]] || fail "Run ./ra setup first."
"$py" -c 'import sys, pathlib
root = pathlib.Path.cwd()
if (sys.version_info[:3] != (3, 13, 18) or pathlib.Path(sys.prefix) != root / ".venv"
        or not pathlib.Path(sys.base_prefix).resolve().is_relative_to(root / ".python")):
    sys.exit("Expected the checkout-local Python. Start in a fresh clone.")'

if [[ "$mode" != --check ]]; then
    uv pip install --python "$py" --only-binary :all: --require-hashes \
        --find-links "${WHEELHOUSE:-https://download.pytorch.org/whl/cpu/torch/}" -r requirements-lock.txt
    if [[ ! -d .rm ]]; then
        mkdir -p .cache
        work=$(mktemp -d "$root/.cache/build.XXXXXXXX")
        trap 'rm -rf -- "$work"' EXIT
        inputs=()
        if ! $offline; then
            # The builder already retries HTTP errors. Include interrupted TLS connections.
            printf 'retry-all-errors\nconnect-timeout = 20\n' > "$work/.curlrc"
            inputs+=(--fetch)
        fi
        # A random build path in MuJoCo's __FILE__ strings changes the recording's engine fingerprint.
        map="-ffile-prefix-map=$work/build=."
        CURL_HOME="$work" CFLAGS="$map" CXXFLAGS="$map" SOURCE_DATE_EPOCH=946684800 \
            "$py" accelerators/rm/build.py .cache/rm "$work/build" --arm RM "${inputs[@]}" -j "${JOBS:-4}"
        "$py" accelerators/install.py "$work"/build/dist/mujoco_core-*.whl
        cp "$work"/build/dist/mujoco_core-*.whl .rm/
        if grep -q '^ROBOAIDE_LLD:FILEPATH=/' "$work/build/native/CMakeCache.txt"; then
            echo ThinLTO > .rm/link-mode
        else
            echo standard > .rm/link-mode
        fi
        {
            sha256sum accelerators/rm/{build.py,clang++.sh,lock.json,A-to-RM.patch} accelerators/devices/{build.py,dispatch.pyx,motors.pxi} \
                roboaide/physics/_accelerated*.so
            find .rm/mujoco -type f -name '*.so*' -print0 | sort -z | xargs -0 sha256sum
        } > .rm/build.sha256
    fi
    UV_LINK_MODE=copy "$py" "$policy" build
    if $offline; then
        version=$("$py" -c 'from roboaide.paths import pack_release; print(pack_release()["version"])')
        "$py" -u -m roboaide.harness fetch --assets-only --assets-from ".cache/assets/$version"
    else
        "$py" -u -m roboaide.harness fetch
    fi
else
    "$py" "$policy" check
fi

if [[ -f .rm/link-mode ]]; then
    echo "RM link mode: $(cat .rm/link-mode)"
fi
"$py" -m pip check
"$py" -c 'import sys
from roboaide.resident.body_model import prepare_anny
prepare_anny(check_only=sys.argv[1] == "--check")' "$mode"
"$py" -m roboaide.catalog --check
"$py" -m roboaide.harness fetch --check
for engine in rm official; do
    "$py" -c 'import sys
from roboaide.acceleration import configure
print(configure(sys.argv[1]))' "$engine"
done
"$py" -c 'import imageio_ffmpeg; print("FFmpeg", imageio_ffmpeg.get_ffmpeg_version())'
"$py" - <<'PYTHON'
import tempfile
from roboaide.harness.run_code import run_code

with tempfile.TemporaryDirectory() as workspace:
    result = run_code("print(6 * 7)", workspace)
if not result["ok"] or result["stdout"].strip() != "42":
    raise SystemExit(f"Agent Python worker failed. Check Linux sandbox support. {result}")
PYTHON
if [[ $mode != --check ]]; then
    ln -sfn ../../ra .venv/bin/roboaide
fi
echo "Ready. Run ./ra verify for the engine tests or ./ra plan for the Codex task list."
