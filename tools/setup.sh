#!/usr/bin/env bash
# Run as a regular user. Only --install-system invokes sudo.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$(pwd -P)
mode=
source_dir=
offline=false
case ${UV_OFFLINE:-} in 1|true|yes) offline=true ;; esac
minimal=false
install_system=false
unreal=()
engine_input=
usage() {
    cat <<'HELP'
Usage: ./robocare.sh setup [--install-system] [--assets-from FOLDER_OR_URL]
                           [--minimal | --ue-dir DIR | --ue-zip FILE] [--accept-ue-eula]
       ./robocare.sh setup --check

Use an existing Unreal 5.9 editor or build pinned source after accepting Epic's EULA.
  --ue-dir DIR       Editor installation containing Engine/
  --ue-zip FILE      Official Linux editor ZIP, installed under .runtime/unreal/
  --accept-ue-eula   Confirm acceptance of https://www.unrealengine.com/eula
  --minimal          Install physics and agent tools without Unreal
  --install-system   Install Ubuntu 24.04 packages via sudo apt-get (excludes GPU drivers)
  --check            Verify the current installation without downloads
HELP
}
if [[ $# == 1 && ${1:-} == --check ]]; then mode=--check; shift; fi
while (( $# )); do
    case $1 in
        -h|--help) usage; exit 0 ;;
        --minimal) minimal=true ;;
        --install-system) install_system=true ;;
        --accept-ue-eula) unreal+=("$1") ;;
        --ue-dir|--ue-zip|--assets-from)
            [[ $# -ge 2 && -n ${2:-} && ${2:-} != --* ]] || { usage >&2; exit 2; }
            if [[ $1 == --assets-from ]]; then
                [[ -z $source_dir ]] || { usage >&2; exit 2; }
                source_dir=$2
            else
                [[ -z $engine_input ]] || { usage >&2; exit 2; }
                engine_input=$1
                unreal+=("$1" "$2")
            fi
            shift ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done
if $minimal && (( ${#unreal[@]} )); then usage >&2; exit 2; fi
if $offline && $install_system; then usage >&2; exit 2; fi

fail() { echo "RoboCare: $*" >&2; exit 1; }
[[ $(uname -sm) == "Linux x86_64" ]] || fail "Linux x86-64 is required."
grep -qw avx /proc/cpuinfo || fail "RM requires AVX."
[[ "$root" != *[[:space:]]* ]] || fail "Choose a checkout path without whitespace."
[[ $EUID != 0 ]] || fail "Run as an unprivileged user."
exec 9<"$root"
if [[ $mode == --check ]]; then
    flock -sn 9 || fail "An installation is active in this checkout."
else
    flock -xn 9 || fail "Another installation or check is active in this checkout."
fi
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV UV_PROJECT_ENVIRONMENT UV_PYTHON_INSTALL_DIR
unset CFLAGS CPPFLAGS CXXFLAGS LDFLAGS
export PYTHONNOUSERSITE=1 MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for dir in .runtime .runtime/unreal .runtime/venv .runtime/python .runtime/mujoco assets third_party .cache build; do
    [[ ! -L $dir ]] || fail "$dir is a symbolic link. Start in a fresh checkout."
done
export UV_CACHE_DIR="$root/.cache/uv" PIP_CACHE_DIR="$root/.cache/pip"
if $install_system; then
    grep -qx 'ID=ubuntu' /etc/os-release && grep -qx 'VERSION_ID="24.04"' /etc/os-release ||
        fail "Automatic system package installation supports Ubuntu 24.04. See docs/install.md."
    mapfile -t packages < tools/requirements/ubuntu-24.04.txt
    sudo apt-get update
    sudo apt-get install -y -- "${packages[@]}"
fi
export PATH="$root/.cache/bootstrap/bin:$root/.runtime/venv/bin:$PATH"
py=$root/.runtime/venv/bin/python
policy=robocare/harness/run_code/env.py
/usr/bin/python3 -I -c 'import ctypes; ctypes.CDLL("libseccomp.so.2")' ||
    fail "The agent worker needs /usr/bin/python3 and libseccomp2. See docs/install.md."

if [[ -d .runtime/mujoco ]]; then
    [[ -s .runtime/mujoco/build.sha256 ]] || fail "Incomplete .runtime/mujoco. Use a fresh checkout."
    sha256sum --quiet -c .runtime/mujoco/build.sha256 || fail "Native inputs or binaries changed. Rebuild in a fresh checkout."
fi
if [[ "$mode" != --check ]]; then
    # Fail before installing Python or compiling RM when the pack is unavailable.
    # The normal fetch still verifies every byte before publishing assets/.
    source_dir=$(/usr/bin/python3 -I - "$source_dir" "$offline" <<'PYTHON'
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

source, offline = sys.argv[1:]
release = json.loads(Path("robocare/data/asset_release.json").read_bytes())
version = release["version"]
if offline == "true":
    source = source or f".cache/assets/{version}"
    if urlparse(source).scheme:
        sys.exit("Use a local folder for offline setup.")
if not Path("assets/manifest.json").is_file():
    if not source and "<" in release["hf_dataset_url"]:
        sys.exit(f"Pack {version} is not published. Run ./robocare.sh setup --assets-from FOLDER_OR_URL with matching shards.")
    if source and urlparse(source).scheme not in ("http", "https", "file"):
        for part in release["shards"]:
            path = Path(source) / part["file"]
            if not path.is_file() or path.stat().st_size != part["bytes"]:
                sys.exit(f"Missing or incomplete shard for {version} at {path}")
    if not source:
        # A local cached release remains usable when the upstream tag is offline.
        from urllib.error import HTTPError, URLError
        from urllib.request import Request, urlopen

        cache = Path(".cache/assets") / version
        missing = next((r for r in release["shards"] if not (cache / r["file"]).is_file()
                        or (cache / r["file"]).stat().st_size != r["bytes"]), None)
        if missing:
            url = release["hf_dataset_url"].rstrip("/") + "/" + missing["file"]
            try:
                with urlopen(Request(url, headers={"Range": "bytes=0-0"}), timeout=15) as response:
                    if not response.read(1):
                        sys.exit(f"Empty asset response for {version}. Check the release or use --assets-from.")
            except HTTPError as error:
                if error.code in (401, 403, 404, 410):
                    sys.exit(f"Cannot access asset pack {version} (HTTP {error.code}). Check the release or use --assets-from.")
                print("Asset preflight inconclusive. The downloader will retry.", file=sys.stderr)
            except (URLError, TimeoutError):
                print("Asset preflight unavailable. The downloader will retry.", file=sys.stderr)
print(source)
PYTHON
    )
    tools=()
    if $offline; then
        export PIP_NO_INDEX=1
    else
        tools+=(git curl)
    fi
    if [[ ! -d .runtime/mujoco ]]; then
        export CC=clang-20 CXX="$root/accelerators/rm/clang++.sh"
        tools+=("$CC" clang++-20 "$CXX" patch)
        if ! command -v ld.lld-20 >/dev/null; then
            echo "Warning: lld-20 not found. Standard linking changes the RM build identity and may reduce speed." >&2
        fi
    fi
    for tool in "${tools[@]}"; do
        command -v "$tool" >/dev/null || fail "Missing $tool. See docs/install.md."
    done
    if [[ ! -d .runtime/mujoco ]]; then
        printf '#include <vector>\nint main() { std::vector<int> v{1}; return v[0]; }\n' |
            "$CXX" -x c++ - -x none -o /dev/null || fail "Check the Clang 20 and libc++ development packages in docs/install.md."
    fi
    # Pin the Python distribution as well as the Python version.
    if ! $minimal; then
        if $offline; then unreal+=(--offline); fi
        editor=$(/usr/bin/python3 -I tools/unreal.py "${unreal[@]}")
    fi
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
        [[ ! -e .runtime/venv ]] || fail "Incomplete .runtime/venv. Use a fresh checkout."
        uv python install 3.13.18 --install-dir "$root/.runtime/python" --no-bin
        uv venv --python "$root/.runtime/python/cpython-3.13.18-linux-x86_64-gnu/bin/python3.13" .runtime/venv
    fi
fi

[[ -x $py ]] || fail "Run ./robocare.sh setup first."
"$py" -c 'import sys, pathlib
root = pathlib.Path.cwd()
if (sys.version_info[:3] != (3, 13, 18) or pathlib.Path(sys.prefix) != root / ".runtime/venv"
        or not pathlib.Path(sys.base_prefix).resolve().is_relative_to(root / ".runtime/python")):
    sys.exit("Expected the checkout-local Python. Start in a fresh clone.")'

if [[ "$mode" != --check ]]; then
    # This separate environment shares no packages or build outputs with RM.
    UV_LINK_MODE=copy "$py" "$policy" build &
    worker_install=$!
    asset_install=
    work=
    # End the background installers first, or a failed step would wait for the whole download.
    # Both publish their result only when it is complete.
    cleanup() {
        local job
        for job in $worker_install $asset_install; do
            pkill -TERM -P "$job" 2>/dev/null || true
            kill -TERM "$job" 2>/dev/null || true
        done
        for job in $worker_install $asset_install; do
            wait "$job" || true
        done
        # This checkout is locked, so an unfinished extraction here is ours.
        rm -rf -- "${work:-}" "$root"/.robocare-fetch-*
    }
    trap cleanup EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    uv pip install --python "$py" --only-binary :all: --require-hashes \
        --find-links "${WHEELHOUSE:-https://download.pytorch.org/whl/cpu/torch/}" -r tools/requirements/lock.txt
    # Make checkout sources importable in isolated Python subprocesses as well.
    "$py" -I - <<'PYTHON'
from pathlib import Path
import sysconfig

site = Path(sysconfig.get_path("purelib"))
(site / "robocare.pth").write_text(str(Path.cwd()) + "\n", encoding="utf-8")
PYTHON
    fetch=()
    if [[ -n "$source_dir" ]]; then fetch+=(--assets-from "$source_dir"); fi
    "$py" -u -m robocare.harness fetch --assets-only "${fetch[@]}" &
    asset_install=$!
    if [[ ! -d .runtime/mujoco ]]; then
        mkdir -p .cache
        work=$(mktemp -d "$root/.cache/build.XXXXXXXX")
        inputs=()
        if ! $offline; then
            # The builder already retries HTTP errors. Include interrupted TLS connections.
            printf 'retry-all-errors\nconnect-timeout = 20\n' > "$work/.curlrc"
            inputs+=(--fetch)
        fi
        JOBS=$("$py" -c 'from robocare.cores import build_jobs, usable_cores
import sys
n = sys.argv[1] or str(build_jobs())
if not n.isascii() or not n.isdecimal() or not 1 <= int(n) <= usable_cores():
    sys.exit(f"JOBS must be between 1 and {usable_cores()}")
print(int(n))' "${JOBS:-}")
        echo "Building RM with $JOBS parallel jobs"
        # A random build path in MuJoCo's __FILE__ strings changes the recording's engine fingerprint.
        map="-ffile-prefix-map=$work/build=."
        CURL_HOME="$work" CFLAGS="$map" CXXFLAGS="$map" SOURCE_DATE_EPOCH=946684800 \
            "$py" accelerators/rm/build.py .cache/rm "$work/build" --arm RM "${inputs[@]}" -j "$JOBS"
        link_mode=standard
        if grep -q '^ROBOCARE_LLD:FILEPATH=/' "$work/build/native/CMakeCache.txt"; then link_mode=ThinLTO; fi
        "$py" accelerators/install.py --link-mode "$link_mode" "$work"/build/dist/mujoco_core-*.whl
    fi
    wait "$worker_install"
    wait "$asset_install"
    worker_install= asset_install=
    cleanup
    trap - EXIT INT TERM
    if ! $offline; then "$py" -u -m robocare.harness fetch; fi
else
    "$py" "$policy" check
fi

if [[ -f .runtime/mujoco/link-mode ]]; then
    echo "RM link mode: $(cat .runtime/mujoco/link-mode)"
fi
"$py" -m pip check
"$py" -c 'import sys
from robocare.resident.body_model import prepare_anny
prepare_anny(check_only=sys.argv[1] == "--check")' "$mode"
"$py" -m robocare.catalog --check
"$py" -m robocare.harness fetch --check
for engine in rm official; do
    "$py" -c 'import sys
from robocare.acceleration import configure
engine = configure(sys.argv[1])
if engine["core"].partition("+")[0] != "4.2.0":
    raise SystemExit(f"Expected MuJoCo 4.2.0, found {engine}. Install in a fresh checkout.")
print(engine)' "$engine"
done
"$py" -c 'import imageio_ffmpeg; print("FFmpeg", imageio_ffmpeg.get_ffmpeg_version())'
"$py" -m robocare.harness.run_code.robot "$mode"
"$py" - <<'PYTHON'
import tempfile

from robocare.harness.run_code import run_code, check_runtime
from robocare.harness.run_code.robot import ROBOTS

for robot in ROBOTS:
    check_runtime(robot)
with tempfile.TemporaryDirectory() as workspace:
    result = run_code("print(6 * 7)", workspace)
if not result["ok"] or result["stdout"].strip() != "42":
    raise SystemExit(f"Agent Python worker failed. Check Linux sandbox support. {result}")
PYTHON
if [[ $mode != --check ]]; then
    ln -sfn ../../../robocare.sh .runtime/venv/bin/robocare
fi
if [[ $mode != --check ]] && ! $minimal; then
    if [[ $editor == source ]]; then
        "$py" -u -m tools.warmup --build-source
    else
        "$py" -u -m tools.warmup "$editor"
    fi
elif [[ $mode == --check && -e .cache/unreal/cameras.json ]]; then
    "$py" -u -m tools.warmup --check
fi
if $minimal || [[ ! -e .cache/unreal/cameras.json ]]; then
    echo "Physics and agent tools ready. Run ./robocare.sh setup for cameras and Lumen warmup."
else
    echo "Physics and Lumen cameras ready. Once signed in, ./robocare.sh run --live starts all 120 tasks and uses model credits."
fi
