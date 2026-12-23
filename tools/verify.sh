#!/usr/bin/env bash
# No live model requests. Keep all test recordings in a fresh temporary directory.
set -euo pipefail
cd "$(dirname "$0")/.."
release=false
if [[ $# == 1 && $1 == --release ]]; then
    release=true
elif (( $# )); then
    echo "Usage: ./ra verify [--release]" >&2
    exit 2
fi
bash tools/setup.sh --check
unset PYTHONHOME PYTHONPATH
export PATH="$(pwd -P)/.venv/bin:$PATH"
export PYTHONNOUSERSITE=1 MUJOCO_GL=disable OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
python tools/rebuild_catalog.py --check
python tools/smoke_catalog.py
python -IB workshop/tests/test_tools.py
python -m roboaide.harness validate services --public
if $release; then
    python tools/check_visual_assets.py --release
fi
python accelerators/check_collision.py
for engine in rm official; do
    python -m pytest -q --strict-config --strict-markers --physics-engine "$engine"
    python -m pytest -q --physics-engine "$engine" tests/scenes/s03/native_wind_window.py
    if $release; then
        python -m pytest -q -m stress --physics-engine "$engine"
        python -m tests.robot_grasp_check --engine "$engine"
        python -IB tools/check_contact_response.py --engine "$engine"
    fi
    python -m roboaide.harness.offline record S02-02 --script examples/turn.json \
        --runs "$work" --run-id "$engine" --engine "$engine" --threads 4
    python -m roboaide.harness review "$work/$engine"
done
cmp "$work/rm/motion.bin" "$work/official/motion.bin"
echo "Both engines passed and recorded identical motion."
