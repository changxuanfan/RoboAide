#!/usr/bin/env bash
# No live model requests. Keep all test recordings in a fresh temporary directory.
set -euo pipefail
cd "$(dirname "$0")/.."
bash tools/setup.sh --check
unset PYTHONHOME PYTHONPATH
export PATH="$(pwd -P)/.venv/bin:$PATH"
export PYTHONNOUSERSITE=1 MUJOCO_GL=disable OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
python -m roboaide.harness validate services --public
python accelerators/check_collision.py
for engine in rm official; do
    python -m pytest -q --strict-config --strict-markers --physics-engine "$engine"
    python -m pytest -q --physics-engine "$engine" tests/scenes/s03/native_wind_window.py
    python -m roboaide.harness.offline record D02-01 --script examples/turn.json \
        --runs "$work" --run-id "$engine" --engine "$engine" --threads 4
    python -m roboaide.harness review "$work/$engine"
done
cmp "$work/rm/motion.bin" "$work/official/motion.bin"
echo "Both engines passed and recorded identical motion."
