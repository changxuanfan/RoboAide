#!/usr/bin/env bash
# Source-only checks for the environment in docs/running.md. No login or asset pack needed.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD"
export MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python tools/check_catalog.py
python tools/smoke_catalog.py
python -IB tools/smoke_s02.py
python -m pytest -q --strict-config --strict-markers \
    --ignore=tests/scenes/test_resident_installation.py \
    --ignore=tests/render/test_lumen_bindings.py \
    --ignore=tests/physics/test_portable_objects.py \
    --deselect=tests/scenes/test_scene_hooks.py::SceneHooks::test_child_support_frames_match_the_pose \
    --deselect=tests/scenes/test_scene_hooks.py::SceneHooks::test_home_requester_and_robot_start_in_origin_room
