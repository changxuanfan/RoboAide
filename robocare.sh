#!/usr/bin/env bash
set -eu
cd "$(dirname "$(readlink -f "$0")")"
export PYTHONPATH="$PWD"
if [[ $# == 0 ]]; then set -- --help; fi
case ${1:-} in
    catalog)
        shift
        if [[ -x .runtime/venv/bin/python ]]; then exec .runtime/venv/bin/python -m robocare.catalog "$@"; fi
        exec python3 -m robocare.catalog "$@" ;;
    setup) shift; exec bash tools/setup.sh "$@" ;;
    verify) shift; exec bash tools/verify.sh "$@" ;;
    login)
        shift
        if [[ ${1:-} == --isolated ]]; then
            shift
            export CODEX_HOME="$PWD/.cache/model_tools/codex"
            mkdir -p -m 700 "$CODEX_HOME"
        fi
        exec codex login "$@" ;;
    help|-h|--help)
        echo "Browse without installing the simulator with ./robocare.sh catalog --show S02-10"
        echo "Install with ./robocare.sh setup (editor options: ./robocare.sh setup --help)"
        echo "Once signed in, start all 120 tasks with ./robocare.sh run --live (uses model credits)"
        echo "Optional diagnostics: ./robocare.sh doctor, ./robocare.sh plan, ./robocare.sh check"
        echo "For physics without cameras, run ./robocare.sh setup --minimal"
        echo "Sign in if needed with ./robocare.sh login [--isolated] [--device-auth] (docs/codex.md)"
        if [[ ! -x .runtime/venv/bin/python ]]; then exit 0; fi
        set -- --help ;;
esac
if [[ ! -x .runtime/venv/bin/python ]]; then
    echo 'Start with ./robocare.sh setup (see docs/install.md).' >&2
    exit 1
fi
case $1 in
    doctor) [[ $# == 1 ]] || { echo "Usage: ./robocare.sh doctor" >&2; exit 2; }; exec .runtime/venv/bin/python tools/doctor.py ;;
    build-lumen) shift; exec .runtime/venv/bin/python tools/lumen_library.py "$@" ;;
    setup-lumen) shift; exec .runtime/venv/bin/python -m tools.setup_lumen "$@" ;;
esac
exec .runtime/venv/bin/python -u tools/suite.py "$@"
