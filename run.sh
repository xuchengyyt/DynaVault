#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == "--circuit" ]]; then
    shift
    exec "${DYNAVAULT_PYTHON:-$root/.venv/bin/python}" "$root/training/multi_terrain/simulator.py" --course circuit "$@"
fi
if [[ "${1:-}" == "--bars" ]]; then
    shift
    exec "${DYNAVAULT_PYTHON:-$root/.venv/bin/python}" "$root/training/multi_terrain/simulator.py" --demo-bars "$@"
fi
exec "${DYNAVAULT_PYTHON:-$root/.venv/bin/python}" "$root/training/amp_world/play.py" "$@"
