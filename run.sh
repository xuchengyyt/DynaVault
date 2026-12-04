#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${DYNAVAULT_PYTHON:-$root/.venv/bin/python}" "$root/training/amp_world/play.py" "$@"
