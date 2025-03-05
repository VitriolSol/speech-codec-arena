#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$HERE/src:${PYTHONPATH:-}"
python -m arena run --config "$HERE/configs/arena.yaml"
