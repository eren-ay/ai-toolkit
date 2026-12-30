#!/usr/bin/env bash
# Use the existing private benchmark and renderer. Never publish its inputs.
set -euo pipefail
umask 077
here="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
cd "$here/../../.."
export PAIR_TEST_WORK="${PAIR_TEST_WORK:-$PWD/datasets/character-consistency/pilots/char5-multi/v5/refine/play}"
export R="$(dirname "$PAIR_TEST_WORK")"
export E="$(dirname "$(dirname "$R")")/eval"
for file in "$R"/{models.json,scenes.json,second.py,restore.sh} "$E/render.py"; do
  [[ -f "$file" ]] || { echo "Missing private experiment file $file" >&2; exit 1; }
done
mkdir -p "$PAIR_TEST_WORK/runs"
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3
export PYTHONPATH="$PWD:$here/..:$E:$here"
exec .venv/bin/python -u "$here/service.py"
