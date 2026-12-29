#!/bin/bash
set -eu
cd "$(dirname "$0")"
# Share GPU 1 with SAM under its worker lock. GPU 0 hosts vLLM and Magic Prompt.
export PAIR_SAPIENS_GPU="${PAIR_SAPIENS_GPU:-1}"
exec ../../.venv/bin/python app.py
