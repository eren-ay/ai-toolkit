#!/usr/bin/env bash
set -euo pipefail
# The same Muse 1.5 target, DFlash-2 assistant and nightly environment as the
# standalone server. Reserve room for the shared Magic Prompt encoder on the 5090.
export MUSE_DFLASH=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
exec /ssd1/projects/vllm/serve_muse15_nightly.sh \
    --max-num-batched-tokens 1024 --gpu-memory-utilization 0.66 --kv-cache-memory-bytes 1342177280
