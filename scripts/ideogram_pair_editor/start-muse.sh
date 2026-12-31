#!/usr/bin/env bash
set -euo pipefail
# The same Muse 1.5 target, DFlash-2 assistant and nightly environment as the
# standalone server. Share a 4 GiB KV cache across requests on the 5090.
export MUSE_DFLASH=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
exec /ssd1/projects/vllm/serve_muse15_nightly.sh \
    --max-model-len 32768 --max-num-seqs 16 --max-num-batched-tokens 4096 \
    --limit-mm-per-prompt '{"image":17,"video":0}' \
    --gpu-memory-utilization 0.66 --kv-cache-memory-bytes 4294967296
