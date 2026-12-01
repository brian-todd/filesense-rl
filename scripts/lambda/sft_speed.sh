#!/usr/bin/env bash
# SFT speed with and without gradient checkpointing, on every GPU: STEPS optimizer steps
# each (default 10) at the run's batch, printing each step's tok/s and peak memory. A run
# that runs out of memory says so and the next one still starts. From the repository root:
#
#   MODEL=google/gemma-4-E2B-it bash scripts/lambda/sft_speed.sh
#
# Settings from the environment: MODEL, GPUS, STEPS, SFT_BATCH, SFT_MAX_LENGTH (as run.sh).
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
source scripts/lambda/lib.sh

DATA=/data/projects/filesense-rl
MODEL=${MODEL:-google/gemma-4-E2B-it}
GPUS=${GPUS:-$(nvidia-smi -L | wc -l)}
STEPS=${STEPS:-10}
SFT_BATCH=${SFT_BATCH:-$(( 32 / GPUS * GPUS ))}
SFT_MAX_LENGTH=${SFT_MAX_LENGTH:-16384}
OUT=$DATA/checkpoints/speed-$(date +%Y%m%d-%H%M%S)
say "SFT speed on $GPUS GPU(s), $STEPS steps x $SFT_BATCH examples -> $OUT"
for mode in gradient-checkpointing no-gradient-checkpointing; do
  say "== --$mode"
  uv run python -m torch.distributed.run --standalone --nproc-per-node "$GPUS" -m train.sft \
    --model "$MODEL" --out "$OUT/$mode" --max-steps "$STEPS" --warmup 1 --log-every 1 \
    --grad-accum $((SFT_BATCH / GPUS)) --max-length "$SFT_MAX_LENGTH" "--$mode" 2>&1 \
    | stamp | tee "$OUT-$mode.log" \
    | grep -E ':[0-9]{2} (step |tokenized|loaded)|OutOfMemory|out of memory' || true
done
say "SPEED DONE: logs in $OUT-*.log"
