#!/usr/bin/env bash
# SFT speed in four setups, on every GPU: STEPS optimizer steps each (default 10) at the
# run's batch, printing each step's tok/s, padding, and peak memory. A setup that runs
# out of memory says so and the next one still starts. From the repository root:
#
#   MODEL=google/gemma-4-E2B-it bash scripts/lambda/sft_speed.sh
#
# The setups (each maps to run.sh settings):
#   checkpointing   every pass recomputes its activations (the default)
#   none            no checkpointing                       SFT_CHECKPOINTING=0
#   long-only       checkpointing above 6k tokens only     SFT_CHECKPOINT_ABOVE=6144
#   batched         passes of up to 16k padded tokens,     SFT_BATCH_TOKENS=16384
#                   checkpointing above 6k tokens           SFT_CHECKPOINT_ABOVE=6144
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
declare -A SETUPS=(
  [checkpointing]=""
  [none]="--no-gradient-checkpointing"
  [long-only]="--checkpoint-above 6144"
  [batched]="--batch-tokens 16384 --checkpoint-above 6144"
)
say "SFT speed on $GPUS GPU(s), $STEPS steps x $SFT_BATCH examples -> $OUT"
for name in checkpointing none long-only batched; do
  say "== $name: ${SETUPS[$name]:-(defaults)}"
  # shellcheck disable=SC2086  # the setup's flags split into words
  uv run python -m torch.distributed.run --standalone --nproc-per-node "$GPUS" -m train.sft \
    --model "$MODEL" --out "$OUT/$name" --max-steps "$STEPS" --warmup 1 --log-every 1 \
    --grad-accum $((SFT_BATCH / GPUS)) --max-length "$SFT_MAX_LENGTH" ${SETUPS[$name]} 2>&1 \
    | stamp | tee "$OUT-$name.log" \
    | grep -E ':[0-9]{2} (step |tokenized|loaded)|OutOfMemory|out of memory' || true
done
say "SPEED DONE: logs in $OUT-*.log"
