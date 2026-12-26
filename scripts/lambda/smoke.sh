#!/usr/bin/env bash
# The whole pipeline at tiny settings, every stage under torchrun: base eval, SFT
# (5 steps, on one-shot and content examples, about a third with thumbnails), eval, GRPO
# (3 steps, saving a checkpoint at step 2), eval. Each eval runs one one-shot task (A) and
# one tool episode (G) per set, replies capped at 256 tokens. From the repository root:
#
#   bash scripts/lambda/smoke.sh [GPUS]    # default 2
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
source scripts/lambda/lib.sh

DATA=/data/projects/filesense-rl
MODEL=${MODEL:-Qwen/Qwen3.5-0.8B}  # or Qwen/Qwen3.5-2B
if ! docker info >/dev/null 2>&1; then
  echo "Docker isn't usable as $USER: if setup added you to the docker group, log out (and" >&2
  echo "tmux kill-server), then log in again. See CHECKLIST.md, Troubleshooting." >&2
  exit 1
fi
GPUS=${1:-2}
[ -d "$DATA/sft/seed0-life9100-template1800-v5" ] || {
  echo "the SFT build is missing; copy it first (CHECKLIST.md step 4)" >&2
  exit 1
}
OUT=$DATA/checkpoints/smoke-$(date +%Y%m%d-%H%M%S)
say "smoke test on $GPUS GPU(s) -> $OUT"
uv run python -m train.small --model "$MODEL" --gpus "$GPUS" --out "$OUT" \
  --eval-limit 2 --eval-extra "--families A,G --max-new-tokens 256" \
  --sft-steps 5 --sft-grad-accum 2 --grpo-steps 3 \
  --sft-extra "--families A,G,I --limit 64 --log-every 1" \
  --grpo-extra "--tasks 64 --save-every 2" 2>&1 \
  | stamp | tee "$OUT.log"
[ -f "$OUT/grpo/checkpoint-2/adapter_model.safetensors" ] || {
  echo "GRPO saved no checkpoint at step 2 (expected $OUT/grpo/checkpoint-2)" >&2
  exit 1
}
say "SMOKE OK: $OUT"
