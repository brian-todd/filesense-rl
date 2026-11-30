#!/usr/bin/env bash
# The whole pipeline at tiny settings, every stage under torchrun: base eval, SFT
# (5 steps), eval, GRPO (3 steps), eval. About 10 minutes. From the repository root:
#
#   bash scripts/lambda/smoke.sh [GPUS]    # default 2
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."

DATA=/data/projects/filesense-rl
GPUS=${1:-2}
[ -d "$DATA/sft/seed0-life9100-template1800" ] || {
  echo "the SFT build is missing; copy it first (CHECKLIST.md step 4)" >&2
  exit 1
}
OUT=$DATA/checkpoints/smoke-$(date +%Y%m%d-%H%M%S)
echo "smoke test on $GPUS GPU(s) -> $OUT"
uv run python -m train.small --gpus "$GPUS" --out "$OUT" \
  --eval-limit 4 --sft-steps 5 --sft-grad-accum 2 --grpo-steps 3 \
  --sft-extra "--limit 64 --log-every 1" --grpo-extra "--tasks 64" 2>&1 | tee "$OUT.log"
echo "SMOKE OK: $OUT"
