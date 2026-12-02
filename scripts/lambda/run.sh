#!/usr/bin/env bash
# The full 0.5B run on every GPU: base eval, SFT (about one epoch), eval, GRPO, eval,
# then summary.md. Start it detached with nohup (CHECKLIST.md). From the repository root:
#
#   bash scripts/lambda/run.sh [OUT]      # OUT: an earlier run's dir, to resume it
#
# Settings can be overridden from the environment (defaults below). A step covers
# SFT_BATCH examples in SFT (grad-accum = SFT_BATCH / GPUS) and GPUS x 2 prompt
# groups of 4 completions in GRPO.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
source scripts/lambda/lib.sh

DATA=/data/projects/filesense-rl
MODEL=${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}  # or Qwen/Qwen3.5-0.8B, google/gemma-4-E2B-it
if ! docker info >/dev/null 2>&1; then
  echo "Docker isn't usable as $USER: if setup added you to the docker group, log out (and" >&2
  echo "tmux kill-server), then log in again. See CHECKLIST.md, Troubleshooting." >&2
  exit 1
fi
GPUS=${GPUS:-$(nvidia-smi -L | wc -l)}
SFT_BATCH=${SFT_BATCH:-$(( 32 / GPUS * GPUS ))}  # 32, or the nearest multiple of GPUS below it
SFT_STEPS=${SFT_STEPS:-320}     # ~10.3k examples of <= 16k tokens / 32 = about one epoch
GRPO_STEPS=${GRPO_STEPS:-100}
GRPO_TASKS=${GRPO_TASKS:-1024}
SFT_MAX_LENGTH=${SFT_MAX_LENGTH:-16384}  # tokens; 12288 if long examples run out of memory
SFT_CHECKPOINTING=${SFT_CHECKPOINTING:-1}  # 0: keep activations (faster, more memory)
SFT_CHECKPOINT_ABOVE=${SFT_CHECKPOINT_ABOVE:-0}  # checkpoint only passes over N tokens (0: all)
SFT_BATCH_TOKENS=${SFT_BATCH_TOKENS:-0}  # group examples into passes of <= N padded tokens
BASE_EVAL=${BASE_EVAL:-1}        # 0: skip evaluating the untrained model
EVAL_EXTRA=${EVAL_EXTRA:-}       # more eval.report args, e.g. "--max-new-tokens 512"
EVAL_LIMIT=${EVAL_LIMIT:-}       # first N tasks of each eval set (default: all)
(( SFT_BATCH % GPUS == 0 )) || { echo "SFT_BATCH ($SFT_BATCH) must divide by GPUS ($GPUS)" >&2; exit 1; }

if [ -n "${1:-}" ]; then
  OUT=$1
  resume=(--resume)
else
  OUT=$DATA/checkpoints/run-$(date +%Y%m%d-%H%M%S)
  resume=()
fi
say "run on $GPUS GPU(s) -> $OUT"
say "SFT $SFT_STEPS steps x $SFT_BATCH examples; GRPO $GRPO_STEPS steps on $GRPO_TASKS tasks"
limit=()
[ -n "$EVAL_LIMIT" ] && limit=(--eval-limit "$EVAL_LIMIT")
base=()
[ "$BASE_EVAL" = 0 ] && base=(--no-base-eval)
sft_extra="--max-length $SFT_MAX_LENGTH --log-every 10"
[ "$SFT_CHECKPOINTING" = 0 ] && sft_extra+=" --no-gradient-checkpointing"
sft_extra+=" --checkpoint-above $SFT_CHECKPOINT_ABOVE --batch-tokens $SFT_BATCH_TOKENS"
uv run python -m train.small --model "$MODEL" --gpus "$GPUS" --out "$OUT" "${resume[@]}" "${limit[@]}" \
  "${base[@]}" --eval-extra "$EVAL_EXTRA" \
  --sft-steps "$SFT_STEPS" --sft-grad-accum $((SFT_BATCH / GPUS)) --grpo-steps "$GRPO_STEPS" \
  --sft-extra "$sft_extra" \
  --grpo-extra "--tasks $GRPO_TASKS --max-prompt-tokens 12288 --max-completion 768" \
  2>&1 | stamp | tee -a "$OUT.log"
say "RUN OK: $OUT"
