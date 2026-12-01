#!/usr/bin/env bash
# Set up a fresh Lambda instance for FileSense training (see CHECKLIST.md). From the
# repository root:
#
#   bash scripts/lambda/setup.sh [/lambda/nfs/<filesystem>]
#
# With a persistent filesystem, the data root lives on it (checkpoints survive
# termination). Checks come first and the script stops at the first failure, so a bad
# driver or Docker costs a minute, not a run. Safe to run again.
#
# FILESENSE_SETUP_TEST=1 skips the GPU and Docker steps and the train packages (for
# testing this script in a container without GPUs).
set -euo pipefail

DATA=/data/projects/filesense-rl
FS=${1:-}
MIN_DRIVER=580 # torch 2.15 ships CUDA 13 builds only; CUDA 13 needs the R580 driver
TEST=${FILESENSE_SETUP_TEST:-0}
SUDO=sudo
[ "$(id -u)" = 0 ] && SUDO=""

step() { printf '\n== %s\n' "$*"; }
die() {
  printf '\nSETUP FAILED: %s\n' "$*" >&2
  exit 1
}

cd "$(dirname "$0")/../.."
[ -f pyproject.toml ] && [ -d train ] || die "can't find the repository"
if [ "$(id -u)" = 0 ] && [ "$TEST" != 1 ]; then
  die "run this as your login user (ubuntu), not with sudo: it uses sudo itself where needed"
fi
RELOGIN=0

if [ "$TEST" != 1 ]; then
  step "NVIDIA driver (need >= $MIN_DRIVER)"
  command -v nvidia-smi >/dev/null || die "nvidia-smi not found"
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
  NGPU=$(nvidia-smi -L | wc -l)
  echo "driver $driver; $NGPU GPU(s):"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sort | uniq -c
  [ "${driver%%.*}" -ge "$MIN_DRIVER" ] ||
    die "driver $driver is older than $MIN_DRIVER (torch 2.15 needs CUDA 13); see CHECKLIST.md, 'Old driver'"
fi

step "data root $DATA${FS:+ -> $FS/filesense-rl}"
if [ -n "$FS" ]; then
  [ -d "$FS" ] || die "$FS is not a directory (was the filesystem attached at launch?)"
  if [ -e "$DATA" ] && [ ! -L "$DATA" ]; then
    die "$DATA exists and is not a link; move it aside first"
  fi
  mkdir -p "$FS/filesense-rl"
  $SUDO mkdir -p "$(dirname "$DATA")"
  $SUDO ln -sfn "$FS/filesense-rl" "$DATA"
elif [ ! -w "$DATA" ]; then
  $SUDO mkdir -p "$DATA"
  $SUDO chown "$(id -u):$(id -g)" "$DATA"
fi
mkdir -p "$DATA"/{cache,sft,tasks,checkpoints,eval}
touch "$DATA/.write-test" && rm "$DATA/.write-test" || die "$DATA is not writable"
df -h "$DATA/" | tail -1

step "uv"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv --version

step "Python packages"
if [ "$TEST" = 1 ]; then
  uv sync --frozen
else
  uv sync --frozen --group train
fi
uv run filesense --help >/dev/null

if [ "$TEST" != 1 ]; then
  step "torch sees the GPUs, and one process per GPU can talk (NCCL)"
  uv run python -c "
import torch
assert torch.cuda.is_available(), 'torch cannot see a GPU'
print('torch', torch.__version__, 'CUDA', torch.version.cuda, torch.cuda.device_count(), 'GPU(s)')"
  uv run torchrun --standalone --nproc-per-node "$NGPU" -m train.dist

  step "Docker (sandboxes) and the sandbox image"
  command -v docker >/dev/null || die "docker not found"
  if docker info >/dev/null 2>&1; then
    uv run filesense sandbox build
  else
    $SUDO usermod -aG docker "$USER"
    RELOGIN=1
    echo "added $USER to the docker group"
    sg docker -c "docker info >/dev/null" || die "docker still not usable through the docker group"
    sg docker -c "$(command -v uv) run filesense sandbox build"
  fi

  MODEL=${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}  # or google/gemma-4-E2B-it (9.6 GB)
  step "model weights ($MODEL)"
  uv run python -c "
import sys
from huggingface_hub import snapshot_download
from train.model import HF_CACHE
print(snapshot_download(sys.argv[1], cache_dir=HF_CACHE))" "$MODEL"
fi

command -v tmux >/dev/null || echo "note: tmux is missing ($SUDO apt-get install -y tmux)"

step "data copied from the dev machine (CHECKLIST.md step 4)"
missing=0
for d in sft/seed0-life9100-template1800-v2 cache/content; do  # eval sets: made by train.small
  if [ -e "$DATA/$d" ]; then echo "ok       $d"; else
    echo "missing  $d"
    missing=1
  fi
done
[ "$missing" = 0 ] || echo "copy the missing data before the smoke test"

printf '\nSETUP OK\n'
if [ "$RELOGIN" = 1 ]; then
  printf '\nNEXT: you were added to the docker group. Log out (and quit tmux: tmux kill-server),\n'
  printf 'then log in again before the smoke test; "id -nG" should list docker.\n'
fi
