# Training on a Lambda instance

Lambda bills per minute from launch until the instance is **terminated** (idle time
counts; shutting down from inside does not stop billing). Terminating deletes the
instance's disk, so copy results back first, or keep the data root on a persistent
filesystem. Everything not needing the GPUs is done before launch.

`MODEL` picks the model for setup, the smoke test, and the run:
`Qwen/Qwen2.5-0.5B-Instruct` (the default, text only), `Qwen/Qwen3.5-0.8B` (with image
peeks; its linear-attention layers use flash-linear-attention's Triton kernels), or
`google/gemma-4-E2B-it`. Use GPUs with at least 40 GB each for Gemma (A6000, L40S,
A100, H100).

Measured on 2 A6000s (2026-12-01, the 0.5B model): setup 5 min, smoke test 6 min, SFT
~16k tokens/s, GRPO ~50 s/step, eval ~7 s per task per GPU. Gemma 4 E2B has about 4x the
compute per token: size its run from its smoke test.

## 0. Before launch (dev machine)

- All changes committed: the code is copied from `HEAD`.
- `rm -f ~/.ssh/known_hosts_lambda`: a new instance has a new host key, and IPs get reused.
- `ssh-add ~/.ssh/lambda_cloud` if Claude runs commands over SSH (the key has a passphrase).
- Optional: a persistent filesystem (Lambda console, Storage), **in the region of the
  instance**; it can only be attached at launch.

## 1. Launch

Image: **Lambda Stack 24.04** (driver 580+, Docker included). Key: the one in
`~/.ssh/lambda_cloud`. Then put the instance's public IP in `~/.ssh/config`:

```
Host lambda
  HostName <instance IP>
  User ubuntu
  IdentityFile ~/.ssh/lambda_cloud
  IdentitiesOnly yes
  UserKnownHostsFile ~/.ssh/known_hosts_lambda
  StrictHostKeyChecking accept-new
  ServerAliveInterval 60
```

The public IP shows once the instance passes its health checks (a few minutes).
First check: `ssh lambda nvidia-smi` (driver 580 or newer, top right).

## 2. Copy the code

```sh
git archive --format=tar HEAD | ssh lambda 'mkdir -p ~/filesense-rl && tar -x -C ~/filesense-rl'
```

## 3. Set up (about 5 min)

```sh
ssh lambda
cd ~/filesense-rl && MODEL=google/gemma-4-E2B-it bash scripts/lambda/setup.sh
```

Run it as `ubuntu`, never with `sudo`. It stops at the first failed check (driver, torch
on the GPUs, NCCL, Docker). If it ends with "NEXT: ... docker group",
log out and log in again before anything else.

## 4. Copy the data (dev machine; about 200 MB)

```sh
cd /data/projects/filesense-rl && rsync -aP --relative \
  sft/seed0-life9100-template1800-v4 cache/content lambda:/data/projects/filesense-rl/
```

The eval sets aren't copied: `train.small` makes them (deterministic, a few seconds).

## 5. Smoke test, on every GPU (dev machine)

Every line of the scripts' output starts with the date and time. Runs start detached
with `nohup`, so they survive a dropped connection or a sleeping laptop; a local terminal (herdr, tmux) only keeps the *local* SSH client alive. Watch the
output with `tail -f` (Ctrl-c stops watching, not the run).

```sh
ssh lambda 'cd ~/filesense-rl && MODEL=google/gemma-4-E2B-it nohup bash scripts/lambda/smoke.sh <GPUs> > ~/smoke.out 2>&1 < /dev/null &'
ssh lambda 'tail -f ~/smoke.out'                                              # ends with SMOKE OK
```

Its SFT `tok/s`, GRPO `step_time`, and eval `tasks so far` times size the run.

Optional, about 20 min for Gemma: SFT speed in four setups (10 steps each; see the
script's header). Start the run with the fastest setup that didn't run out of memory,
using the settings the header gives for it.

```sh
ssh lambda 'cd ~/filesense-rl && MODEL=google/gemma-4-E2B-it nohup bash scripts/lambda/sft_speed.sh > ~/speed.out 2>&1 < /dev/null &'
ssh lambda 'tail -f ~/speed.out'                                              # ends with SPEED DONE
```

## 6. The run (dev machine)

```sh
ssh lambda 'cd ~/filesense-rl && MODEL=google/gemma-4-E2B-it SFT_STEPS=<n> GRPO_STEPS=<n> EVAL_LIMIT=<n> nohup bash scripts/lambda/run.sh > ~/run.out 2>&1 < /dev/null &'
ssh lambda 'tail -f ~/run.out'                                                # ends with RUN OK
```

Settings (environment): `MODEL`, `GPUS` (all), `SFT_BATCH` (32, or the nearest multiple
of `GPUS`), `SFT_STEPS` (320 = about one epoch), `GRPO_STEPS` (100), `GRPO_TASKS` (1024),
`EVAL_LIMIT` (all 192 tasks; 26 = 2 per family, the first runs' sets), `SFT_MAX_LENGTH` (16384), `SFT_CHECKPOINTING` (1; 0 is faster but needs more memory), `SFT_CHECKPOINT_ABOVE` (0; N checkpoints only passes over N tokens), `SFT_BATCH_TOKENS` (0; N groups a step's examples into padded passes of up to N tokens), `BASE_EVAL` (1; 0 skips the untrained model's eval), `EVAL_EXTRA` (e.g. `--max-new-tokens 512`). SFT time ≈ steps × 32 × 7,200 tokens ÷
tokens per second.

## 7. Copy results back (dev machine)

```sh
rsync -aP lambda:/data/projects/filesense-rl/checkpoints/ /data/projects/filesense-rl/checkpoints/lambda/
```

Check `summary.md` and the adapters arrived (`ls .../lambda/run-*/{sft,grpo}`).

## 8. Terminate

In the Lambda console (not `shutdown` from inside the instance).

## Quick reference

On the dev machine:

| What | Command |
| --- | --- |
| Log in | `ssh lambda` |
| Follow the output | `ssh lambda 'tail -f ~/run.out'` (or `~/smoke.out`) |
| Progress at a glance | `ssh lambda "grep -aE '(^\|:[0-9]{2} )(== \|step )\|step_time\|tasks so far' ~/run.out \| tail -5"` |
| Still running? | `ssh lambda 'pgrep -af train.small'` (nothing printed: it has ended) |
| Stop the run | `ssh lambda 'pkill -f train.small; pkill -f torch.distributed.run'`, then clear sandboxes (below) |
| Resume it (finished stages kept) | step 6's command with `run.sh /data/projects/filesense-rl/checkpoints/run-<time>` and the new settings |
| GPU use | `ssh lambda nvidia-smi` |
| Disk | `ssh lambda df -h /data/projects/filesense-rl/` |
| Results so far (any time) | step 7's `rsync` |
| New code onto the instance | step 2's `git archive` (overwrites; doesn't delete removed files) |

On the instance:

| What | Command |
| --- | --- |
| Leftover sandboxes after a crash | `cd ~/filesense-rl && uv run filesense sandbox gc` |
| Docker usable? | `docker info >/dev/null && echo ok`; `id -nG` lists `docker` |
| GPUs talking? | `uv run torchrun --standalone --nproc-per-node <N> -m train.dist` |

## Troubleshooting

- **Old driver** (setup stops at the first check): torch 2.15 ships only CUDA 13 builds,
  which need driver 580 or newer, and no older torch has Python 3.15 wheels. Terminate
  and try another instance type or region, or update Lambda Stack
  (`sudo apt-get update && sudo apt-get -y dist-upgrade`, then restart from the
  console; about 10-15 minutes, not tried yet).
- **The GPUs can't talk** (`train.dist` hangs or fails): rerun it with `NCCL_DEBUG=INFO`.
- **Docker permission denied:** log out and in again after setup (a remote tmux session
  started before setup keeps the old groups: `tmux kill-server` first); `id -nG` should
  list `docker`. If it doesn't, `sudo usermod -aG docker ubuntu` and log in again.
- **"no such identity" or "Permission denied (publickey)":** `IdentityFile` must name the
  key chosen at launch (`~/.ssh/lambda_cloud`), and that key loaded (`ssh-add`).
- **Out of GPU memory on long examples:** rerun with `SFT_MAX_LENGTH=12288` (98.5% of
  examples fit; the default is 16384).
