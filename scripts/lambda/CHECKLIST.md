# Training on a Lambda instance

Lambda bills per minute from launch until the instance is **terminated** (idle time
counts; shutting down from inside does not stop billing). Terminating deletes the
instance's disk, so copy results back first, or keep the data root on a persistent
filesystem. Everything not needing the GPUs is done before launch.

Rough times: setup 5 min, data copy 1-2 min, smoke test 10 min, the full 0.5B run
about 1-2 hours on 8 GPUs (GRPO's speed is the unknown: check it after a few steps).

## 0. Before launch (dev machine)

- All changes committed: the code is copied from `HEAD`.
- Optional: a persistent filesystem (Lambda console, Storage), **in the region of the
  instance**; it can only be attached at launch. It keeps checkpoints if the instance
  goes away, and the data and packages for a later trip.

## 1. Launch

Pick the instance (8 GPUs for the full run; the smoke test uses 2 of them), attach the
filesystem if any, and add the instance to `~/.ssh/config`:

```
Host lambda
  HostName <instance IP>
  User ubuntu
  IdentityFile ~/.ssh/lambda_cloud
```

## 2. Copy the code

```sh
git archive --format=tar HEAD | ssh lambda 'mkdir -p ~/filesense-rl && tar -x -C ~/filesense-rl'
```

## 3. Set up

```sh
ssh lambda
cd ~/filesense-rl && bash scripts/lambda/setup.sh          # or: ... setup.sh /lambda/nfs/<filesystem>
```

It stops at the first failed check (driver >= 580, torch on the GPUs, the GPUs talking
over NCCL, Docker). If it added you to the docker group, log out and in again.

## 4. Copy the data (dev machine; about 200 MB)

```sh
cd /data/projects/filesense-rl && rsync -aP --relative \
  sft/seed0-life9100-template1800-v2 cache/content lambda:/data/projects/filesense-rl/
```

The eval sets aren't copied: `train.small` makes them (deterministic, a few seconds).

## 5. Smoke test (about 10 min)

```sh
ssh lambda
cd ~/filesense-rl && bash scripts/lambda/smoke.sh 2      # ends with SMOKE OK
```

## 6. The run, in tmux

```sh
ssh lambda
tmux new -s fs                                  # detach: Ctrl-b d; back: tmux attach -t fs
cd ~/filesense-rl && bash scripts/lambda/run.sh    # ends with RUN OK
```

Settings come from the environment: `GPUS`, `SFT_BATCH` (32), `SFT_STEPS` (320, about
one epoch), `GRPO_STEPS` (100), `GRPO_TASKS` (1024), `EVAL_LIMIT` (all). To follow it from the dev machine:
`ssh lambda 'tail -f /data/projects/filesense-rl/checkpoints/run-*.log'`.

When GRPO starts, look at its seconds per step. If 100 steps would take too long, stop
it (Ctrl-c) and resume with fewer; finished stages are kept:

```sh
GRPO_STEPS=40 bash scripts/lambda/run.sh /data/projects/filesense-rl/checkpoints/run-<time>
```

## 7. Copy results back (dev machine)

```sh
rsync -aP lambda:/data/projects/filesense-rl/checkpoints/ /data/projects/filesense-rl/checkpoints/lambda/
```

Check `summary.md` and the adapters arrived before the next step.

## 8. Terminate

In the Lambda console (not `shutdown` from inside the instance).

## Troubleshooting

- **Old driver** (setup stops at the first check): torch 2.15 ships only CUDA 13 builds,
  which need driver 580 or newer, and no older torch has Python 3.15 wheels. Either
  terminate and try another instance type or region, or update Lambda Stack
  (`sudo apt-get update && sudo apt-get -y dist-upgrade`, then restart from the
  console; about 10-15 minutes, not tried yet).
- **The GPUs can't talk** (`train.dist` hangs or fails): rerun it with
  `NCCL_DEBUG=INFO uv run torchrun --standalone --nproc-per-node <N> -m train.dist`.
- **Docker permission denied:** after setup adds you to the docker group, log out, quit
  tmux (`tmux kill-server`: a tmux started earlier keeps the old groups), and log in
  again; `id -nG` should list `docker`. If it doesn't, `sudo usermod -aG docker ubuntu`
  and log in again. Run setup as `ubuntu`, never with `sudo`.
- **Leftover sandbox containers** after a crash: `uv run filesense sandbox gc`.
