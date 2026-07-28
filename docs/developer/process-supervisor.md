---
title: "Process Supervisor"
description: "Running several ranks in one container and tying their lifetimes together."
---

## What this is

- A wrapper that runs N copies of one command inside a single container and makes them live and die as a unit.
- Needed because a Megatron cell puts several ranks in one pod, while a container has exactly one entrypoint.
- Zero Miles imports and zero knowledge of what it runs. It is not used in Ray mode, where Ray owns process lifetimes.

## Usage

```bash
python -m miles.utils.workers.process_supervisor \
    --num-subprocesses 8 \
    [--termination-grace-period-seconds 30] \
    -- python train_rank.py --whatever-args
```

- Each subprocess is started in its own session (`setsid`), so its process group covers everything it spawns.
- Each subprocess gets `MILES_SUPERVISOR_SUBPROCESS_INDEX` set to its index in `0..N-1`. The inner command derives its local rank, GPU ids and port offsets from it; nothing else differs between subprocesses.
- stdout and stderr are inherited, so all subprocesses share the container log stream. Telling ranks apart is the inner command's job.

## Lifetime contract

- The first subprocess to exit — for any reason, including exit code 0 — takes down the rest: SIGTERM to every process group, SIGKILL after the grace period.
- The supervisor then exits with that subprocess's exit code, or `128 + signal` if it was killed by a signal. Whichever event starts the shutdown — an exit or a signal we received — fixes the exit code; later ones do not change it. Within a single wakeup exits are collected before signals are handled, so a subprocess that had already exited wins the exit code over a signal that arrived first. `waitpid` does not report simultaneous exits in the order they happened, so among subprocesses reaped together a failing code is reported in preference to a zero.
- Descendants of a subprocess that has already exited get the same grace period: the supervisor keeps waiting while any of its process groups is non-empty, and only then escalates and leaves.
- Exit code 0 is not special-cased. A supervised worker is an RPC server that never returns, so any exit is a failure; under `restartPolicy: Always` exiting 0 restarts the pod just the same.
- On exit the supervisor SIGKILLs every subprocess group it still tracks, as a backstop against a descendant outliving it and holding GPU memory. It does not re-check afterwards, so this is best effort: a group it is not allowed to signal, or one whose members left it, is not covered. See the limitation below.

## Container PID 1 duties

- SIGTERM and SIGINT get explicit handlers — PID 1 ignores signals that only have a default disposition — and every delivery is forwarded to every subprocess group. Standard signals do not queue, so two arrivals of the same signal close together may reach the handler once and be forwarded once. If one of them is what started the shutdown, the supervisor exits `128 + signal`.
- Set `--termination-grace-period-seconds` below the pod's `terminationGracePeriodSeconds`, so ranks get SIGKILLed by the supervisor rather than by the kubelet. A rank killed without notice leaves its peers blocked in a collective until the NCCL timeout.
- Orphans reparented onto PID 1 are reaped by a `waitpid(-1)` loop, so zombies cannot accumulate. Reaping an unknown pid is not treated as a subprocess exit.
- A subprocess exit starts the shutdown by forwarding SIGTERM once. Every later *graceful* broadcast carries a signal the supervisor actually received, so a worker cleaning up after SIGINT is not then hit with a SIGTERM nobody sent. The grace-period escalation and the backstop sweep are the exceptions: both broadcast SIGKILL on the supervisor's own initiative.
- Signals are handled in the order Python delivers them to the handlers, which for signals arriving well apart is the order they arrived. Two signals pending at the same instant — including two that arrived apart but became pending together while the mask was held during startup — have no defined delivery order, so which one fixes the exit code is undefined too.

## Known limitation

<Warning>

A process that leaves its group — by calling `setsid` or `setpgid` — will **not** be killed: it survives the supervisor and keeps whatever GPU memory it holds. Megatron ranks and their dataloader workers do not do this, and installing a child subreaper to cover the case is not worth the complexity.

</Warning>
