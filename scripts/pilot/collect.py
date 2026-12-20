"""Collect paired branches at the student's failure points for one task (pilot W2), or whole episodes from reset.

Paired (default). For each seed the student runs from reset until a repair program's trigger first fires (the
student commits to a wrong grasp, or for a guided program picks the object up anywhere but over the destination).
That state is snapshotted and every branch restarts from it:
  - one branch per repair program (the program acts, hands back, may act again; the student does the rest),
  - "student": the student alone, replanning with fresh noise (D_ref: same start, only who acts differs). With
    --student-tries K the student is resampled with new noise until it first succeeds, at most K times (round 3:
    branches student, student_r1, ...). Try 0 keeps the noise seed every program branch starts with, so the paired
    execution gain (program success minus student try-0 success) shares their random numbers.
Each branch is saved from the trigger step to the episode end: images, state, action, who acted, success.

From reset (--from-reset self). Each seed's layout runs from its initial state, at most --tries times with
new noise until the first success. "self" is the student alone (the rejection-sampling self-imitation baseline);
the programs' triggers are watched, not acted on, and the first trigger step is recorded so the stretch after it can
be cut out later. A program name starts monitoring at reset. Rows go to reset.<arms>.<shard>.jsonl (paired rows to results.<shard>.jsonl): one log per job and shard,
so a self job and a guided3 job can share the directory.

--save-images success keeps images only for successful branches and the first --keep-failures failures of each arm
(the rest keep actors, state and action): round 3 would otherwise write about 0.2 MB per frame of failed branches.

Restarts (a retried queue job) carry on where the shard's log stops: seeds it already has are skipped, from reset a
seed's remaining tries are run, and the failure counts of --save-images are restored, so the rows and images are
those of one uninterrupted run (up to EGL rendering, which is not bit-exact). A line cut short by a crash is dropped.
The log is locked while a process writes it: a second process on the same shard stops instead of writing duplicates.

    python scripts/pilot/collect.py --ckpt $DATA_ROOT/checkpoints/pretrained/pi05_libero_finetuned_v044 \
        --suite libero_spatial_swap --task 3 --seeds $(seq 0 49) --programs retarget3 guided3 --out $DATA_ROOT/outputs/pilot/collect --shard 0/6
"""

import argparse
import collections
import fcntl
import json
import os
import time
from pathlib import Path

import numpy as np

from aprpt.core.registry import build
from aprpt.core.types import CkptRef, TaskSpec
from aprpt.programs.retarget import PROGRAMS
from aprpt.programs.runtime import STUDENT

IMAGES = ("observation.images.image", "observation.images.image2")
RESAMPLE = 10**7  # noise seed step between student tries, far from every branch seed of other seeds and steps


def rollout(env, policy, obs, program, max_steps: int, watch: dict | None = None) -> dict:
    """Run from the current state to the end of the episode; `program` (or None) acts whenever it is active.
    `watch`: programs whose triggers are only checked; the step each first fires at is returned."""
    frames = {k: [] for k in (*IMAGES, "observation.state", "action")}
    actors, queue, active, success, fired = [], [], None, False, {}
    while env.t < max_steps:
        for name, probe in (watch or {}).items():
            if name not in fired and probe.trigger(obs, env):
                fired[name] = env.t
        if program is not None and active is None and program.trigger(obs, env):
            active = program
        action = active.act(obs, env) if active is not None else None
        if action is not None:
            actor, queue = program.name, []
        else:
            active = None
            if not queue:
                queue = list(policy.act(obs))
            action, actor = queue.pop(0), STUDENT
        for k in (*IMAGES, "observation.state"):
            frames[k].append(obs[k])
        frames["action"].append(np.asarray(action, np.float32))
        actors.append(actor)
        out = env.step(action)
        obs, success = out.obs, success or out.success
        if out.done:
            break
    stacked = {k: np.stack(v) if v else np.zeros((0,)) for k, v in frames.items()}
    return {"frames": stacked, "actors": np.array(actors), "success": success, "end": env.t, "fired": fired}


class Saver:
    """Writes branches as npz; with images="success", failed branches beyond the first few per arm lose their images."""

    def __init__(self, out_dir: Path, images: str, keep_failures: int):
        self.out_dir, self.images, self.keep = out_dir, images, keep_failures
        self.failures: collections.Counter[str] = collections.Counter()

    def __call__(self, name: str, arm: str, frames: dict, actors: np.ndarray, success: bool) -> bool:
        full = self.images == "all" or success or self.failures[arm] < self.keep
        if not success:
            self.failures[arm] += 1
        keep = {k: v for k, v in frames.items() if full or k not in IMAGES}
        np.savez_compressed(self.out_dir / f"{name}.npz", actors=actors, **{k.replace("observation.", "obs_"): v for k, v in keep.items()})
        return full


def resume(path: Path) -> list[dict]:
    """Rows the shard's log already has; a last line a crash cut short is dropped from the file."""
    if not path.exists():
        return []
    data = path.read_bytes()
    whole = data[: data.rfind(b"\n") + 1]
    if len(whole) < len(data):
        os.truncate(path, len(whole))
        print(f"{path}: dropped a line cut short ({len(data) - len(whole)} bytes)", flush=True)
    return [json.loads(line) for line in whole.decode().splitlines() if line.strip()]


def failures_of(rows: list[dict], save_pre: bool) -> collections.Counter:
    """The Saver's failure count per arm after these rows (a restart keeps the same failures' images)."""
    count: collections.Counter[str] = collections.Counter()
    for r in rows:
        if "arm" in r:  # from reset
            count[r["arm"]] += not r["success"]
        elif r["trigger_step"] is not None:
            for name in r["programs"]:
                count[name] += not r[f"{name}_success"]
            for name in r["student_branches"]:
                count["student"] += not r[f"{name}_success"]
            if save_pre and r["trigger_step"] > 0:
                count["pre"] += r["student_first_success"] is None
    return count


def todo(args, done: list[dict]) -> list:
    """What the shard still has to run: its seeds (paired), or (seed, arm, first try) from reset."""
    seeds = args.seeds[args.i :: args.n]
    if not args.from_reset:
        have = {r["seed"] for r in done}
        return [s for s in seeds if s not in have]
    left = []
    for seed in seeds:
        for arm in args.from_reset:
            rows = [r for r in done if r["seed"] == seed and r["arm"] == arm]
            if not any(r["success"] for r in rows):
                first = max((r["try"] for r in rows), default=-1) + 1
                if first < args.tries:
                    left.append((seed, arm, first))
    return left


def paired(args, env, policy, task, seeds: list[int], out_dir: Path, save: Saver, log) -> None:
    for seed in seeds:
        t0 = time.time()
        obs = env.reset(task, seed)
        policy.reset(seed)
        probes = {name: PROGRAMS[name]() for name in args.programs}
        queue, trigger, success, fired_by = [], None, False, None
        pre = {k: [] for k in (*IMAGES, "observation.state", "action")}
        while env.t < env.max_steps:  # the student alone until some program would step in
            fired_by = next((name for name, prog in probes.items() if prog.trigger(obs, env)), None)
            if fired_by is not None:
                trigger = env.snapshot()
                break
            if not queue:
                queue = list(policy.act(obs))
            action = queue.pop(0)
            for k in (*IMAGES, "observation.state"):
                pre[k].append(obs[k])
            pre["action"].append(np.asarray(action, np.float32))
            out = env.step(action)
            obs, success = out.obs, success or out.success
            if out.done:
                break
        line = {"suite": args.suite, "task_id": args.task, "seed": seed, "student_alone_success": success, "trigger_step": None}
        line.update(programs=list(args.programs), student_branches=[])
        if trigger is not None:
            line.update(trigger_step=trigger.step, fired_by=fired_by, student_first_success=None)
            branches = [*args.programs] + ["student" if k == 0 else f"student_r{k}" for k in range(args.student_tries)]
            for name in branches:
                student = name.startswith("student")
                if student and line["student_first_success"] is not None:
                    break  # resampled until the first success
                start = env.restore(trigger)
                k = 0 if name in ("student", *args.programs) else int(name.removeprefix("student_r"))
                policy.reset(seed * 1000 + trigger.step + 1 + k * RESAMPLE)  # fresh noise; drops the stale chunk
                program = None if student else PROGRAMS[name]()
                r = rollout(env, policy, start, program, env.max_steps)
                save(f"seed{seed}_{name}", "student" if student else name, r["frames"], r["actors"], r["success"])
                line[f"{name}_success"] = r["success"]
                line[f"{name}_steps"] = int(r["end"] - trigger.step)
                line[f"{name}_program_steps"] = int((r["actors"] != STUDENT).sum())
                if student:
                    line["student_branches"].append(name)
                    if r["success"]:
                        line["student_first_success"] = k
            if args.save_pre and pre["action"]:
                frames = {k: np.stack(v) for k, v in pre.items()}
                save(f"seed{seed}_pre", "pre", frames, np.array([STUDENT] * len(pre["action"])), line["student_first_success"] is not None)
        line["seconds"] = round(time.time() - t0, 1)
        log.write(json.dumps(line) + "\n")
        log.flush()
        print(json.dumps(line), flush=True)


def from_reset(args, env, policy, task, runs: list[tuple[int, str, int]], save: Saver, log) -> None:
    for seed, arm, first in runs:
        for k in range(first, args.tries):
            t0 = time.time()
            obs = env.reset(task, seed)
            policy.reset(seed * 1000 + 999 + k * RESAMPLE)  # never the noise of the paired runs' student
            program = None if arm == "self" else PROGRAMS[arm]()
            watch = {name: PROGRAMS[name]() for name in args.programs} if arm == "self" else None
            r = rollout(env, policy, obs, program, env.max_steps, watch)
            save(f"seed{seed}_{arm}_t{k}", arm, r["frames"], r["actors"], r["success"])
            line = {"suite": args.suite, "task_id": args.task, "seed": seed, "arm": arm, "try": k, "success": r["success"], "steps": int(r["end"])}
            line.update(program_steps=int((r["actors"] != STUDENT).sum()), trigger_steps=r["fired"], seconds=round(time.time() - t0, 1))
            log.write(json.dumps(line) + "\n")
            log.flush()
            print(json.dumps(line), flush=True)
            if r["success"]:
                break


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--suite", required=True)
    p.add_argument("--task", type=int, required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--programs", nargs="+", required=True, help="repair programs (snapshots fire on the first of them)")
    p.add_argument("--student-tries", type=int, default=1, help="paired: resample the student at a snapshot until it succeeds")
    p.add_argument("--from-reset", nargs="+", default=None, help="whole episodes from reset instead: self and/or program names")
    p.add_argument("--tries", type=int, default=1, help="--from-reset: runs per seed until the first success")
    p.add_argument("--save-images", choices=["all", "success"], default="all")
    p.add_argument("--keep-failures", type=int, default=5)
    p.add_argument("--save-pre", action="store_true", help="paired: also save the student's own steps before the snapshot")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    args.i, args.n = map(int, args.shard.split("/"))
    task = TaskSpec(args.suite, args.task)
    out_dir = args.out / f"{args.suite}_{args.task}"
    out_dir.mkdir(parents=True, exist_ok=True)
    kind = f"reset.{'+'.join(args.from_reset)}" if args.from_reset else "results"
    path = out_dir / f"{kind}.{args.i}of{args.n}.jsonl"
    with open(path, "a") as log:
        try:
            fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)  # released when the process ends, however it ends
        except BlockingIOError:
            raise SystemExit(f"{path} is being written by another process")
        done = resume(path)
        left = todo(args, done)
        print(f"{path}: {len(done)} rows already, {len(left)} {'runs' if args.from_reset else 'seeds'} to go", flush=True)
        if not left:
            return
        env = build("env", "libero")
        policy = build("policy", "pi05", ckpt=CkptRef(args.ckpt))
        save = Saver(out_dir, args.save_images, args.keep_failures)
        save.failures.update(failures_of(done, args.save_pre))
        if args.from_reset:
            from_reset(args, env, policy, task, left, save, log)
        else:
            paired(args, env, policy, task, left, out_dir, save, log)
        env.close()


if __name__ == "__main__":
    main()
