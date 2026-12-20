"""Screen candidate tasks, or evaluate a checkpoint / adapter, on chosen initial states (pilot).

Runs the student on every (task, seed) and, unless --no-archive, keeps a failure archive for the coding agent:
agent-view frames every 10 steps at half resolution, the 8-D state, object positions, and the BDDL goal with its
truth values at the start and the end.

    python scripts/pilot/screen.py --ckpt $DATA_ROOT/checkpoints/pretrained/pi05_libero_finetuned_v044 \
        --suites libero_spatial_swap libero_object_swap --seeds 0 1 2 3 --shard 0/6 --out $DATA_ROOT/outputs/pilot/screen
    # an adapter on held-out initial states of one task, no archive
    python scripts/pilot/screen.py --ckpt ... --adapter .../pretrained_model --tag retarget --suites libero_spatial_swap \
        --tasks 3 --seeds $(seq 35 49) --no-archive --out ...

(task, seed) pairs are interleaved over shards. One JSON line per episode goes to <out>/results[.<tag>].<shard>.jsonl,
the archive to <out>/<suite>/<task_id>/seed<k>.npz.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from aprpt.core.registry import build
from aprpt.core.types import CkptRef, TaskSpec
from aprpt.envs.libero import get_suite
from aprpt.programs.primitives import pick_place_goal, position

LIFTED, OVER = 0.03, 0.06  # m: the target rose this much above where it started; within this much of the destination


def stages(start: dict, objects: dict[str, np.ndarray]) -> dict[str, bool] | None:
    """Progress of a pick-and-place episode from the bodies' trajectories (round 3's lower-variance secondary
    measure): did the target leave its start, and was it carried over the destination while up."""
    goal = pick_place_goal(start)
    if goal is None or goal[0] not in objects:
        return None
    obj, dest = goal
    path = objects[obj]
    up = path[:, 2] > path[0, 2] + LIFTED
    where = objects[dest][:, :2] if dest in objects else np.broadcast_to(position(start, dest)[:2], path[:, :2].shape)
    over = np.linalg.norm(path[:, :2] - where, axis=1) < OVER
    return {"lifted": bool(up.any()), "over_dest": bool((up & over).any())}


def episode(env, policy, task: TaskSpec, seed: int, frame_every: int) -> dict:
    obs = env.reset(task, seed)
    policy.reset(seed)
    inner = env._inner
    ids = dict(inner.obj_body_id)
    start = env.privileged()
    frames, states, objects = [], [], {name: [] for name in ids}
    queue, success, t = [], False, 0
    while t < env.max_steps:
        if t % frame_every == 0:
            frames.append(obs["observation.images.image"][::2, ::2])
        states.append(obs["observation.state"])
        for name, body in ids.items():
            objects[name].append(inner.sim.data.body_xpos[body].copy())
        if not queue:
            queue = list(policy.act(obs))
        out = env.step(queue.pop(0))
        obs, t = out.obs, t + 1
        success |= out.success
        if out.done:
            break
    end = env.privileged()
    objects = {name: np.stack(v) for name, v in objects.items()}
    return {
        "success": success,
        "steps": t,
        "frames": np.stack(frames),
        "states": np.stack(states),
        "objects": objects,
        "goal": end["goal"],
        "goal_start": start["goal_satisfied"],
        "goal_end": end["goal_satisfied"],
        "stages": stages(start, objects),
    }


def plan_items(path: Path) -> list[tuple[TaskSpec, int, bool, bool]]:
    """(task, seed, sealed, archive) from an evaluation plan: a JSON list of groups
    {"suite", "task", "seeds": [...], "sealed": bool, "archive": bool}, each task with its own seeds (round 3)."""
    groups = json.loads(path.read_text())
    return [(TaskSpec(g["suite"], g["task"]), s, bool(g.get("sealed")), bool(g.get("archive"))) for g in groups for s in g["seeds"]]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--adapter", default=None, help="LoRA adapter dir on top of --ckpt")
    p.add_argument("--tag", default=None, help="arm name, stored in every result line and the results file name")
    p.add_argument("--no-archive", action="store_true")
    p.add_argument("--suites", nargs="*", default=[])
    p.add_argument("--tasks", type=int, nargs="*", help="task ids (default: all tasks of each suite)")
    p.add_argument("--pairs", nargs="*", default=[], help="extra tasks as suite:task_id, e.g. libero_spatial:3")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    p.add_argument("--plan", type=Path, default=None, help="round 3: evaluation plan (see plan_items) instead of tasks x seeds")
    p.add_argument("--shard", default="0/1", help="i/n: this process runs every n-th (task, seed) pair starting at i")
    p.add_argument("--frame-every", type=int, default=10)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    i, n = map(int, args.shard.split("/"))
    if args.plan is not None:
        items = plan_items(args.plan)
    else:
        tasks = [TaskSpec(s, t) for s in args.suites for t in (args.tasks or range(get_suite(s).n_tasks))]
        tasks += [TaskSpec(pair.rsplit(":", 1)[0], int(pair.rsplit(":", 1)[1])) for pair in args.pairs]
        items = [(task, seed, False, not args.no_archive) for task in tasks for seed in args.seeds]
    items = sorted(items, key=lambda x: (x[0].suite, x[0].task_id, x[1]))[i::n]
    env = build("env", "libero")
    policy = build("policy", "pi05", ckpt=CkptRef(args.ckpt, args.adapter))
    # sealed groups (round 3's locked test) write under sealed/ and never print an outcome; the reports read them
    # only once the round is complete (docs/pilot_round3_design.md, section 7)
    outs = {False: args.out, True: args.out / "sealed"}
    for d in outs.values():
        d.mkdir(parents=True, exist_ok=True)
    name = f"results.{args.tag}.{i}of{n}.jsonl" if args.tag else f"results.{i}of{n}.jsonl"
    done = set()  # resume: skip (task, seed) pairs any earlier run with this tag already wrote
    for d in outs.values():
        for f in d.glob(f"results.{args.tag}.*.jsonl" if args.tag else "results.*of*.jsonl"):
            for row in map(json.loads, filter(str.strip, f.read_text().splitlines())):
                if row.get("tag") == args.tag:
                    done.add((row["suite"], row["task_id"], row["seed"]))
    items = [x for x in items if (x[0].suite, x[0].task_id, x[1]) not in done]
    logs = {sealed: open(d / name, "a") for sealed, d in outs.items()}
    for k, (task, seed, sealed, archive) in enumerate(items, 1):
        t0 = time.time()
        r = episode(env, policy, task, seed, args.frame_every)
        if archive:
            d = (outs[sealed] / "archive" / str(args.tag) if sealed else args.out) / task.suite / str(task.task_id)
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                d / f"seed{seed}.npz",
                frames=r["frames"],
                states=r["states"],
                **{f"obj:{k}": v for k, v in r["objects"].items()},
            )
        line = {
            "tag": args.tag,
            "suite": task.suite,
            "task_id": task.task_id,
            "instruction": env.task.instruction,
            "seed": seed,
            "success": r["success"],
            "steps": r["steps"],
            "goal": r["goal"],
            "goal_start": r["goal_start"],
            "goal_end": r["goal_end"],
            "stages": r["stages"],
            "seconds": round(time.time() - t0, 1),
        }
        logs[sealed].write(json.dumps(line) + "\n")
        logs[sealed].flush()
        outcome = "done" if sealed else f"{'success' if r['success'] else 'failure'} in {r['steps']} steps"
        print(f"[{k}/{len(items)}] {task.suite}/{task.task_id} seed {seed}: {outcome}", flush=True)
    for log in logs.values():
        log.close()
    env.close()


if __name__ == "__main__":
    main()
