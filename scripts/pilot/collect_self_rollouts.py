"""v044's own successful episodes on LIBERO's original tasks, as LeRobot datasets: round 3's self-rollout replay pool
(research_plan.md 3.5: what a realistic setting can replay is the model's own rollouts, not its training data).

    python scripts/pilot/collect_self_rollouts.py --ckpt $DATA_ROOT/checkpoints/pretrained/pi05_libero_finetuned_v044 \
        --suite libero_object --per-task 3 --max-tries 6 --out $DATA_ROOT/datasets/pilot/self_rollouts_v044

Each task of the suite runs from initial states 0, 1, 2, ... (noise seed 10**6 + state) until --per-task successes or
--max-tries runs. Only successes are written, to <out>/<suite>, with the task's instruction as LIBERO states it, so
build_dataset.py --replay <out>/<suite> ... --replay-exclude ... works on it as on the LIBERO training data. One
process per suite; tries.jsonl records every run.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from aprpt.core.registry import build
from aprpt.core.types import CkptRef, TaskSpec


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--suite", required=True)
    p.add_argument("--tasks", type=int, nargs="*", default=None, help="default: every task of the suite")
    p.add_argument("--per-task", type=int, default=3)
    p.add_argument("--max-tries", type=int, default=6)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    from build_dataset import FEATURES, skip_image_stats  # noqa: E402  (same directory)
    from collect import rollout  # noqa: E402
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from aprpt.envs.libero import get_suite

    skip_image_stats()
    suite = get_suite(args.suite)
    root = args.out / args.suite
    ds = LeRobotDataset.create(repo_id=f"local/{args.suite}", root=root, fps=10, features=FEATURES, robot_type="panda", use_videos=False, image_writer_threads=8)
    env = build("env", "libero")
    policy = build("policy", "pi05", ckpt=CkptRef(args.ckpt))
    tasks = args.tasks if args.tasks is not None else list(range(suite.n_tasks))
    with open(root.parent / f"tries.{args.suite}.jsonl", "a") as log:
        for task_id in tasks:
            language, kept = suite.get_task(task_id).language, 0
            for state in range(args.max_tries):
                if kept >= args.per_task:
                    break
                t0 = time.time()
                obs = env.reset(TaskSpec(args.suite, task_id), state)
                policy.reset(10**6 + state)
                r = rollout(env, policy, obs, None, env.max_steps)
                if r["success"]:
                    f = r["frames"]
                    for t in range(len(f["action"])):
                        ds.add_frame({**{k: f[k][t] for k in FEATURES}, "task": language})
                    ds.save_episode()
                    kept += 1
                line = {"suite": args.suite, "task_id": task_id, "state": state, "success": r["success"], "steps": int(r["end"]), "seconds": round(time.time() - t0, 1)}
                log.write(json.dumps(line) + "\n")
                log.flush()
                print(json.dumps(line), flush=True)
    ds.finalize()
    env.close()


if __name__ == "__main__":
    main()
