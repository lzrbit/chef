"""Round 3's frame-matched "no selection" arm, mix-F (add-on A4, design/critic.md section 6): the successful branches
of both repair programs, F/2 frames from each, as one LeRobot training dataset.

    python scripts/addons/build_mix.py --collect $DATA_ROOT/outputs/pilot/round3/collect/libero_goal_swap_1/* \
        --frames 3000 --min-frames 500 --out $DATA_ROOT/outputs/pilot/round3x/mix/datasets/libero_goal_swap_1/mixF

Not build_dataset.py --arm all --frames F: per layout that takes the branches in path order, seed*_guided3 before
seed*_retarget3, and its first round over the layouts already fills F, so that arm is "guided3 wherever it
succeeded" (design/selection-methods.md 2.1).

Selection: a round robin over the layouts, F/2 frames from each program. The training layouts come in
build_dataset.select's round-3 order (one order shuffled by --order-seed, the same for every arm), and in each round
every layout gives at most one branch, as in select(): a layout gives a second branch only once every layout has
given one, so the mixture spreads over as many distinct layouts as a single-program arm of F frames rather than
taking both programs at the same layouts, and inside each half the program's branches follow the layout rotation of
every round-3 arm. A layout goes to the program that has a branch there and still wants frames, and of those to the
one with the fewest such layouts left in the round (a program with few successes is not crowded out of its own
layouts), then the one with the fewest frames so far (so the halves alternate), then the first in --programs. A
program wants frames until it has F/2 (its last branch may pass that, as in select()); if one runs out first, the
others fill the rest of F, and the summary says so ("balanced": false).

Everything else is build_dataset.py's, by import: the de-duplicated collection rows (load_rows), each program's
successful branches (tries_of, spend), FEATURES and the writer's settings, v044's normalization statistics in
meta/stats.json, and the pilot_summary.json fields, written last (arm "mix:<program>+<program>"; collection_sim_steps
counts the student's run to each snapshot plus both programs' branches there, as for --arm all), plus "mix": each
program's frames, branches and layouts, the layouts both programs gave branches at, and whether each reached F/2.
Below --min-frames the arm is not obtainable (insufficient frames), as in build_dataset.py: the summary says so, no dataset.
"""

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pilot"))
import build_dataset as bd  # noqa: E402
from round3 import PROGRAMS  # noqa: E402

EVERY = 10**12  # a frame target select() never reaches: it returns every branch, round by round


def layout_of(path: Path) -> tuple[str, str]:
    """A branch's layout as build_dataset.py's summary counts layouts: (collection dir, "seed<k>")."""
    return str(path.parent), path.name.split("_")[0]


def candidates(paired_rows: list, programs: list[str], order_seed: int) -> tuple[dict, list, dict]:
    """({program: {layout: [(npz, first frame)]}} of the successful branches, the layouts in build_dataset.select's
    round-3 order, {(npz, first frame): frames}). The order is select()'s own: its first round over all programs'
    branches takes one branch per layout, layouts in turn."""
    missing = sorted({p for _, r in paired_rows if r["trigger_step"] is not None for p in programs if p not in bd.programs_of(r)})
    if missing:
        raise SystemExit(f"the collection has snapshots without branches of {missing}")
    found = {p: bd.spend(bd.tries_of(p, paired_rows, []), None)[0] for p in programs}
    every = bd.spend(bd.tries_of("all", paired_rows, []), None)[0]
    ordered = bd.select(every, EVERY, None, order_seed)
    layout = {path: x for x, hits in every.items() for path, _ in hits}
    return found, [layout[path] for path, _, _ in ordered[: len(every)]], {(path, start): n for path, start, n in ordered}


def mix(found: dict, order: list, sizes: dict, frames: int) -> list[tuple[str, Path, int, int]]:
    """(program, npz, first frame, frames) of the mixture, in the order taken: the round robin of the module
    docstring, first until every program has F/2 frames, then (one ran short) until the mixture has F."""
    progs = list(found)
    left = {p: {x: sorted(found[p].get(x, [])) for x in order} for p in progs}  # untaken branches, in select()'s order
    used: collections.Counter = collections.Counter()  # branches taken per layout, whichever program
    taken = dict.fromkeys(progs, 0)
    picked = []
    half = frames / len(progs)
    for wants in (lambda p: taken[p] < half, lambda p: sum(taken.values()) < frames):
        k = 0
        while any(wants(p) and any(left[p].values()) for p in progs):
            visit = [x for x in order if used[x] <= k]  # round k: layouts that gave at most k branches
            for i, x in enumerate(visit):
                takers = [p for p in progs if wants(p) and left[p][x]]
                if not takers:
                    continue
                p = min(takers, key=lambda p: (sum(bool(left[p][y]) for y in visit[i:]), taken[p], progs.index(p)))
                path, start = left[p][x].pop(0)
                picked.append((p, path, start, sizes[(path, start)]))
                taken[p] += sizes[(path, start)]
                used[x] += 1
            k += 1
    return picked


def shares(found: dict, sizes: dict, picked: list, frames: int) -> dict:
    """The summary's "mix" entry: what each program gave and could have given."""
    per, where = {}, {}
    for p, hits in found.items():
        mine = [(path, n) for q, path, _, n in picked if q == p]
        where[p] = {layout_of(path) for path, _ in mine}
        available = [sizes[hit] for x in hits for hit in hits[x]]
        per[p] = {"frames": sum(n for _, n in mine), "branches": len(mine), "layouts": len(where[p]),
                  "available_frames": sum(available), "available_branches": len(available)}
    return {"programs": list(found), "per_program": per, "shared_layouts": len(set.intersection(*where.values())),
            "balanced": all(v["frames"] >= frames / len(found) for v in per.values()),
            "rule": "round robin over the layouts in build_dataset.select's order, one branch per layout per round, F/2 frames "
                    "per program; a layout goes to the program with the fewest layouts left in the round, then the fewest frames"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--collect", type=Path, nargs="+", required=True, help="collect.py output dirs of one task (paired runs)")
    p.add_argument("--programs", nargs="+", default=list(PROGRAMS), help="the programs mixed, in turn order")
    p.add_argument("--frames", type=int, required=True, help="F, the task's target frames")
    p.add_argument("--order-seed", type=int, default=0, help="build_dataset.py's layout order (round 3: 0)")
    p.add_argument("--instruction", default=None, help="default: from the env's task")
    p.add_argument("--stats-from", type=Path, default=bd.V044)
    p.add_argument("--min-frames", type=int, default=0, help="fewer frames: not obtainable, no dataset (round 3: 500)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if len(set(args.programs)) != len(args.programs) or len(args.programs) < 2:
        raise SystemExit(f"a mixture needs two or more different programs, got {args.programs}")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from aprpt.envs.libero import get_suite

    bd.skip_image_stats()
    paired_rows = bd.load_rows(args.collect, "results.*.jsonl")
    if not paired_rows:
        raise SystemExit(f"no paired collection rows in {[str(d) for d in args.collect]}")
    first = paired_rows[0][1]
    suite, task_id = first["suite"], first["task_id"]
    instruction = args.instruction or get_suite(suite).get_task(task_id).language
    found, order, sizes = candidates(paired_rows, args.programs, args.order_seed)
    picked = mix(found, order, sizes, args.frames)
    if not picked and not args.min_frames:
        raise SystemExit(f"no successful branch of {args.programs} in {[str(d) for d in args.collect]}")
    triggered = [r for _, r in paired_rows if r["trigger_step"] is not None]
    available = {x for hits in found.values() for x in hits}
    summary = {"arm": "mix:" + "+".join(args.programs), "branches": len(picked), "layouts": len({layout_of(path) for _, path, _, _ in picked})}
    summary.update(target_frames=args.frames, order_seed=args.order_seed, available_layouts=len(available),
                   collection_sim_steps=sum(r["trigger_step"] + sum(r[f"{q}_steps"] for q in args.programs) for r in triggered))
    summary.update(sim_budget=None, budget_steps_used=None, budget_cut=None, min_frames=args.min_frames, mix=shares(found, sizes, picked, args.frames))
    own = sum(n for *_, n in picked)
    if own < args.min_frames:  # insufficient frames: say so in the summary, build nothing
        summary.update(frames=own, episodes=0, repair_frames=0, replay_frames=0, replay_episodes=0, obtainable=False)
        args.out.mkdir(parents=True, exist_ok=True)
        bd.write_json(args.out / "pilot_summary.json", summary)
        print(json.dumps(summary))
        return

    # build_dataset.py main()'s writer, branch by branch
    ds = LeRobotDataset.create(repo_id=f"local/{args.out.name}", root=args.out, fps=10, features=bd.FEATURES, robot_type="panda", use_videos=False, image_writer_threads=8)
    frames = episodes = repair_frames = untouched = 0
    for _, path, start, _ in picked:
        with np.load(path) as npz:
            d = {k: npz[k][start:] for k in npz.files}  # npz[k] decompresses the whole array on every access: read once
        untouched += int((d["actors"] == "student").all())
        for a, b in bd.stretches(d["actors"], "all"):
            for t in range(a, b):
                ds.add_frame(
                    {
                        "observation.images.image": d["obs_images.image"][t],
                        "observation.images.image2": d["obs_images.image2"][t],
                        "observation.state": d["obs_state"][t],
                        "action": d["action"][t],
                        "task": instruction,
                    }
                )
            ds.save_episode()
            episodes += 1
            repair_frames += int((d["actors"][a:b] != "student").sum())
            frames += b - a
    ds.finalize()

    stats_path = args.out / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text())
    for feature, values in bd.checkpoint_stats(args.stats_from).items():
        if feature in stats:
            stats[feature].update(values)
    stats_path.write_text(json.dumps(stats, indent=2))
    summary.update(episodes=episodes, frames=frames, repair_frames=repair_frames, instruction=instruction, stats_from=str(args.stats_from), untouched_branches=untouched)
    summary.update(segments="all", replay=None, replay_frames=0, replay_episodes=0)
    summary.update(replay_tasks_used=[], replay_excluded=[], replay_only=None, replay_list=None, obtainable=True)
    bd.write_json(args.out / "pilot_summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
