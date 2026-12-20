"""Build a LeRobot training dataset from collected branches (pilot W2 -> W3).

    python scripts/pilot/build_dataset.py --collect $DATA_ROOT/outputs/pilot/collect/libero_spatial_swap_3 \
        --arm retarget --max-frames 4000 --out $DATA_ROOT/datasets/pilot/libero_spatial_swap_3/retarget

Takes the successful branches of one arm and writes them as images (no video encoding; datasets are small). The
state and action statistics in meta/stats.json are replaced by the ones v044 was trained with, so lerobot-train
(which takes normalization statistics from the training set) keeps v044's normalization for every arm. Arms:
  <program>            that repair program's branches at the snapshots (from the trigger to the episode end)
  student              D_ref: the student's own branch at the same snapshots (the first successful try)
  all                  every repair program, pooled
  same_snapshot:<prog> <prog>'s branches only at snapshots where a student try also succeeded, so the comparison
                       with D_ref differs only in who acted (round 3's main comparison)
  self, scripted3, ... whole episodes from reset (collect.py --from-reset); self_post: self cut at the first step a
                       watched program would have stepped in

Selection. Rounds 1-2 (--max-frames): branches in seed order until the next one would pass the budget. Round 3
(--frames F): the training layouts in a fixed shuffled order (--order-seed; one order of all layouts, the same for
every arm), one branch per layout per round, until F frames: with layouts as seeds, seed order would give the arms
with more successes fewer distinct layouts.
pilot_summary.json, written last (its presence means the job finished), reports branches, distinct layouts, repair
frames and the simulation steps the arm's collection used from reset, failures included: the student's run to each
snapshot plus the arm's branches there (D_ref: every try), or whole episodes for the arms from reset.

Round 3 also:
  rows                 the collection rows are taken once per key, (suite, task, seed) for paired rows and (suite,
                       task, seed, arm, try) for rows from reset. A key written twice with other contents (a job that
                       ran twice and saw other numbers; its npz may be either run's) stops the build
  --budget-of PROG ... Q-C (docs/pilot_round3_design.md, section 4): D_ref (student) and self share one simulation-
                       step budget, --budget-factor (8) times the repair collection's steps: the student's run to each
                       snapshot plus PROG's branch, summed over the snapshots (the largest over several PROGs). The
                       collected tries are spent in a fixed order, round k being try k of every layout (layouts by
                       group, then seed); a success counts only if its try, and every try before it, fits
  --min-frames N       below N frames (round 3: 500) the arm is not obtainable (insufficient frames): pilot_summary.json says so
                       ("obtainable": false) and no dataset is written
  --replay-list FILE   the replay episodes of a task, chosen once (--replay-frames of them, whole episodes) and reused
                       by every arm that names the same file, so the replay arms of a task differ only in their own
                       branches. A pool too small for --replay-frames is an error

Variants added after round 1, where training on repaired branches wrecked libero_spatial_swap/4 and its retention
tasks while the student's own branches did not (docs/pilot_round1_report.md):
  --segments student   keep only what the student itself did in each branch, one episode per stretch of at least
                       MIN_SEGMENT steps (the repair moved it to where it could succeed; its actions are not learned)
  --replay ROOT ...    add whole episodes from LeRobot datasets (round 2: the LIBERO training data; round 3: v044's
                       own rollouts, collect_self_rollouts.py), one random episode per task in turn, tasks in random
                       order: rehearsal against forgetting. --replay-frames N, or --replay-fraction r for a share r
                       of the final dataset. --replay-exclude suite:id ... and --replay-exclude-suites suite ... leave
                       out the evaluated tasks and every task of a held-out suite (research_plan.md "试点阶段": the
                       retention set is measured without rehearsing its own demonstrations); --replay-tasks suite:id
                       ... replays only those tasks
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from aprpt import paths

V044 = paths.PRETRAINED / "pi05_libero_finetuned_v044"
FEATURES = {
    "observation.images.image": {"dtype": "image", "shape": (256, 256, 3), "names": ["height", "width", "channel"]},
    "observation.images.image2": {"dtype": "image", "shape": (256, 256, 3), "names": ["height", "width", "channel"]},
    "observation.state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
    "action": {"dtype": "float32", "shape": (7,), "names": ["actions"]},
}
MIN_SEGMENT = 10


def skip_image_stats() -> None:
    """LeRobot builds per-episode image statistics from sampled frames with per-pixel Python histograms (about a
    minute per episode here). They are replaced by the checkpoint's statistics anyway, so compute them on 2 frames."""
    import lerobot.datasets.dataset_writer as writer

    full = writer.compute_episode_stats

    def fast(episode_data, features, *args, **kwargs):
        slim = {k: v[:2] if features[k]["dtype"] in ("image", "video") else v for k, v in episode_data.items()}
        return full(slim, features, *args, **kwargs)

    writer.compute_episode_stats = fast


def replay_sources(roots: list[Path]) -> list:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return [LeRobotDataset(f"local/{root.name}", root=root) for root in roots]


def episode_frames(src, e: int) -> int:
    eps = src.meta.episodes
    return int(eps["dataset_to_index"][e] - eps["dataset_from_index"][e])


def choose_replay(sources: list, frames: int, seed: int, exclude: set[str], only: set[str] | None = None) -> list[tuple[int, int]]:
    """(source, episode) of whole episodes of the LeRobot datasets, tasks named in `exclude` left out (only the ones in
    `only`, if given): one random episode per task in turn, tasks in random order, until `frames` frames."""
    by_task: dict[str, list[tuple[int, int]]] = {}
    for s, src in enumerate(sources):
        for e, tasks in enumerate(src.meta.episodes["tasks"]):
            if tasks[0] not in exclude and (only is None or tasks[0] in only):
                by_task.setdefault(tasks[0], []).append((s, e))
    rng = np.random.default_rng(seed)
    order = sorted(by_task)
    rng.shuffle(order)
    pools = {t: [by_task[t][i] for i in rng.permutation(len(by_task[t]))] for t in order}
    chosen, added = [], 0
    while added < frames and any(pools.values()):
        for task in order:
            if added >= frames or not pools[task]:
                continue
            s, e = pools[task].pop()
            chosen.append((s, e))
            added += episode_frames(sources[s], e)
    return chosen


def fixed_replay(path: Path, roots: list[Path], sources: list, frames: int, seed: int, excluded: list[str], only: list[str] | None) -> list[tuple[int, int]]:
    """The task's replay episodes from `path`, or, the first time, chosen as by choose_replay and written there. Every
    arm naming the file gets the same episodes; the file records what it was chosen from, and other parameters are an
    error (delete the file to choose again)."""
    params = {"pool": [str(r) for r in roots], "frames": frames, "seed": seed, "excluded": sorted(excluded), "only": only}
    if path.exists():
        saved = json.loads(path.read_text())
        if {k: saved.get(k) for k in params} != params:
            raise SystemExit(f"{path} was chosen with other parameters: {{{', '.join(f'{k}: {saved.get(k)!r}' for k in params if saved.get(k) != params[k])}}}")
        return [(e["source"], e["episode"]) for e in saved["episodes"]]
    chosen = choose_replay(sources, frames, seed, set(excluded), set(only) if only is not None else None)
    total = sum(episode_frames(sources[s], e) for s, e in chosen)
    if total < frames:  # a smaller replay share than the config's would pass silently as a weaker mitigation
        raise SystemExit(f"replay pool {params['pool']} has {total} frames without the excluded tasks, fewer than {frames}")
    episodes = [{"source": s, "episode": e, "task": sources[s].meta.episodes["tasks"][e][0], "frames": episode_frames(sources[s], e)} for s, e in chosen]
    write_json(path, {**params, "total_frames": total, "episodes": episodes})
    return chosen


def append_replay(ds, sources: list, chosen: list[tuple[int, int]]) -> tuple[int, int, list[str]]:
    """Append the chosen episodes to ds: (frames, episodes, tasks used) added."""
    added, used = 0, set()
    for s, e in chosen:
        src, eps = sources[s], sources[s].meta.episodes
        for i in range(eps["dataset_from_index"][e], eps["dataset_to_index"][e]):
            item = src[i]
            frame = {k: (item[k].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8) for k in FEATURES if k.startswith("observation.images")}
            frame.update({"observation.state": item["observation.state"].numpy(), "action": item["action"].numpy(), "task": item["task"]})
            ds.add_frame(frame)
        ds.save_episode()
        added += episode_frames(src, e)
        used.add(eps["tasks"][e][0])
    return added, len(chosen), sorted(used)


def write_json(path: Path, obj) -> None:
    """Whole or not at all: a reader (or a job's guard) never sees a half-written file."""
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def checkpoint_stats(ckpt: Path) -> dict[str, dict[str, list[float]]]:
    """{feature: {stat: values}} from the normalizer state file a LeRobot checkpoint saved."""
    from safetensors.numpy import load_file

    (state_file,) = ckpt.glob("policy_preprocessor_step_*_normalizer_processor.safetensors")
    stats: dict[str, dict[str, list[float]]] = {}
    for key, value in load_file(str(state_file)).items():
        feature, stat = key.rsplit(".", 1)
        stats.setdefault(feature, {})[stat] = value.tolist()
    return stats


def load_rows(dirs: list[Path], pattern: str) -> list[tuple[Path, dict]]:
    """(dir, row) of the collection logs, once per key: (suite, task, seed) for paired rows, (suite, task, seed, arm,
    try) for rows from reset. A key written again with the same contents (timing aside) is dropped; with other
    contents it is an error, since the npz on disk belongs to only one of the runs."""
    out, seen, clash = [], {}, set()
    for d in dirs:
        for f in sorted(d.glob(pattern)):
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                key = (r["suite"], r["task_id"], r["seed"]) + ((r["arm"], r["try"]) if "arm" in r else ())
                body = {k: v for k, v in r.items() if k != "seconds"}
                if key in seen:
                    if seen[key] != body:
                        clash.add(key)
                    continue
                seen[key] = body
                out.append((d, r))
    if clash:
        raise SystemExit(f"{len(clash)} collection rows written twice with different contents in {[str(d) for d in dirs]}, e.g. {sorted(clash)[:5]}")
    return out


def programs_of(row: dict) -> list[str]:
    if "programs" in row:
        return row["programs"]
    # rounds 1-2 rows: every *_success key but the student's
    return sorted({k[: -len("_success")] for k in row if k.endswith("_success")} - {"student_alone", "student"})


def student_success(row: dict) -> str | None:
    """Name of the student branch that succeeded at this snapshot (the first successful try), if any."""
    if "student_first_success" in row:
        k = row["student_first_success"]
        return None if k is None else ("student" if k == 0 else f"student_r{k}")
    return "student" if row.get("student_success") else None


def tries_of(arm: str, paired_rows, reset_rows) -> dict[tuple[str, int], list[tuple[int, list[tuple[Path, int]]]]]:
    """{layout: [(simulation steps from reset, [(npz path, first frame) of the successful branches]), ...]}: the
    arm's collection tries at each layout, in order. A paired arm tries once per snapshot (the student's run to it
    plus the arm's branches); D_ref once per student try, the first one also paying the run to the snapshot; an arm
    from reset once per episode."""
    tries: dict[tuple[str, int], list[tuple[int, list[tuple[Path, int]]]]] = {}
    if arm in {r["arm"] for _, r in reset_rows} or arm == "self_post":
        base = "self" if arm == "self_post" else arm
        for d, r in sorted(((d, r) for d, r in reset_rows if r["arm"] == base), key=lambda x: x[1]["try"]):
            hit = []
            # self_post: a success that never came near a correction has nothing to cut at
            if r["success"] and (arm != "self_post" or r["trigger_steps"]):
                start = min(r["trigger_steps"].values()) if arm == "self_post" else 0
                hit = [(d / f"seed{r['seed']}_{base}_t{r['try']}.npz", start)]
            tries.setdefault((r["suite"], r["seed"]), []).append((r["steps"], hit))
        return tries
    for d, r in paired_rows:
        if r["trigger_step"] is None:
            continue
        layout, pre = (r["suite"], r["seed"]), r["trigger_step"]
        if arm == "student":
            ok = student_success(r)
            for k, b in enumerate(r.get("student_branches", ["student"])):
                tries.setdefault(layout, []).append(((pre if k == 0 else 0) + r[f"{b}_steps"], [(d / f"seed{r['seed']}_{b}.npz", 0)] if b == ok else []))
            continue
        progs = programs_of(r)
        if arm == "all":
            steps, names = sum(r[f"{p}_steps"] for p in progs), [p for p in progs if r.get(f"{p}_success")]
        elif arm.startswith("same_snapshot:"):
            prog = arm.split(":", 1)[1]
            steps, names = r[f"{prog}_steps"], [prog] if r.get(f"{prog}_success") and student_success(r) else []
        else:
            steps, names = r[f"{arm}_steps"], [arm] if r.get(f"{arm}_success") else []
        tries.setdefault(layout, []).append((pre + steps, [(d / f"seed{r['seed']}_{name}.npz", 0) for name in names]))
    return tries


def spend(tries: dict, budget: int | None) -> tuple[dict, int, int, bool]:
    """The tries in the pre-registered order, round k being try k of every layout (layouts by group, then seed), up to
    the first that no longer fits in the budget (all of them without one): ({layout: successful branches}, steps
    spent, steps of every collected try, whether the budget stopped the order)."""
    found: dict[tuple[str, int], list[tuple[Path, int]]] = {}
    used, total = 0, sum(cost for ts in tries.values() for cost, _ in ts)
    for k in range(max((len(ts) for ts in tries.values()), default=0)):
        for layout in sorted(tries):
            if k >= len(tries[layout]):
                continue
            cost, hits = tries[layout][k]
            if budget is not None and used + cost > budget:
                return found, used, total, True
            used += cost
            for hit in hits:
                found.setdefault(layout, []).append(hit)
    return found, used, total, False


def repair_steps(paired_rows, prog: str) -> int:
    """Simulation steps of prog's repair collection: the student's run to each snapshot plus prog's branch there."""
    return sum(r["trigger_step"] + r[f"{prog}_steps"] for _, r in paired_rows if r["trigger_step"] is not None)


def stretches(actors: np.ndarray, segments: str) -> list[tuple[int, int]]:
    """[(first, end)] of what a branch contributes: all of it, or (--segments student) each stretch of at least
    MIN_SEGMENT steps the student did itself."""
    if segments != "student":
        return [(0, len(actors))]
    mine = np.r_[False, actors == "student", False]
    edges = np.flatnonzero(mine[1:] != mine[:-1])
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= MIN_SEGMENT]


def select(found: dict, frames: int | None, max_frames: int | None, order_seed: int) -> list[tuple[Path, int, int]]:
    """(npz, first frame, frame count) of the branches to use."""
    sizes = {}

    def size(path: Path, start: int) -> int:
        if path not in sizes:
            with np.load(path) as npz:
                sizes[path] = len(npz["actors"])
        return sizes[path] - start

    picked = []
    if frames is None:  # rounds 1-2: seed order, stop before passing the budget
        total = 0
        for layout in sorted(found, key=lambda x: (x[1], x[0])):
            for path, start in sorted(found[layout]):
                n = size(path, start)
                if max_frames and total + n > max_frames:
                    return picked
                picked.append((path, start, n))
                total += n
        return picked
    # one shuffled order of all layouts, the same for every arm (each takes the layouts it has, in that order): arms
    # that share layouts take them first, the same-snapshot arm and D_ref above all
    layouts = sorted(found, key=lambda x: hashlib.sha256(f"{order_seed}/{x[0]}/{x[1]}".encode()).digest())
    total, round_ = 0, 0
    while total < frames and any(len(found[x]) > round_ for x in layouts):
        for layout in layouts:
            if total >= frames:
                break
            if len(found[layout]) > round_:
                path, start = sorted(found[layout])[round_]
                n = size(path, start)
                picked.append((path, start, n))
                total += n
        round_ += 1
    return picked


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--collect", type=Path, nargs="+", required=True, help="collect.py output dirs of one task")
    p.add_argument("--arm", required=True)
    p.add_argument("--max-frames", type=int, default=None, help="rounds 1-2: seed-order budget")
    p.add_argument("--frames", type=int, default=None, help="round 3: target frames, layouts in turn")
    p.add_argument("--order-seed", type=int, default=0)
    p.add_argument("--instruction", default=None, help="default: from the env's task")
    p.add_argument("--stats-from", type=Path, default=V044)
    p.add_argument("--segments", choices=["all", "student"], default="all")
    p.add_argument("--replay", type=Path, nargs="+", default=None, help="LeRobot datasets to mix in")
    p.add_argument("--replay-frames", type=int, default=0, help="0: as many as the arm's own frames")
    p.add_argument("--replay-fraction", type=float, default=None, help="share of replay frames in the final dataset")
    p.add_argument("--replay-seed", type=int, default=0)
    p.add_argument("--replay-exclude", nargs="*", default=[], help="suite:task_id of tasks not to replay (the evaluated ones)")
    p.add_argument("--replay-exclude-suites", nargs="*", default=[], help="suites none of whose tasks are replayed")
    p.add_argument("--replay-tasks", nargs="*", default=None, help="suite:task_id: replay only these tasks")
    p.add_argument("--replay-list", type=Path, default=None, help="round 3: the task's replay episodes, shared by its replay arms")
    p.add_argument("--budget-of", nargs="+", default=None, help="Q-C: D_ref / self budget from these programs' repair collection")
    p.add_argument("--budget-factor", type=float, default=8)
    p.add_argument("--min-frames", type=int, default=0, help="fewer frames: not obtainable, no dataset (round 3: 500)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.replay_list is not None and (not args.replay_frames or args.replay_fraction is not None):
        raise SystemExit("--replay-list takes the task's replay frames from --replay-frames, not from the arm (--replay-fraction)")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from aprpt.envs.libero import get_suite

    skip_image_stats()
    paired_rows, reset_rows = load_rows(args.collect, "results.*.jsonl"), load_rows(args.collect, "reset.*.jsonl")
    first = (paired_rows or reset_rows)[0][1]
    suite, task_id = first["suite"], first["task_id"]
    instruction = args.instruction or get_suite(suite).get_task(task_id).language
    budget = None
    if args.budget_of:
        if args.arm not in ("student", "self", "self_post"):
            raise SystemExit("--budget-of limits D_ref (student) and self only")
        repair = {prog: repair_steps(paired_rows, prog) for prog in args.budget_of}
        if not max(repair.values()):
            raise SystemExit(f"no snapshot in {[str(d) for d in args.collect]} to set the budget from")
        budget = {"factor": args.budget_factor, "of": args.budget_of, "repair_steps": repair, "steps": int(args.budget_factor * max(repair.values())),
                  "order": "round k: try k of every layout, layouts by group then seed"}
    found, used, sim_steps, cut = spend(tries_of(args.arm, paired_rows, reset_rows), budget["steps"] if budget else None)
    picked = select(found, args.frames, args.max_frames, args.order_seed)
    if not picked and not args.min_frames:
        raise SystemExit(f"arm {args.arm}: no successful branch in {[str(d) for d in args.collect]}")
    summary = {"arm": args.arm, "branches": len(picked), "layouts": len({(p.parent, p.name.split("_")[0]) for p, _, _ in picked})}
    summary.update(target_frames=args.frames, order_seed=args.order_seed, collection_sim_steps=sim_steps, available_layouts=len(found))
    summary.update(sim_budget=budget, budget_steps_used=used if budget else None, budget_cut=cut if budget else None, min_frames=args.min_frames)
    own = sum(n for _, _, n in picked)
    if args.segments == "student":
        own = 0
        for path, start, _ in picked:
            with np.load(path) as npz:
                own += sum(b - a for a, b in stretches(npz["actors"][start:], args.segments))
    if own < args.min_frames:  # insufficient frames: say so in the summary, build nothing
        summary.update(frames=own, episodes=0, repair_frames=0, replay_frames=0, replay_episodes=0, obtainable=False)
        args.out.mkdir(parents=True, exist_ok=True)
        write_json(args.out / "pilot_summary.json", summary)
        print(json.dumps(summary))
        return

    ds = LeRobotDataset.create(repo_id=f"local/{args.out.name}", root=args.out, fps=10, features=FEATURES, robot_type="panda", use_videos=False, image_writer_threads=8)
    frames = episodes = repair_frames = untouched = 0
    for path, start, _ in picked:
        with np.load(path) as npz:
            d = {k: npz[k][start:] for k in npz.files}  # npz[k] decompresses the whole array on every access: read once
        untouched += int((d["actors"] == "student").all())
        for a, b in stretches(d["actors"], args.segments):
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
    replay = (0, 0, [])
    lang = lambda spec: get_suite(spec.split(":")[0]).get_task(int(spec.split(":")[1])).language  # noqa: E731
    excluded = sorted({lang(spec) for spec in args.replay_exclude} | {t.language for s in args.replay_exclude_suites for t in get_suite(s).tasks})
    only = sorted({lang(spec) for spec in args.replay_tasks}) if args.replay_tasks is not None else None
    if args.replay is not None:
        sources = replay_sources(args.replay)
        if args.replay_list is not None:
            chosen = fixed_replay(args.replay_list, args.replay, sources, args.replay_frames, args.replay_seed, excluded, only)
        else:
            n_replay = args.replay_frames or frames
            if args.replay_fraction is not None:
                n_replay = round(frames * args.replay_fraction / (1 - args.replay_fraction))
            chosen = choose_replay(sources, n_replay, args.replay_seed, set(excluded), set(only) if only is not None else None)
        replay = append_replay(ds, sources, chosen)
    ds.finalize()

    stats_path = args.out / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text())
    for feature, values in checkpoint_stats(args.stats_from).items():
        if feature in stats:
            stats[feature].update(values)
    stats_path.write_text(json.dumps(stats, indent=2))
    summary.update(episodes=episodes, frames=frames, repair_frames=repair_frames, instruction=instruction, stats_from=str(args.stats_from), untouched_branches=untouched)
    summary.update(segments=args.segments, replay=[str(r) for r in args.replay] if args.replay else None, replay_frames=replay[0], replay_episodes=replay[1])
    summary.update(replay_tasks_used=replay[2], replay_excluded=excluded, replay_only=only, replay_list=str(args.replay_list) if args.replay_list else None, obtainable=True)
    write_json(args.out / "pilot_summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
