"""Generate the repair and replay datasets used by the CHEF and S1 jobs.

The training driver retains the recorded primary programs unless explicitly
asked to select them again. Training layouts follow the original ordering and
filters. No evaluations or outputs of earlier studies are required.
"""
import argparse
import json
import math
import os
import re
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aprpt import paths
from build_dataset import load_rows

DATA = paths.DATA_ROOT
R = Path(os.environ.get("ROUND3_ROOT", paths.OUTPUTS / "pilot" / "round3"))
V044 = paths.PRETRAINED / "pi05_libero_finetuned_v044"
POOL = paths.DATASETS / "pilot" / "self_rollouts_v044"
PROGRAMS = ("retarget3", "guided3")
TRAIN, DEV, TEST = ("train0", "train1", "train2"), ("dev",), ("test0", "test1", "test2")
MIN_FRAMES, USABLE_RULE = 500, 2
RETENTION_SEEDS = list(range(50))
CONFIG = Path(__file__).resolve().parents[2] / "configs" / "training"
EXTRA = "libero_spatial_swap_7"


def init():
    for name in ("round3", "supp_s1"):
        d = R.parent / name
        d.mkdir(parents=True, exist_ok=True)
        cfg = d / "config.json"
        if not cfg.exists():
            cfg.write_bytes((CONFIG / f"{name}.json").read_bytes())
        print(cfg)


def usable(suite: str, task: int) -> list[int]:
    """The usable seeds of one layout group from its record. The record must follow usable rule version USABLE_RULE,
    be ready (make_wide_states.not_ready: verified, the verified list is the usable list, init file unchanged), and
    every usable seed must have a verification entry within the record's tolerance; otherwise an error naming why."""
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):  # LIBERO prints "[info] using task orders ..." on import
        from aprpt.envs.libero import PRO_FARM, get_suite
        from make_wide_states import not_ready

    init = PRO_FARM / suite / get_suite(suite).get_task(task).init_states_file
    record = init.with_suffix(".json")
    meta = json.loads(record.read_text()) if record.exists() else None
    if meta is None:
        why = "no record"
    elif meta.get("usable_rule_version") != USABLE_RULE:
        why = f"usable rule version {meta.get('usable_rule_version', 1)}, round 3 uses {USABLE_RULE}"
    else:
        why = not_ready(meta, init)
    if not why:
        v = meta["verify"]
        diffs, tol = v.get("max_diff_m") or {}, v.get("tolerance_m")
        unchecked = [s for s in meta["usable_seeds"] if not isinstance(tol, float) or not diffs.get(str(s), math.inf) <= tol]
        if unchecked:
            why = f"usable seeds without a verification entry within tolerance: {unchecked[:10]}"
    if why:
        raise SystemExit(f"{record}: layouts not ready for round 3: {why}")
    return meta["usable_seeds"]


def layouts(t: dict, groups: tuple[str, ...], n: int) -> list[tuple[str, list[int]]]:
    """[(suite, seeds)] of the first n usable layouts over the groups, in order; groups that add none are left out."""
    out, left = [], n
    for g in groups:
        suite = f"{t['suite']}_wide_{g}"
        seeds = usable(suite, t["task"])[:left]
        if seeds:
            out.append((suite, seeds))
        left -= len(seeds)
    if left:
        raise SystemExit(f"{t['suite']}:{t['task']}: only {n - left} usable layouts in {groups}")
    return out


def plans(cfg: dict) -> None:
    d = R / "plans"
    d.mkdir(parents=True, exist_ok=True)
    for name, t in cfg["tasks"].items():
        test = [{"suite": s, "task": t["task"], "seeds": seeds, "sealed": True, "archive": True} for s, seeds in layouts(t, TEST, 100)]
        ret = [{"suite": s, "task": k, "seeds": RETENTION_SEEDS} for tier in "abcd" for s, k in t["tiers"][tier]]
        (dev_suite, dev), = layouts(t, DEV, 20)
        dev1 = [{"suite": dev_suite, "task": t["task"], "seeds": dev}]
        dev3 = [{"suite": dev_suite, "task": t["task"], "seeds": [s + 50 * k for k in range(3) for s in dev]}]  # same layout, other noise and fixture jitter
        orig = [{"suite": t["suite"], "task": t["task"], "seeds": list(range(35, 50)) + list(range(85, 100))}]
        (train_suite, train), = layouts(t, ("train0",), 20)
        train20 = [{"suite": train_suite, "task": t["task"], "seeds": train}]
        # orig_dev: the 5-pass point of the step trajectory (the main arm) on what its 2.5- and 10-pass points see
        for kind, groups in {"main": test + ret, "v044": test + ret + dev1 + orig + dev3 + train20, "orig": test + ret + orig,
                             "orig_dev": test + ret + orig + dev1, "dev": dev1 + orig + ret, "positive": dev3 + train20}.items():
            (d / f"{name}.{kind}.json").write_text(json.dumps(groups, indent=1))
        print(name, {k: sum(len(g["seeds"]) for g in v) for k, v in {"test": test, "retention": ret, "dev3": dev3}.items()})


def collect(cfg: dict) -> None:
    jobs = []
    for name, t in cfg["tasks"].items():
        for suite, seeds in layouts(t, TRAIN, 100):
            log = DATA / "outputs" / "logs" / "pilot" / R.name / f"collect_{name}_{suite}_paired"
            jobs.append(shlex.join(list(map(str, [
                "bash", "scripts/pilot/run_parallel.sh", 0, 3, log, "python", "scripts/pilot/collect.py",
                "--ckpt", V044, "--suite", suite, "--task", t["task"], "--seeds", *seeds,
                "--programs", *PROGRAMS, "--save-images", "success", "--out", R / "collect" / name,
                "--student-tries", 16, "--save-pre",
            ]))))
    write_jobs("collect", jobs)


def collect_dirs(name: str) -> list[Path]:
    return sorted(p for p in (R / "collect" / name).glob("*") if p.is_dir())


def primary(cfg: dict) -> None:
    """The program with the higher paired execution gain on the training snapshots (equal success counts are a tie,
    settled by the task's primary_tie), from the de-duplicated collection rows."""
    for name, t in cfg["tasks"].items():
        trig = [r for _, r in load_rows(collect_dirs(name), "results.*.jsonl") if r["trigger_step"] is not None]
        if not trig:
            raise SystemExit(f"{name}: no snapshot under {R / 'collect' / name}")
        wins = {p: sum(r[f"{p}_success"] for r in trig) for p in PROGRAMS}
        base = sum(r["student_success"] for r in trig)
        best = [p for p in PROGRAMS if wins[p] == max(wins.values())]
        if t["primary_tie"] == "always_both":
            t["primaries"] = list(PROGRAMS)
        else:
            t["primaries"] = best if len(best) == 1 else list(PROGRAMS) if t["primary_tie"] == "both" else [t["primary_tie"]]
        t["primary"] = t["primaries"][0] if len(t["primaries"]) == 1 else "both"
        t["execution_gain"] = {p: round((wins[p] - base) / len(trig), 3) for p in PROGRAMS}
        t["successes"] = {**wins, "student": base}
        t["snapshots"] = len(trig)
        notes = [f"TIE ({wins[best[0]]}/{len(trig)} each): primary_tie {t['primary_tie']}"] if len(best) > 1 else []
        if any(r["trigger_step"] == 0 for r in trig):  # the "repair" is then the program's whole episode
            notes.append(f"{sum(r['trigger_step'] == 0 for r in trig)} snapshots fired at step 0")
        print(name, t["primary"], t["execution_gain"], f"{len(trig)} snapshots", *notes)
    (R / "config.json").write_text(json.dumps(cfg, indent=1))


def primaries(name: str, t: dict) -> list[str]:
    if "primaries" not in t:
        raise SystemExit(f"{name}: no primary program yet: run `round3.py primary` after the collection")
    return t["primaries"]


def datasets(cfg: dict) -> None:
    jobs = []

    def add(target, args):
        command = shlex.join(list(map(str, ["python", *args, "--out", target])))
        jobs.append(f'[ -e {shlex.quote(str(target / "pilot_summary.json"))} ] || {command}')

    for name, t in cfg["tasks"].items():
        src = collect_dirs(name)
        if not src:
            raise SystemExit(f"{name}: no data below {R / 'collect' / name}")
        common = ["--collect", *src, "--min-frames", MIN_FRAMES, "--frames", t["frames"]]
        build = ["scripts/pilot/build_dataset.py", *common]
        p = "guided3" if name == EXTRA else primaries(name, t)[0]
        out = R / "datasets" / name
        add(out / p, [*build, "--arm", p])
        if name == EXTRA:
            # This dataset used a separate replay list, with Spatial-0's pool and Spatial-7's own exclusions.
            out = R.parent / "supp_s1" / "datasets" / name
            replay = cfg["tasks"]["libero_spatial_swap_0"]
        else:
            replay = t
        pool = [POOL / s for s in replay["replay_suites"]]
        exclude = sorted({f"{s}:{k}" for tier in "abcd" for s, k in t["tiers"][tier]} | set(replay["replay_exclude"]))
        r = cfg["replay_fraction"]
        add(out / f"{p}_rep", [*build, "--arm", p, "--replay", *pool, "--replay-frames", round(t["frames"] * r / (1 - r)),
                              "--replay-list", out / "replay_episodes.json", "--replay-exclude", *exclude])
        if R.name == "round3" and name != EXTRA:
            add(R.parent / "round3x" / "mix" / "datasets" / name / "mixF",
                ["scripts/addons/build_mix.py", *common])
    write_jobs("datasets", jobs)


def write_jobs(kind: str, jobs: list[str]) -> None:
    path = R / f"jobs_{kind}.txt"
    path.write_text("\n".join(jobs) + "\n")
    print(f"{len(jobs)} jobs in {path}")


def main() -> None:
    global R
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["init", "plans", "collect", "primary", "datasets"])
    p.add_argument("--root", type=Path, default=R)
    args = p.parse_args()
    R = args.root.resolve()
    if args.step == "init":
        init()
        return
    if not re.fullmatch(r"[A-Za-z0-9_./-]+", str(R)):
        p.error("use an absolute DATA_ROOT containing letters, digits, slash, period, underscore or dash")
    cfg = json.loads((R / "config.json").read_text())
    {"plans": plans, "collect": collect, "primary": primary, "datasets": datasets}[args.step](cfg)


if __name__ == "__main__":
    main()
