#!/usr/bin/env python3
"""S1 of the supplementary protocol: the recipe transferred to three new tasks, run like jl2 (scripts/jl/jl_server.py).

    JL2=1 python scripts/supp/s1_jobs.py setup     # roots, configs, plans; S1P/jobs_probe.txt and S1F/jobs_final.txt
    JL2=1 python scripts/supp/s1_jobs.py pick      # after the probes and their FM run: S1P/ledger.json, best_fixed,
                                                   # and S1F/jobs_best.txt (best_fixed's final jobs, if any are new)

Roots under outputs/pilot: S1P = s1probe (probes, FM root s1probe_fm with jloop_fm's probe set: it holds every (b)(c)
task of the three tasks), S1F = s1_full (finals). config.json of both: libero_spatial_swap_7 from round3/config.json
(primary guided3, the higher execution gain: prereg 1.1a) and the two tasks of supp_s1/config.json; its rep20 dataset
is supp_s1/datasets/libero_spatial_swap_7/guided3_rep, its p dataset round 3's.
Probes: v044 and the four seeded methods at seed 1000 on P60 (first 60 usable dev + test0 layouts), as jl_server.
best_fixed: agent_loop.rule_pick among the four probes, per task (jl2's fixed rule; analyze_jl's best_fixed).
Finals at seeds 2000 and 3000 on the sealed itest4 + itest5 groups and the task's retention groups of its main plan:
v044, j_none, j_data, transfer (prereg 1.3), then best_fixed. Full steps: round 3's rule (round3.py train: 5 passes
over the task's frames plus the replay frames, batch 16, at least 200), x steps_mult.
"""
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jl"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cl"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pilot"))
import jl_schema as S  # noqa: E402
import jl_server as J  # noqa: E402
from agent_loop import rule_pick  # noqa: E402
from analyze_round3 import fm_delta, fm_file  # noqa: E402
from stats3 import load_round  # noqa: E402

PILOT, R3 = J.PILOT, J.R3
SUPP = PILOT / "supp_s1"
S1P, S1F = PILOT / "s1probe", PILOT / "s1_full"
S1P_FM = PILOT / "s1probe_fm"
TASKS = ("libero_spatial_swap_7", "libero_goal_swap_4", "libero_object_swap_2")
PRIM = {"libero_spatial_swap_7": "guided3"}
TEST_GROUPS = ("itest4", "itest5")
SEED, FINAL_SEEDS = 1000, (2000, 3000)
TRANSFER = {"data": "rep20", "lam": 0.1, "tau0": None, "alpha": 0.6, "lr": 0.0001, "steps_mult": 1.0}  # prereg 1.3
FINAL_ARMS = {"j_none": S.SEEDED["j_none"], "j_data": S.SEEDED["j_data"], "transfer": TRANSFER}
BATCH, PASSES, MIN_STEPS = 16, 5, 200


def config() -> dict:
    r3, s1 = json.loads((R3 / "config.json").read_text()), json.loads((SUPP / "config.json").read_text())
    t7 = dict(r3["tasks"]["libero_spatial_swap_7"], primary="guided3", primaries=["guided3"])
    return {**s1, "tasks": {"libero_spatial_swap_7": t7, **s1["tasks"]}}


def primary(cfg: dict, n: str) -> str:
    return PRIM.get(n) or cfg["tasks"][n]["primary"]


def dataset(n: str, p: str, data: str) -> Path:
    if data == "p":
        return (R3 if n == "libero_spatial_swap_7" else SUPP) / "datasets" / n / p
    if data == "rep20":
        return SUPP / "datasets" / n / f"{p}_rep"
    raise SystemExit(f"{n}: no {data} dataset in S1")


def full_steps(cfg: dict, n: str, p: str, data: str) -> int:
    s = json.loads((dataset(n, p, data) / "pilot_summary.json").read_text())
    return max(MIN_STEPS, math.ceil(PASSES * (cfg["tasks"][n]["frames"] + s.get("replay_frames", 0)) / BATCH))


def steps_of(cfg: dict, n: str, p: str, c: dict) -> int:
    return max(100, int(round(full_steps(cfg, n, p, c["data"]) * c["steps_mult"])))


def config_jobs(cfg: dict, root: Path, n: str, c: dict, seeds, plan: Path) -> list[str]:
    """jl_server.config_jobs with S1's datasets and steps (its base run first when alpha < 1)."""
    c, p = S.canon(c), primary(cfg, n)
    b = S.base(c)
    ba, a = S.arm(b), S.arm(c)
    data = dataset(n, p, c["data"])
    out = []
    for s in seeds:
        if not (root / "done" / f"{n}_{ba}_s{s}").exists():
            out.append(J.train_line(root, n, b, ba, s, steps_of(cfg, n, p, b), plan, data))
        if c["alpha"] != 1.0:
            out.append(J.scale_line(root, n, a, ba, s, c["alpha"], plan))
    return out


def usable_groups(n: str, groups, n_max: int | None = None, sealed: bool = False) -> list[dict]:
    base, t = J.suite_task(n)
    out, left = [], n_max
    for g in groups:
        seeds = J.usable(f"{base}_wide_{g}", t)
        if left is not None:
            seeds = seeds[:left]
            left -= len(seeds)
        if seeds:
            out.append({"suite": f"{base}_wide_{g}", "task": t, "seeds": seeds, **({"sealed": True} if sealed else {})})
    if left:
        raise SystemExit(f"{n}: {n_max - left} usable layouts in {groups}, want {n_max}")
    return out


def cmd_setup() -> int:
    cfg = config()
    for root in (S1P, S1F):
        (root / "plans").mkdir(parents=True, exist_ok=True)
        f = root / "config.json"
        if f.exists() and json.loads(f.read_text()) != cfg:
            raise SystemExit(f"{f} differs from the config this script builds")
        f.write_text(json.dumps(cfg, indent=1) + "\n")
    (S1P_FM / "probe_set").mkdir(parents=True, exist_ok=True)
    for f in ("probe_set/meta.json", "probe_set/probe_set.npz", "v044.json"):
        if not (S1P_FM / f).exists():
            shutil.copy2(J.JL_FM / f, S1P_FM / f)
    probe, final = [], []
    for n in TASKS:
        p = primary(cfg, n)
        for data in ("p", "rep20"):
            if not (dataset(n, p, data) / "pilot_summary.json").exists():
                raise SystemExit(f"{dataset(n, p, data)}: not built")
        pp, fp = S1P / "plans" / f"{n}.p60.json", S1F / "plans" / f"{n}.final.json"
        if not pp.exists():
            pp.write_text(json.dumps(usable_groups(n, J.P60_GROUPS, J.P60_N)) + "\n")
        if not fp.exists():
            main = json.loads(((R3 if n == "libero_spatial_swap_7" else SUPP) / "plans" / f"{n}.main.json").read_text())
            groups = usable_groups(n, TEST_GROUPS, sealed=True)
            groups += [{k: v for k, v in g.items() if k not in ("sealed", "archive")} for g in main if "_wide" not in g["suite"]]
            fp.write_text(json.dumps(groups) + "\n")
        probe.append(f"{J.JOB} {S1P} {n} v044 - v044 {pp}")
        for c in S.SEEDED.values():
            probe += config_jobs(cfg, S1P, n, c, (SEED,), pp)
        final.append(f"{J.JOB} {S1F} {n} v044 - v044 {fp}")
        for c in FINAL_ARMS.values():
            final += config_jobs(cfg, S1F, n, c, FINAL_SEEDS, fp)
        print(f"{n}: primary {p}; full steps p {full_steps(cfg, n, p, 'p')}, rep20 {full_steps(cfg, n, p, 'rep20')}")
    for f, jobs in ((S1P / "jobs_probe.txt", probe), (S1F / "jobs_final.txt", final)):
        jobs = list(dict.fromkeys(jobs))
        f.write_text("".join(j + "\n" for j in jobs))
        print(f"{f}: {len(jobs)} jobs")
    return 0


def cmd_pick() -> int:
    cfg = config()
    data = load_round(S1P)
    fp = json.loads((S1P_FM / "probe_set" / "meta.json").read_text())["fingerprint"]
    lv, why, ref = fm_file(S1P_FM / "v044.json", fp, None, "v044")
    if lv is None:
        raise SystemExit(f"{S1P_FM}/v044.json: {why}")
    led, best, jobs, missing = {}, {}, [], []
    for n in TASKS:
        groups = json.loads((S1P / "plans" / f"{n}.p60.json").read_text())
        tier = {tuple(x) for k in ("b", "c") for x in cfg["tasks"][n]["tiers"][k]}

        def rate(arm: str, s):
            got, want = [], 0
            for g in groups:
                e = data.get((f"{n}/{arm}", s, g["suite"], g["task"]), {})
                got += [e[x] for x in g["seeds"] if x in e]
                want += len(g["seeds"])
            return float(np.mean(got)) if got and len(got) == want else None

        v = rate("v044", None)
        entries = []
        for a, c in S.SEEDED.items():
            r = rate(a, SEED)
            f = S1P_FM / n / f"{a}_s{SEED}.json"
            la = fm_file(f, fp, n, f"{a}_s{SEED}", ref)[0] if f.exists() else None
            dl = fm_delta(la, lv, tier, f"s1:{n}:{a}:bc") if la else {"n": 0}
            learn = None if r is None or v is None else r - v
            entries.append({"arm": a, "config": S.canon(c), "text": S.text(c), "learn": learn, "dL": dl.get("est"),
                            "seeds": {str(SEED): {"learn": learn, "dL": dl.get("est")}}})
            if learn is None or dl.get("est") is None:
                missing.append(f"{n}/{a}")
        led[n] = {"v044_rate": v, "entries": entries}
        pick = rule_pick(entries)
        if pick is not None:
            best[n] = pick["arm"]
            jobs += config_jobs(cfg, S1F, n, S.SEEDED[pick["arm"]], FINAL_SEEDS, S1F / "plans" / f"{n}.final.json")
    (S1P / "ledger.json").write_text(json.dumps(led, indent=1) + "\n")
    if missing:
        raise SystemExit(f"probes incomplete: {', '.join(missing)}")
    (S1F / "best_fixed.json").write_text(json.dumps(best, indent=1) + "\n")
    jobs = list(dict.fromkeys(jobs))
    (S1F / "jobs_best.txt").write_text("".join(j + "\n" for j in jobs))
    print("best_fixed: " + "; ".join(f"{n} {a}" for n, a in best.items()) + f"; {len(jobs)} new final jobs in {S1F / 'jobs_best.txt'}")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    sys.exit({"setup": cmd_setup, "pick": cmd_pick}.get(cmd, lambda: sys.exit(__doc__))())
