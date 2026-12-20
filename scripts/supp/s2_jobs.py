#!/usr/bin/env python3
"""Job list of S2, the task sequences of the supplementary protocol section 2, for the launcher / batch_safe ("live").

    JL2=1 python3 scripts/supp/s2_jobs.py [--arms none,rep,full] [--seeds 2000,3000] [--root DIR] [--dry]

Orders A (spatial_swap_0 -> goal_swap_1 -> object_swap_0) and B (object_swap_0 -> spatial_swap_0 -> goal_swap_1);
arms: none = j_none at every stage, rep = j_rep (jl2 amendment 6), full = each task's full config of jl2
(JLF/ablation.json, written by jl_server.py write_ablation once b1-b3 chose; the arm is refused until then).
Every stage evaluates one plan, the union of the three tasks' final plans (jl_server.final_plan: itest2 + itest3,
sealed, and their retention tiers), so each task is measured after every stage (ACC, BWT, forward transfer) and on
the same episodes as jl2. Plus one v044 evaluation of that plan. Steps, learning rate and learner as jl_server's
train_line for the same config on the same task; alpha < 1 is passed to seq_job.sh as ALPHA. Writes ROOT/plans/s2.json
and ROOT/jobs_s2.txt (stage k of a sequence waits for stage k-1's merge, which seq_job.sh does), prints a summary.
"""
import argparse
import json
import os
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "jl"))
sys.path.insert(0, str(HERE.parents[1] / "cl"))
import jl_schema as S  # noqa: E402
import jl_server as J  # noqa: E402

ORDERS = {"A": ("libero_spatial_swap_0", "libero_goal_swap_1", "libero_object_swap_0"),
          "B": ("libero_object_swap_0", "libero_spatial_swap_0", "libero_goal_swap_1")}
V044 = J.PILOT.parents[1] / "checkpoints/pretrained/pi05_libero_finetuned_v044"


def configs(arm: str) -> dict:
    if arm == "none":
        return {n: S.canon(S.SEEDED["j_none"]) for n in J.KEPT}
    if arm == "rep":
        return {n: S.canon(J.J_REP) for n in J.KEPT}
    f = J.JLF / "ablation.json"
    if not f.exists():
        raise SystemExit(f"{f}: not written yet (jl2's b1-b3 have not all chosen): the full arm cannot be made")
    t = json.loads(f.read_text())["tasks"]
    return {n: S.canon(t[n]["full"]["config"]) for n in J.KEPT}


def union_plan() -> list[dict]:
    out, seen = [], set()
    for n in J.KEPT:
        for g in J.final_plan(n):
            k = json.dumps(g, sort_keys=True)
            if k not in seen:
                seen.add(k)
                out.append(g)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="none,rep,full")
    ap.add_argument("--seeds", default="2000,3000")
    ap.add_argument("--root", type=Path, default=J.PILOT / "supp_s2")
    ap.add_argument("--dry", action="store_true", help="print the jobs, write nothing")
    a = ap.parse_args(argv)
    if not S.JL2:
        raise SystemExit("run with JL2=1 (jl2's datasets, plans and configs)")
    _, prim, full = J.setup()
    plan = a.root / "plans" / "s2.json"
    plan_items = union_plan()
    jobs = [f"{J.JOB} {a.root} seq v044 - v044 {plan}"]
    for arm in [x for x in a.arms.split(",") if x]:
        cs = configs(arm)
        for order, tasks in ORDERS.items():
            for seed in [int(s) for s in a.seeds.split(",")]:
                seq = f"{order}_{arm}"  # the seed is in the tag, the done marker and the merge
                base = V044
                for k, n in enumerate(tasks, 1):
                    c = cs[n]
                    data = J.dataset(n, prim[n], c["data"]) if c["data"] != "px" else None
                    spec = S.learner_spec(c, J.program_of(data))
                    steps = J.steps_of(full, n, prim[n], S.base(c))
                    merge = a.root / "merged" / f"{seq}_k{k}_s{seed}" if k < len(tasks) else None
                    env = f"STEPS={steps} LR={c['lr']:g}" + (f" ALPHA={c['alpha']:g}" if c["alpha"] != 1.0 else "")
                    wait = (f"for i in $(seq 2880); do [ -e {a.root}/done/{seq}_k{k - 1}_s{seed} ] && break; sleep 30; done; "
                            if k > 1 else "")  # the launcher holds the stage until the previous one is done (needs)
                    jobs.append(f"{wait}{env} bash scripts/supp/seq_job.sh {a.root} {seq} {k} {n} {seed} {shlex.quote(json.dumps(spec))} "
                                f"{data} {plan} {base}" + (f" {merge}" if merge else ""))
                    base = merge
    if a.dry:
        print("\n".join(jobs))
    else:
        (a.root / "plans").mkdir(parents=True, exist_ok=True)
        if plan.exists() and json.loads(plan.read_text()) != plan_items:
            raise SystemExit(f"{plan} exists with other groups")
        plan.write_text(json.dumps(plan_items) + "\n")
        (a.root / "jobs_s2.txt").write_text("".join(j + "\n" for j in jobs))
    n_eps = sum(len(g["seeds"]) for g in plan_items)
    print(f"{len(jobs)} jobs ({len(jobs) - 1} stages + v044); plan: {len(plan_items)} groups, {n_eps} episodes per evaluation")
    return 0


if __name__ == "__main__":
    sys.exit(main())
