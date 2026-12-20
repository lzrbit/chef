#!/usr/bin/env python3
"""Exploratory diagnosis after unblinding (not part of records/preregistrations/jl_prereg.md): do the probe proxies the agent and the fixed
rule saw predict the final endpoints?

For every arm trained in jloop_full with both final seeds (2000, 3000), pair its probe proxies (seed 1000, from any
run's ledger: dev learning rate on 60 dev layouts, FM probe dL on the (b)(c) demonstrations) with its final levels
(itest learning, (b)(c) retention, (a), each minus v044 on the same episodes, seed-averaged). Reports, per task and
pooled within task (ranks taken within each task): Spearman correlations proxy -> endpoint with a bootstrap 95%
interval over arms, and the seed-to-seed reliability of the endpoint itself (Spearman of seed 2000 vs seed 3000),
which bounds how well any proxy can do. Also: which arm the fixed rule would pick if it saw the true retention.

    python3 scripts/jl/diag_proxy.py [--out FILE]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "pilot"))
from analyze_jl import KEPT, SEEDS, groups  # noqa: E402
from stats3 import episodes, load_round  # noqa: E402

PILOT = Path(os.environ.get("DATA_ROOT", "./data")) / "outputs" / "pilot"


def rank(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    for v in np.unique(x):  # average ties
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(x, y):
    if len(x) < 3:
        return float("nan")
    a, b = rank(x), rank(y)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def pooled_rs(rows, fx, fy):
    """Spearman with ranks taken within each task, then pooled."""
    xs, ys = [], []
    for n in KEPT:
        r = [z for z in rows if z["task"] == n]
        if len(r) >= 2:
            xs += list(rank([fx(z) for z in r]) / (len(r) - 1))
            ys += list(rank([fy(z) for z in r]) / (len(r) - 1))
    return float(np.corrcoef(xs, ys)[0, 1]) if len(xs) >= 3 else float("nan")


def boot(rows, f, draws=4000, seed=0):
    """Bootstrap over arms within each task."""
    g = np.random.default_rng(seed)
    by = {n: [z for z in rows if z["task"] == n] for n in KEPT}
    vals = []
    for _ in range(draws):
        s = [r[i] for n, r in by.items() if r for i in g.integers(0, len(r), len(r))]
        v = f(s)
        if v == v:
            vals.append(v)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (float("nan"),) * 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jl", type=Path, default=PILOT / "jloop")
    ap.add_argument("--jlf", type=Path, default=PILOT / "jloop_full")
    ap.add_argument("--out", type=Path, default=PILOT / "jl_analysis" / "diag_proxy.json")
    a = ap.parse_args(argv)
    data = load_round(a.jlf, sealed=True)
    cfg = json.loads((a.jlf / "config.json").read_text())
    G = groups(a.jlf, cfg, KEPT)

    prox = {}  # (task, arm) -> {learn, dL, text, by}
    for led in sorted(a.jl.glob("loop_*/ledger_r*.json")):
        d = json.loads(led.read_text())
        for n in KEPT:
            for e in d.get(n, {}).get("entries", []):
                if e.get("learn") is not None and e.get("dL") is not None:
                    prox.setdefault((n, e["arm"]), {"learn": e["learn"], "dL": e["dL"], "text": e.get("text", ""),
                                                    "by": e.get("by", "")})

    def rates(n, arm, g):
        eps = episodes(data, f"{n}/{arm}", G[g][n])
        return {s: float(np.mean(list(v.values()))) for s, v in eps.items() if v}

    rows = []
    for (n, arm), p in sorted(prox.items()):
        if not all((a.jlf / "done" / f"{n}_{arm}_s{s}").exists() for s in SEEDS):
            continue
        z = {"task": n, "arm": arm, **p}
        ok = True
        for g in ("test", "bc", "a"):
            base = rates(n, "v044", g)
            r = rates(n, arm, g)
            if not base or any(s not in r for s in SEEDS):
                ok = False
                break
            b = float(np.mean(list(base.values())))
            z[g] = float(np.mean([r[s] for s in SEEDS])) - b
            z[g + "_s"] = [r[s] - b for s in SEEDS]
        if ok:
            rows.append(z)

    out = {"n_arms": {n: sum(z["task"] == n for z in rows) for n in KEPT}, "rows": rows, "corr": {}}
    print("代理指标能否预测正式终点（探索性，揭盲后；Spearman，95% 区间为在臂上 bootstrap）\n")
    print("每个任务的臂数：" + "，".join(f"{n} {out['n_arms'][n]}" for n in KEPT) + "\n")
    pairs = [("学习代理 → 学习终点", "learn", "test", +1), ("学习代理 → 保持终点", "learn", "bc", +1),
             ("ΔL → 保持终点", "dL", "bc", -1), ("ΔL → (a) 层", "dL", "a", -1), ("ΔL → 学习终点", "dL", "test", -1)]
    print("| 关系 | 合并（任务内排名） | 95% 区间 | " + " | ".join(KEPT) + " |\n|---|---|---|" + "---|" * len(KEPT))
    for lbl, px, ey, sign in pairs:
        f = (lambda s, px=px, ey=ey, sign=sign: sign * pooled_rs(s, lambda z: z[px], lambda z: z[ey]))
        v, (lo, hi) = f(rows), boot(rows, f)
        per = [sign * spearman([z[px] for z in rows if z["task"] == n], [z[ey] for z in rows if z["task"] == n]) for n in KEPT]
        out["corr"][f"{px}->{ey}"] = {"pooled": v, "lo": lo, "hi": hi, "per_task": dict(zip(KEPT, per)), "sign": sign}
        print(f"| {lbl}{'（取负）' if sign < 0 else ''} | {v:+.2f} | [{lo:+.2f}, {hi:+.2f}] | " + " | ".join(f"{x:+.2f}" for x in per) + " |")

    print("\n终点自身的可重复性（种子 2000 对 3000，任务内排名合并），代理能达到的上限：\n")
    print("| 终点 | 合并 | 95% 区间 |\n|---|---|---|")
    for g, lbl in (("test", "学习"), ("bc", "保持"), ("a", "(a)")):
        f = (lambda s, g=g: pooled_rs(s, lambda z: z[g + "_s"][0], lambda z: z[g + "_s"][1]))
        v, (lo, hi) = f(rows), boot(rows, f)
        out["corr"][f"seed_reliability_{g}"] = {"pooled": v, "lo": lo, "hi": hi}
        print(f"| {lbl} | {v:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")

    print("\n逐臂（代理：开发集学习率 / ΔL；终点：学习 / 保持，个点）：")
    for n in KEPT:
        r = sorted([z for z in rows if z["task"] == n], key=lambda z: -z["bc"])
        print(f"- {n}")
        for z in r:
            print(f"    {z['arm']:<11} {z['by']:<6} 代理 {100 * z['learn']:3.0f} / {z['dL']:.3f}   终点 {100 * z['test']:+4.0f} / {100 * z['bc']:+4.0f}   {z['text']}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(f"\n写入 {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
