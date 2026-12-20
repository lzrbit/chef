#!/usr/bin/env python3
"""Analysis of S2, the task sequences (the supplementary protocol section 2). Reads sealed groups, so it runs only after
ROOT/UNBLIND exists (stats3.load_round). Every stage of every sequence was evaluated on the same plan (s2_jobs.py):
each task's itest2 + itest3 groups ("test") and the retention tiers (b)(c) of jl2's config ("bc").

    JL2=1 python3 scripts/supp/analyze_s2.py [--root DIR] [--arms none,rep,full] [--out FILE]

Arms are "<order>_<arm>_k<stage>" in eval subdir "<order>_<arm>", seeds 2000 and 3000 (stats3 keys); v044 is
"seq/v044". Per order and arm, after the last stage (k3):
- ACC: mean over the three tasks of (success on the task's test groups - v044's), paired on episodes;
- retention: mean over the three tasks' (b)(c) tiers of (success - v044's);
- BWT (descriptive): mean over the order's first two tasks of (success after k3 - success right after learning it).
Each with stats3.compare's variance (layout bootstrap plus seed variance); task means average estimates and divide
summed variances by 9, as analyze_jl.py does for x_ext. Main comparison (prereg 2.3): full - none, ACC and retention,
the two orders pooled (mean of the two orders' differences, variances summed / 4); "成立" when both lower bounds > 0.
rep - none and full - rep are shown too (descriptive).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "jl"))
sys.path.insert(0, str(HERE.parents[1] / "pilot"))
sys.path.insert(0, str(HERE.parents[1] / "cl"))
from analyze_multi import interval, show  # noqa: E402
from stats3 import SeedVariance, compare, load_round  # noqa: E402

ORDERS = {"A": ("libero_spatial_swap_0", "libero_goal_swap_1", "libero_object_swap_0"),
          "B": ("libero_object_swap_0", "libero_spatial_swap_0", "libero_goal_swap_1")}
TASKS = ORDERS["A"]
SEEDS = (2000, 3000)


def groups(root: Path, cfg: dict) -> dict:
    """{"test": {task: [(suite, id)]}, "bc": {task: [...]}} from the S2 plan and the tiers of cfg (jl2's config.json)."""
    plan = json.loads((root / "plans" / "s2.json").read_text())
    out = {"test": {}, "bc": {}}
    for n in TASKS:
        base = n.rsplit("_", 1)[0]
        tid = int(n.rsplit("_", 1)[1])
        out["test"][n] = [(g["suite"], g["task"]) for g in plan if g.get("sealed") and g["suite"].startswith(f"{base}_wide_") and g["task"] == tid]
        out["bc"][n] = [tuple(x) for k in ("b", "c") for x in cfg["tasks"][n]["tiers"][k]]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--cfg", type=Path, default=None, help="jl2's config.json (retention tiers)")
    ap.add_argument("--arms", default="none,rep,full")
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.root is None or a.cfg is None:
        import jl_server as J
        a.root = a.root or J.PILOT / "supp_s2"
        a.cfg = a.cfg or J.JLF / "config.json"
    data = load_round(a.root, sealed=True)  # exits unless ROOT/UNBLIND exists
    data = {k: v for k, v in data.items() if k[1] is None or k[1] in SEEDS}
    G = groups(a.root, json.loads(a.cfg.read_text()))
    arms = [x for x in a.arms.split(",") if x]
    s2 = {}

    subs = sorted({k[0].split("/")[0] for k in data})

    def sv(g: str, n: str) -> SeedVariance:
        """Each arm's seed variance on task n's set g (stats3 groups are keyed by eval subdir)."""
        if (g, n) not in s2:
            s2[g, n] = SeedVariance(data, {s: G[g][n] for s in subs})
        return s2[g, n]

    def vs(x: str, y: str, g: str, n: str, name: str) -> dict:
        """x - y on task n's set g; x, y full keys "<subdir>/<arm>"."""
        r = compare(data, x, y, G[g][n], sv(g, n), name, a.draws)
        if not r.get("n", 1) or "est" not in r:
            raise SystemExit(f"{name}: no common episodes (missing results?)")
        return r

    def mean(rs: list) -> dict:
        return {"est": float(np.mean([r["est"] for r in rs])), "var": sum(r["var"] for r in rs) / len(rs) ** 2}

    def have(key: str) -> bool:
        return all(any(k[0] == key and k[1] == s for k in data) for s in SEEDS)

    lev, out = {}, {"levels": {}, "diffs": {}}
    for arm in arms:
        for o, tasks in ORDERS.items():
            sub = f"{o}_{arm}"
            k3 = f"{sub}/{sub}_k3"
            if not have(k3):
                print(f"{sub}: k3 missing, left out")
                continue
            acc = mean([vs(k3, "seq/v044", "test", n, f"s2:{sub}:acc:{n}") for n in TASKS])
            ret = mean([vs(k3, "seq/v044", "bc", n, f"s2:{sub}:ret:{n}") for n in TASKS])
            bwt = mean([vs(k3, f"{sub}/{sub}_k{i}", "test", n, f"s2:{sub}:bwt:{n}") for i, n in enumerate(tasks[:2], 1)
                        if have(f"{sub}/{sub}_k{i}")] or [{"est": float("nan"), "var": 0.0}])
            lev[o, arm] = {"acc": acc, "ret": ret, "bwt": bwt}
            out["levels"][sub] = lev[o, arm]
    print("S2 任务序列（最后阶段后；相对 v044；个点；按布局配对）\n")
    print("| 顺序 | 臂 | ACC（3 个任务的测试组） | 保持 (b)(c) | BWT（描述） |\n|---|---|---|---|---|")
    for (o, arm), v in sorted(lev.items()):
        print(f"| {o} | {arm} | {show(interval(v['acc']['est'], v['acc']['var'], []))} | "
              f"{show(interval(v['ret']['est'], v['ret']['var'], []))} | {show(interval(v['bwt']['est'], v['bwt']['var'], []))} |")
    print("\n| 比较（两个顺序合并） | ACC | 保持 | 判读 |\n|---|---|---|---|")
    for x, y, main in (("full", "none", True), ("rep", "none", False), ("full", "rep", False)):
        if not all((o, z) in lev for o in ORDERS for z in (x, y)):
            print(f"| {x} − {y} | – | – | 缺正式结果 |")
            continue
        d = {}
        for m in ("acc", "ret"):
            rs = []
            for o in ORDERS:
                rs += [vs(f"{o}_{x}/{o}_{x}_k3", f"{o}_{y}/{o}_{y}_k3", "test" if m == "acc" else "bc", n, f"s2:{o}:{x}-{y}:{m}:{n}")
                       for n in TASKS]
            per = [mean(rs[i:i + 3]) for i in range(0, len(rs), 3)]  # one per order
            d[m] = interval(float(np.mean([p["est"] for p in per])), sum(p["var"] for p in per) / len(per) ** 2, [])
        ok = d["acc"]["lo"] > 0 and d["ret"]["lo"] > 0
        out["diffs"][f"{x}-{y}"] = {**d, "holds": ok if main else None}
        print(f"| {x} − {y} | {show(d['acc'])} | {show(d['ret'])} | {('成立' if ok else '没有证明') if main else '描述'} |")
    path = a.out or a.root / "analysis_s2.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
