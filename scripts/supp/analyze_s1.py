#!/usr/bin/env python3
"""Analysis of S1, the recipe transferred to three new tasks (the supplementary protocol 1.4). Written 12-01, before any S1
final result was read. It reads the sealed itest4 + itest5 groups, so it runs only after ROOT/UNBLIND exists
(stats3.load_round):

    JL2=1 python3 scripts/supp/analyze_s1.py [--root DIR] [--cutoff "2026-12-03 18:00"] [--out FILE]

Arms (s1_jobs.py; eval subdir = task; seeds 2000 and 3000): v044, j_none, j_data, transfer (prereg 1.3: rep20 + kl 0.1
· lr 1e-4 × 1 steps · alpha 0.6) and best_fixed (ROOT/best_fixed.json, which `s1_jobs.py pick` writes from the dev-set
probes). An arm is complete on a task when its done marker exists for both seeds, dated before the cutoff, and every
evaluation set has as many episodes as v044's. A comparison with an incomplete arm is "缺正式结果" and is not read
(prereg 1.4: what has not run by the deadline is reported as unfinished).
Sets: learning ("test") = the task's sealed groups of its final plan (itest4 + itest5); retention ("bc") = its (b)(c)
tiers; (a) descriptive. A difference x - y is paired on episodes per task (stats3.compare: layout bootstrap plus each
adapter's seed variance, s2 from ROOT's seed pairs) and averaged over the three tasks (estimates averaged, variances
summed / 9, as analyze_jl.py's ablations); normal 95% interval. Readings:
- main, transfer - j_none: "迁移成立" when the learning and retention lower bounds are both > 0;
- secondary, transfer - best_fixed and transfer - j_data: jl2's H1 reading, learning lower bound > -10 points and
  retention lower bound > 0 ("成立"; prereg amendment 1 of 12-01 states it for j_data too). Where best_fixed is
  j_none or j_data on a task, that task's best_fixed difference is the same arm pair.
Levels: each arm - v044, averaged the same way, and per task (point estimates).
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "jl"))
sys.path.insert(0, str(HERE.parents[1] / "cl"))
sys.path.insert(0, str(HERE.parents[1] / "pilot"))
import jl_schema as S  # noqa: E402
import s1_jobs as P  # noqa: E402
from analyze_multi import interval, show  # noqa: E402
from stats3 import SeedVariance, compare, episodes, load_round  # noqa: E402

SETS = ("test", "bc", "a")
NI = -0.10  # jl2's H1 margin
CUTOFF = "2026-12-03 18:00"  # prereg 1.4 (Asia/Shanghai, the server's clock)
ARMS = {"j_none": S.arm(P.FINAL_ARMS["j_none"]), "j_data": S.arm(P.FINAL_ARMS["j_data"]), "transfer": S.arm(P.TRANSFER)}
ROWS = (("主比较", "transfer", "j_none"), ("次要", "transfer", "best_fixed"), ("次要", "transfer", "j_data"))


def groups(root: Path, cfg: dict, tasks) -> dict:
    """{set: {task: [(suite, task_id)]}}: test = the final plan's sealed groups; bc, a = the task's tiers."""
    g = {k: {} for k in SETS}
    for n in tasks:
        plan = json.loads((root / "plans" / f"{n}.final.json").read_text())
        g["test"][n] = [(x["suite"], x["task"]) for x in plan if x.get("sealed")]
        tiers = cfg["tasks"][n]["tiers"]
        g["bc"][n] = [tuple(x) for k in ("b", "c") for x in tiers[k]]
        g["a"][n] = [tuple(x) for x in tiers["a"]]
    return g


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=P.S1F)
    ap.add_argument("--cutoff", default=CUTOFF, help="done markers after this (local time) do not count")
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    cutoff = dt.datetime.strptime(a.cutoff, "%Y-%m-%d %H:%M").timestamp()
    data = load_round(a.root, sealed=True)  # exits unless ROOT/UNBLIND exists
    data = {k: v for k, v in data.items() if k[1] is None or k[1] in P.FINAL_SEEDS}
    cfg = json.loads((a.root / "config.json").read_text())
    tasks = list(P.TASKS)
    G = groups(a.root, cfg, tasks)
    for n in tasks:
        if not G["test"][n] or not G["bc"][n]:
            raise SystemExit(f"{n}: no sealed test groups or no (b)(c) tier in {a.root}")
    s2 = {g: SeedVariance(data, G[g]) for g in SETS}
    bf_f = a.root / "best_fixed.json"
    best = json.loads(bf_f.read_text()) if bf_f.exists() else {}
    arms = {n: {**ARMS, **({"best_fixed": S.arm(S.SEEDED[best[n]])} if n in best else {})} for n in tasks}

    def key(n: str, arm: str) -> str:
        return f"{n}/{arm}"

    def count(n: str, arm: str, g: str) -> int:
        eps = episodes(data, key(n, arm), G[g][n])
        return min((len(v) for v in eps.values()), default=0) if eps else 0

    def complete(n: str, arm: str) -> bool:
        for s in P.FINAL_SEEDS:
            f = a.root / "done" / f"{n}_{arm}_s{s}"
            if not f.exists() or f.stat().st_mtime > cutoff:
                return False
        return all(count(n, arm, g) and count(n, arm, g) == count(n, "v044", g) for g in SETS if G[g][n])

    for n in tasks:
        if not all(count(n, "v044", g) for g in SETS if G[g][n]):
            raise SystemExit(f"{n}: v044 has no final evaluation on every set")

    def ready(name: str) -> bool:
        return all(name in arms[n] and complete(n, arms[n][name]) for n in tasks)

    def diff(x: str, y: str) -> dict:
        """x - y, arms named per task by `arms` ("v044" as itself), paired per task, averaged over the tasks."""
        d = {}
        for g in SETS:
            rs = []
            for n in tasks:
                ax, ay = (arms[n][z] if z != "v044" else "v044" for z in (x, y))
                if not G[g][n]:
                    continue
                if ax == ay:
                    rs.append({"est": 0.0, "var": 0.0})
                    continue
                r = compare(data, key(n, ax), key(n, ay), G[g][n], s2[g], f"s1:{n}:{x}-{y}:{g}", a.draws)
                if not r.get("n"):
                    raise SystemExit(f"s1:{n}:{x}-{y}:{g}: no common episodes")
                rs.append(r)
            d[g] = interval(float(np.mean([r["est"] for r in rs])), sum(r["var"] for r in rs) / len(rs) ** 2, [])
        return d

    def point(n: str, arm: str, g: str) -> float:
        return compare(data, key(n, arm), key(n, "v044"), G[g][n], s2[g], f"s1:{n}:{arm}-v044:{g}", a.draws)["est"]

    names = ("j_none", "j_data", "best_fixed", "transfer")
    left = {x: [n for n in tasks if not (x in arms[n] and complete(n, arms[n][x]))] for x in names}
    out = {"cutoff": a.cutoff, "arms": arms, "best_fixed": best, "incomplete": {x: v for x, v in left.items() if v},
           "levels": {}, "diffs": {}, "reading": {}, "per_task": {}}
    print(f"S1 新任务上的配方迁移（the supplementary protocol 1.4；itest4+itest5、(b)(c)；个点；95% 区间；截止 {a.cutoff}）\n")
    print("臂：" + "；".join(f"{x} {ARMS[x]}" for x in ARMS) + "；best_fixed（开发集探针按 jl2 固定规则挑）："
          + ("；".join(f"{n} {best[n]}" for n in tasks if n in best) or "没有 best_fixed.json"))
    if out["incomplete"]:
        print("没有完整正式结果（不判读）：" + "；".join(f"{x}：{'、'.join(v)}" for x, v in out["incomplete"].items()))

    print("\n水平（相对 v044，3 个任务平均）：\n\n| 臂 | 学习（itest） | 保持（(b)(c)） | (a) |\n|---|---|---|---|")
    for x in names:
        if left[x]:
            print(f"| {x} | 缺正式结果 | | |")
            continue
        d = diff(x, "v044")
        out["levels"][x] = d
        print(f"| {x} | {show(d['test'])} | {show(d['bc'])} | {show(d['a'])} |")

    print("\n| 比较 | 学习 | 保持 | (a) | 判读 |\n|---|---|---|---|---|")
    for tag, x, y in ROWS:
        k = f"{x}-{y}"
        if not (ready(x) and ready(y)):
            out["reading"][k] = {"holds": None, "text": "缺正式结果"}
            print(f"| {tag} {x} − {y} | – | – | – | 缺正式结果，不判读 |")
            continue
        d = diff(x, y)
        if tag == "主比较":
            ok = d["test"]["lo"] > 0 and d["bc"]["lo"] > 0
            text = "迁移成立" if ok else "没有证明"
        else:
            ok = d["test"]["lo"] > NI and d["bc"]["lo"] > 0
            text = "成立" if ok else "没有证明"
        same = [n for n in tasks if arms[n][x] == arms[n][y]]
        if y == "best_fixed":
            text += "".join(f"（{n} 上 best_fixed 是 {best[n]}）" for n in tasks if best.get(n) in ("j_none", "j_data"))
        out["diffs"][k], out["reading"][k] = {**d, "same_on": same}, {"holds": ok, "text": text}
        print(f"| {tag} {x} − {y} | {show(d['test'])} | {show(d['bc'])} | {show(d['a'])} | {text} |")

    print("\n逐任务（学习 / 保持，相对 v044，个点，点估计）：")
    for n in tasks:
        cells = {x: (point(n, arms[n][x], "test"), point(n, arms[n][x], "bc")) for x in names if n not in left[x]}
        out["per_task"][n] = {x: {"arm": arms[n][x], "learn": l, "bc": r} for x, (l, r) in cells.items()}
        print(f"- {n}：" + "；".join(f"{x} {100 * l:+.0f}/{100 * r:+.0f}" for x, (l, r) in cells.items()))

    path = a.out or a.root / "analysis_s1.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float) + "\n")
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
