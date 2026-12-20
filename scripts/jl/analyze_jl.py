#!/usr/bin/env python3
"""Final analysis of the merged ("joint") loop, as records/preregistrations/jl_prereg.md section 3 fixes it (written 11-23, before any
final result exists). Reads the sealed itest groups, so it runs only after the user places jloop_full/UNBLIND:

    python3 scripts/jl/analyze_jl.py --agents a1,a2,a3 --randoms r1,r2,r3 [--cutoff "2026-11-28 18:00"] [--out FILE]

Input: each run's JL/loop_<tag>/final_choices.json (jl_agent.py: the agent's own pick and the fixed rule's pick per
task; a random run's agent pick is its rule pick) and its last ledger (the four fixed methods' probes, the same in every
run); JLF's evaluations (jl_server.py final and setup: seeds 2000 and 3000; itest0 + itest1 on the task, sealed; round
3's retention tiers). An arm is complete when its done marker exists for both seeds, dated before the cutoff (section
4), and every evaluation set has as many episodes as v044's. A run is complete when every arm it needs is complete
(agent run: its own and the rule's pick on all three tasks; random run: its rule's). Incomplete runs are named and left
out. Fewer than 2 complete agent runs or random runs: the comparisons with them are descriptive only.

Levels per task and evaluation set (learning: itest; retention: (b)(c); (a) descriptive): arm - v044 on the same
episodes, seed-averaged, with its variance (stats3.compare: layout bootstrap plus each adapter's seed variance, s2
from JLF's seed pairs). Policies as scripts/cl/analyze_multi.py: agent and rule with the run as the unit (mean of
the runs' three-task means), random per task, a fixed arm (best_fixed, each baseline) with its evaluation variance.
best_fixed: the fixed rule (agent_loop.rule_pick) on the four fixed methods' probes, per task. Differences: values
subtracted, variances added; 95% interval with Welch-Satterthwaite degrees of freedom (analyze_multi.interval).
Reading (section 3), learning lower bound > -10 points AND retention lower bound > 0:
- H1 agent - best_fixed; H2 agent - random, tested only when H1 holds (else its interval is shown as "没有检验").
- Descriptive: rule - random (the proposals), x_ext - j_none (the data source; paired on episodes), each fixed
  method - v044, per task.
jl2 (JL2=1, records/preregistrations/jl2_prereg.md): --jlf defaults to outputs/pilot/jl2_full (sealed itest2 + itest3), the cutoff to
2026-12-03 18:00; the closed loop's choice is the fixed rule's pick on the agent runs' ledgers ("rule", jl_schema.rule_v2,
as final_choices.json records it): H1 rule - best_fixed, H2 rule - random; descriptive: agent - rule (the agent's own
pick). best_fixed is the same as in jl1 (the old rule on the four fixed methods' probes).
jl2 component ablation (amendment 2): JLF/ablation.json (jl_server.py write_ablation) names, per task, the full config
(the rule pick made in most of b1-b3) and its ablations. Differences paired on episodes, task-averaged as x_ext's:
full - noaf (anti-forgetting), full - nomask (masked loss), full - nolr (lr / steps tuning),
px - full (takeover data added). Reading: "支持" when one of learning / retention has lower bound > 0 and the
other's lower bound > -10 points; otherwise "没有证明". Secondary, does not change H0-H2.
jl2 amendment 5 (11-28): everything above reads seeds 2000 and 3000 only (seed 4000 adapters are left out of the data,
the seed variance included). Robustness: full - j_none with seeds 2000, 3000 and 4000 (full config and j_none trained at
seed 4000 too), paired on episodes, task-averaged; "稳健" when learning and retention lower bounds are both > 0.
jl2 amendment 6 (11-28): j_rep (j_none on rep20, a replay baseline; not a fixed method of the rule), descriptive:
full - j_rep and j_rep - j_none, paired on episodes, task-averaged, 95% intervals only.
"""
import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "cl"))
sys.path.insert(0, str(HERE.parents[1] / "pilot"))
import jl_schema as S  # noqa: E402
from agent_loop import rule_pick  # noqa: E402
from analyze_multi import interval, per_run, per_task, show, single  # noqa: E402
from stats3 import SeedVariance, compare, episodes, load_round  # noqa: E402

PILOT = Path(os.environ.get("DATA_ROOT", "./data")) / "outputs" / "pilot"
KEPT = ("libero_spatial_swap_0", "libero_goal_swap_1", "libero_object_swap_0")
SEEDS = (2000, 3000)
ROBUST_SEED = 4000  # jl2 amendment 5
SETS = ("test", "bc", "a")
NI, SUP = -0.10, 0.0
CUTOFF = "2026-11-28 18:00"  # internal deadline, UTC+8
if S.JL2:
    CUTOFF = "2026-12-03 18:00"  # records/preregistrations/jl2_prereg.md section 4


def groups(jlf: Path, cfg: dict, tasks) -> dict:
    """{set: {task: [(suite, task_id)]}}: test = the final plan's sealed groups; bc, a = round 3's tiers."""
    g = {k: {} for k in SETS}
    for n in tasks:
        plan = json.loads((jlf / "plans" / f"{n}.final.json").read_text())
        g["test"][n] = [(x["suite"], x["task"]) for x in plan if x.get("sealed")]
        tiers = cfg["tasks"][n]["tiers"]
        g["bc"][n] = [tuple(x) for k in ("b", "c") for x in tiers[k]]
        g["a"][n] = [tuple(x) for x in tiers["a"]]
    return g


def last_ledger(loop: Path) -> dict:
    fs = sorted(loop.glob("ledger_r*.json"), key=lambda f: int(f.stem[8:]))
    if not fs:
        raise SystemExit(f"{loop}: no ledger")
    return json.loads(fs[-1].read_text())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", default="b1,b2,b3" if S.JL2 else "a1,a2,a3")
    ap.add_argument("--randoms", default="q1,q2,q3" if S.JL2 else "r1,r2,r3")
    ap.add_argument("--cutoff", default=CUTOFF, help="done markers after this (local time) do not count")
    ap.add_argument("--jl", type=Path, default=PILOT / "jloop")
    ap.add_argument("--jlf", type=Path, default=PILOT / ("jl2_full" if S.JL2 else "jloop_full"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--extra", default="", help="more descriptive differences, e.g. agent:j_none,random:j_none")
    a = ap.parse_args(argv)
    agents, randoms = [t for t in a.agents.split(",") if t], [t for t in a.randoms.split(",") if t]
    cutoff = dt.datetime.strptime(a.cutoff, "%Y-%m-%d %H:%M").timestamp()
    data_all = load_round(a.jlf, sealed=True)  # exits unless jloop_full/UNBLIND exists
    data = {k: v for k, v in data_all.items() if k[1] is None or k[1] in SEEDS}  # amendment 5: seed 4000 only below
    cfg = json.loads((a.jlf / "config.json").read_text())
    G = groups(a.jlf, cfg, KEPT)
    s2 = {g: SeedVariance(data, G[g]) for g in SETS}

    def key(n: str, arm: str) -> str:
        return f"{n}/{arm}"

    def count(n: str, arm: str, g: str) -> int:
        eps = episodes(data, key(n, arm), G[g][n])
        return min((len(v) for v in eps.values()), default=0) if eps else 0

    def complete(n: str, arm: str) -> bool:
        for s in SEEDS:
            f = a.jlf / "done" / f"{n}_{arm}_s{s}"
            if not f.exists() or f.stat().st_mtime > cutoff:
                return False
        return all(count(n, arm, g) and count(n, arm, g) == count(n, "v044", g) for g in SETS)

    for n in KEPT:
        if not all(count(n, "v044", g) for g in SETS):
            raise SystemExit(f"{n}: v044 has no final evaluation on every set (jobs_baselines.txt)")

    lev_cache: dict = {}

    def level(n: str, arm: str, g: str) -> dict:
        if (n, arm, g) not in lev_cache:
            r = compare(data, key(n, arm), key(n, "v044"), G[g][n], s2[g], f"jl:{n}:{arm}-v044:{g}", a.draws)
            lev_cache[n, arm, g] = {"est": r["est"], "var": r["var"]}
        return lev_cache[n, arm, g]

    ch, fixed = {}, None
    for t in agents + randoms:
        loop = a.jl / f"loop_{t}"
        f = loop / "final_choices.json"
        if not f.exists():
            continue
        c = json.loads(f.read_text())
        ch[t] = {k: {n: S.arm(c[k][n]["config"]) for n in KEPT} for k in ("agent", "rule")}
        led = last_ledger(loop)
        bf = {n: rule_pick([e for e in led[n]["entries"] if e.get("by") == "seed"])["arm"] for n in KEPT}
        if fixed is None:
            fixed = bf
        elif bf != fixed:
            raise SystemExit(f"{t}: its fixed-rule picks {bf} differ from {fixed}")
    if fixed is None:
        raise SystemExit("no run has final choices")
    need = {t: [("agent", n) for n in KEPT] * (t in agents) + [("rule", n) for n in KEPT] for t in ch}
    A = [t for t in agents if t in ch and all(complete(n, ch[t][k][n]) for k, n in need[t])]
    B = [t for t in randoms if t in ch and all(complete(n, ch[t]["rule"][n]) for n in KEPT)]
    left = [t for t in agents + randoms if t not in A + B]
    base_ok = {b: all(complete(n, b) for n in KEPT) for b in (*S.SEEDED, "x_j_none")}
    bf_ok = all(complete(n, fixed[n]) for n in KEPT)
    out = {"cutoff": a.cutoff, "agent_runs": A, "random_runs": B, "left_out": left, "best_fixed": fixed,
           "picks": {t: ch[t] for t in ch}, "levels": {}, "diffs": {}, "reading": {}, "per_task": {}}
    doc, tg = ("records/preregistrations/jl2_prereg.md", "itest2+itest3") if S.JL2 else ("records/preregistrations/jl_prereg.md", "itest0+itest1")
    print(f"整合闭环正式结果（{doc}；{tg}、(b)(c)；个点；95% 区间；截止 {a.cutoff}）\n")
    print(f"完整的 agent 运行：{', '.join(A) or '无'}；完整的随机运行：{', '.join(B) or '无'}" + (f"；不计入：{', '.join(left)}" if left else ""))
    print("最好的固定方法（固定规则在 4 种固定方法的探针里按任务挑）：" + "；".join(f"{n} {fixed[n]}" for n in KEPT)
          + ("" if bf_ok else "（正式结果不完整）"))

    pol = {g: {} for g in SETS}
    for g in SETS:
        if A:
            for k in ("agent", "rule"):
                pol[g][k] = per_run({t: {n: level(n, ch[t][k][n], g) for n in KEPT} for t in A},
                                    {t: {n: ch[t][k][n] for n in KEPT} for t in A}, list(KEPT))
        if B:
            pol[g]["random"] = per_task({t: {n: level(n, ch[t]["rule"][n], g) for n in KEPT} for t in B},
                                        {t: {n: ch[t]["rule"][n] for n in KEPT} for t in B}, list(KEPT))
        if bf_ok:
            pol[g]["best_fixed"] = single({n: level(n, fixed[n], g) for n in KEPT}, list(KEPT))
        for b, ok in base_ok.items():
            if ok:
                pol[g][b] = single({n: level(n, b, g) for n in KEPT}, list(KEPT))
    print("\n水平（相对 v044；只给点估计，方差不含各方共用的 v044 噪声）：\n\n| 选法 | 学习（itest） | 保持（(b)(c)） | (a) |\n|---|---|---|---|")
    for k in pol["test"]:
        out["levels"][k] = {g: pol[g][k]["est"] for g in SETS}
        print(f"| {k} | {100 * pol['test'][k]['est']:+.0f} | {100 * pol['bc'][k]['est']:+.0f} | {100 * pol['a'][k]['est']:+.0f} |")

    def diff(x: str, y: str) -> dict | None:
        if x not in pol["test"] or y not in pol["test"]:
            return None
        enough = all(pol["test"][k]["n"] >= (3 if S.JL2 else 2) for k in (x, y) if k in ("agent", "rule", "random"))
        d = {}
        for g in SETS:
            px, py = pol[g][x], pol[g][y]
            est = px["est"] - py["est"]
            d[g] = interval(est, px["var"] + py["var"], px["parts"] + py["parts"]) if enough else {"est": est}
        return {"enough": enough, **d}

    def holds(d: dict) -> bool:
        return bool(d and d["enough"] and d["test"]["lo"] > NI and d["bc"]["lo"] > SUP)

    print("\n| 比较 | 学习 | 保持 | (a) | 判读 |\n|---|---|---|---|---|")
    main_ = "rule" if S.JL2 else "agent"  # jl2: the closed loop = the rule's pick on the agent's ledger
    h1 = diff(main_, "best_fixed")
    h1_ok = holds(h1)
    rows = [("H1", main_, "best_fixed"), ("H2", main_, "random"), ("描述", "agent", "rule") if S.JL2 else ("描述", "rule", "random")]
    if S.JL2:  # amendment 1 of records/preregistrations/jl2_prereg.md (11-27): H0, the closed loop against the basic baseline, comes first
        d0 = diff(main_, "j_none")
        if d0 is None:
            print(f"| H0 {main_} − j_none | – | – | – | 缺正式结果，不适用 |")
        else:
            ok0 = bool(d0["enough"] and d0["test"]["lo"] > 0 and d0["bc"]["lo"] > 0)
            text0 = ("成立" if ok0 else "没有证明") if d0["enough"] else "只作描述（完整的运行不足 3 次）"
            out["diffs"][f"{main_}-j_none"] = d0
            out["reading"][f"{main_}-j_none"] = {"holds": ok0, "text": text0}
            print(f"| H0 {main_} − j_none | {show(d0['test'])} | {show(d0['bc'])} | {show(d0['a'])} | {text0} |")
    for tag, x, y in rows:
        d = h1 if tag == "H1" else diff(x, y)
        if d is None:
            print(f"| {x} − {y} | – | – | – | 缺正式结果，不适用 |")
            out["reading"][f"{x}-{y}"] = {"holds": False, "text": "缺正式结果"}
            continue
        if tag == "描述":
            text = "只作描述"
        elif not d["enough"]:
            text = "只作描述（完整的 agent 或随机运行少于 2 次）"
        elif tag == "H2" and not h1_ok:
            text = "没有检验（H1 不成立）"
        else:
            text = "成立" if holds(d) else "没有证明"
        out["diffs"][f"{x}-{y}"] = d
        out["reading"][f"{x}-{y}"] = {"holds": text == "成立", "text": text}
        print(f"| {tag} {x} − {y} | {show(d['test'])} | {show(d['bc'])} | {show(d['a'])} | {text} |")

    for pair in [x for x in a.extra.split(",") if x]:
        x, y = pair.split(":")
        d = diff(x, y)
        if d is not None:
            out["diffs"][f"{x}-{y}"] = d
            print(f"| 描述（--extra） {x} − {y} | {show(d['test'])} | {show(d['bc'])} | {show(d['a'])} | 只作描述，事后加的比较 |")

    if base_ok["x_j_none"] and base_ok["j_none"]:
        print("\nx_ext − j_none（同样配方，伪专家接管数据对修复数据；按布局配对；只作描述）：")
        out["x_ext-j_none"] = {}
        for g in SETS:
            rs = [compare(data, key(n, "x_j_none"), key(n, "j_none"), G[g][n], s2[g], f"jl:{n}:x_ext-j_none:{g}", a.draws) for n in KEPT]
            est, var = float(np.mean([r["est"] for r in rs])), sum(r["var"] for r in rs) / len(rs) ** 2
            out["x_ext-j_none"][g] = interval(est, var, [])
        print("  " + "；".join(f"{lbl} {show(out['x_ext-j_none'][g])}" for g, lbl in zip(SETS, ("学习", "保持", "(a)"))))

    abl_f = a.jlf / "ablation.json"
    if S.JL2 and abl_f.exists():
        abl = json.loads(abl_f.read_text())["tasks"]
        out["ablation"] = {"full": {n: abl[n]["full"]["arm"] for n in KEPT}, "diffs": {}}
        print("\n部件消融（修改记录 2；按布局配对、3 个任务平均；个点；次要，只看区间）：\n")
        print("完整配置：" + "；".join(f"{n} {abl[n]['full']['text']}（{'、'.join(abl[n]['full']['picked_by'])}）" for n in KEPT) + "\n")
        print("| 比较 | 组件 | 学习 | 保持 | (a) | 判读 |\n|---|---|---|---|---|---|")
        for k, who, lbl in (("noaf", "retention", "完整 − 去掉防遗忘"), ("nomask", "optimization", "完整 − 去掉掩码损失"),
                            ("nolr", "optimization", "完整 − 去掉学习率/步数调节"), ("px", "additional data", "加上接管数据 − 完整")):
            if not all(k in abl[n] for n in KEPT):
                continue
            arms = {n: (abl[n]["full"]["arm"], abl[n][k]["arm"]) for n in KEPT}
            if k == "px":
                arms = {n: (y, x) for n, (x, y) in arms.items()}
            if not all(complete(n, x) and complete(n, y) for n, (x, y) in arms.items()):
                print(f"| {lbl} | {who} | – | – | – | 缺正式结果 |")
                continue
            d = {}
            for g in SETS:
                rs = [compare(data, key(n, x), key(n, y), G[g][n], s2[g], f"jl:{n}:abl_{k}:{g}", a.draws)
                      if x != y else {"est": 0.0, "var": 0.0} for n, (x, y) in arms.items()]
                d[g] = interval(float(np.mean([r["est"] for r in rs])), sum(r["var"] for r in rs) / len(rs) ** 2, [])
            ok = (d["test"]["lo"] > 0 and d["bc"]["lo"] > NI) or (d["bc"]["lo"] > 0 and d["test"]["lo"] > NI)
            same = [n for n, (x, y) in arms.items() if x == y]
            text = ("支持" if ok else "没有证明") + (f"（{'、'.join(same)} 上与完整配置相同）" if same else "")
            out["ablation"]["diffs"][k] = {**d, "holds": ok, "same_on": same, "arms": arms}
            print(f"| {lbl} | {who} | {show(d['test'])} | {show(d['bc'])} | {show(d['a'])} | {text} |")

        rs4 = (*SEEDS, ROBUST_SEED)
        arms = {n: abl[n]["full"]["arm"] for n in KEPT}
        print(f"\n稳健性（修改记录 5；完整配置 − j_none，种子 {'、'.join(map(str, rs4))}；按布局配对、3 个任务平均）：\n")
        print("| 比较 | 学习 | 保持 | (a) | 判读 |\n|---|---|---|---|---|")
        have = all((a.jlf / "done" / f"{n}_{x}_s{s}").exists() and (a.jlf / "done" / f"{n}_j_none_s{s}").exists()
                   and (a.jlf / "done" / f"{n}_{x}_s{s}").stat().st_mtime <= cutoff for n, x in arms.items() for s in rs4)
        if not have:
            print("| 完整 − j_none | – | – | – | 缺正式结果 |")
        else:
            s2all = {g: SeedVariance(data_all, G[g]) for g in SETS}
            d = {}
            for g in SETS:
                rs = [compare(data_all, key(n, x), key(n, "j_none"), G[g][n], s2all[g], f"jl:{n}:robust:{g}", a.draws,
                              seeds_a=list(rs4), seeds_b=list(rs4)) for n, x in arms.items()]
                d[g] = interval(float(np.mean([r["est"] for r in rs])), sum(r["var"] for r in rs) / len(rs) ** 2, [])
            ok = d["test"]["lo"] > 0 and d["bc"]["lo"] > 0
            out["robust"] = {**d, "holds": ok, "seeds": list(rs4), "arms": arms}
            print(f"| 完整 − j_none | {show(d['test'])} | {show(d['bc'])} | {show(d['a'])} | {'稳健' if ok else '没有证明'} |")

        rep = {n: abl[n]["j_rep"]["arm"] for n in KEPT if "j_rep" in abl[n]}
        if len(rep) == len(KEPT):
            print("\n回放类对照 j_rep（修改记录 6；j_none 换成 rep20 数据；按布局配对、3 个任务平均；只作描述）：\n")
            print("| 比较 | 学习 | 保持 | (a) |\n|---|---|---|---|")
            out["j_rep"] = {"arms": rep, "diffs": {}}
            for lbl, pair in (("完整 − j_rep", lambda n: (abl[n]["full"]["arm"], rep[n])), ("j_rep − j_none", lambda n: (rep[n], "j_none"))):
                arms = {n: pair(n) for n in KEPT}
                if not all(complete(n, x) and complete(n, y) for n, (x, y) in arms.items()):
                    print(f"| {lbl} | 缺正式结果 | | |")
                    continue
                d = {}
                for g in SETS:
                    rs = [compare(data, key(n, x), key(n, y), G[g][n], s2[g], f"jl:{n}:jrep:{lbl}:{g}", a.draws)
                          if x != y else {"est": 0.0, "var": 0.0} for n, (x, y) in arms.items()]
                    d[g] = interval(float(np.mean([r["est"] for r in rs])), sum(r["var"] for r in rs) / len(rs) ** 2, [])
                out["j_rep"]["diffs"][lbl] = d
                print(f"| {lbl} | {show(d['test'])} | {show(d['bc'])} | {show(d['a'])} |")
            print("逐任务 j_rep 水平（学习 / 保持，相对 v044，个点）：" + "；".join(
                f"{n} {100 * level(n, rep[n], 'test')['est']:+.0f}/{100 * level(n, rep[n], 'bc')['est']:+.0f}" for n in KEPT if complete(n, rep[n])))

    print("\n逐任务（学习 / 保持，个点，点估计）：")
    for n in KEPT:
        cells = {}
        for k, tags in (("agent", A), ("rule", A), ("random", B)):
            if tags:
                kk = "rule" if k == "random" else k
                cells[k] = [(ch[t][kk][n], level(n, ch[t][kk][n], "test")["est"], level(n, ch[t][kk][n], "bc")["est"]) for t in tags]
        for b in ((fixed[n],) if bf_ok else ()) + tuple(b for b, ok in base_ok.items() if ok):
            cells.setdefault(b, [(b, level(n, b, "test")["est"], level(n, b, "bc")["est"])])
        out["per_task"][n] = {k: [{"arm": x, "learn": l, "bc": r} for x, l, r in v] for k, v in cells.items()}
        print(f"- {n}：" + "；".join(f"{k} " + "、".join(f"{100 * l:+.0f}/{100 * r:+.0f}" for _, l, r in v) for k, v in cells.items()))

    path = a.out or a.jlf / "analysis_jl.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float) + "\n")
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
