#!/usr/bin/env python3
"""Post hoc numbers for the RA-L revision (2026-12-15, ARS Stage 4). Not preregistered; reads the unblinded jl2 data
the same way scripts/jl/analyze_jl.py does (JL2=1), so its H2/H3 rows must equal analysis_jl.json's.

1. H2 (rule - best_fixed) and H3 (rule - random) per evaluation set, with the variance split into three parts:
   searches (the spread of the runs' means, analyze_multi.per_run / per_task), layouts (the bootstrap over layouts or
   initial states, stats3.cluster_var), and training seeds (each adapter's seed variance). The shared-arm term of
   per_run / per_task is linear in the level variances, so it splits into the layout and seed parts exactly.
2. Post hoc: rule - the fixed remedy the same fixed rule picks from the final results (test learning, (b)(c)
   retention) instead of the probes ("test-selected f*").
3. Per-task point differences of H2 and H3.
4. jl1's comparison with the best fixed remedy (its H1, agent - best_fixed), read from jl_analysis/final.md (the
   JSON analyze_jl.py wrote for jl1).

    JL2=1 python3 scripts/paper/revision_stats.py [--out FILE]
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
for p in ("jl", "cl", "pilot"):
    sys.path.insert(0, str(HERE.parents[1] / p))
import jl_schema as S  # noqa: E402
from agent_loop import rule_pick  # noqa: E402
from analyze_jl import KEPT, PILOT, SEEDS, SETS, groups, last_ledger  # noqa: E402
from analyze_multi import interval, shared  # noqa: E402
from stats3 import SeedVariance, compare, load_round  # noqa: E402

AGENTS, RANDOMS = ("b1", "b2", "b3"), ("q1", "q2", "q3")
T = len(KEPT)
PARTS = ("between", "layout", "seed")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=PILOT / "jl_analysis" / "revision_stats.json")
    ap.add_argument("--draws", type=int, default=10000)
    a = ap.parse_args(argv)
    if not S.JL2:
        raise SystemExit("run with JL2=1")
    jl, jlf = PILOT / "jloop", PILOT / "jl2_full"
    data_all = load_round(jlf, sealed=True)
    data = {k: v for k, v in data_all.items() if k[1] is None or k[1] in SEEDS}
    G = groups(jlf, json.loads((jlf / "config.json").read_text()), KEPT)
    s2 = {g: SeedVariance(data, G[g]) for g in SETS}
    cache: dict = {}

    def level(n: str, arm: str, g: str) -> dict:
        """analyze_jl.level (same bootstrap name, so the same draws) with its variance split."""
        if (n, arm, g) not in cache:
            r = compare(data, f"{n}/{arm}", f"{n}/v044", G[g][n], s2[g], f"jl:{n}:{arm}-v044:{g}", a.draws)
            seed = s2[g].of(f"{n}/{arm}") / r["seeds"][0]
            cache[n, arm, g] = {"est": r["est"], "var": r["var"], "seed": seed, "layout": r["var"] - seed}
        return cache[n, arm, g]

    pick = {}
    for t in AGENTS + RANDOMS:
        c = json.loads((jl / f"loop_{t}" / "final_choices.json").read_text())
        pick[t] = {n: S.arm(c["rule"][n]["config"]) for n in KEPT}
    led = last_ledger(jl / f"loop_{AGENTS[0]}")
    seeded = {n: [e for e in led[n]["entries"] if e.get("by") == "seed"] for n in KEPT}
    fixed = {n: rule_pick(seeded[n])["arm"] for n in KEPT}

    def per_run(g: str) -> dict:
        lv = {t: {n: level(n, pick[t][n], g) for n in KEPT} for t in AGENTS}
        R = len(AGENTS)
        L = [float(np.mean([lv[t][n]["est"] for n in KEPT])) for t in AGENTS]
        out = {"est": float(np.mean(L)), "between": float(np.var(L, ddof=1)) / R, "layout": 0.0, "seed": 0.0}
        for n in KEPT:
            q = sum(m * m for m in Counter(pick[t][n] for t in AGENTS).values())
            for k in ("layout", "seed"):
                out[k] += shared(float(np.mean([lv[t][n][k] for t in AGENTS])), q, R) / T**2
        vectors = len({tuple(pick[t][n] for n in KEPT) for t in AGENTS})
        out["parts"] = [(out["between"], vectors - 1)] if vectors > 1 else []
        out["var"] = sum(out[k] for k in PARTS)
        return out

    def per_task(g: str) -> dict:
        K = len(RANDOMS)
        out = {"between": 0.0, "layout": 0.0, "seed": 0.0, "parts": []}
        est = []
        for n in KEPT:
            lv = [level(n, pick[t][n], g) for t in RANDOMS]
            c = Counter(pick[t][n] for t in RANDOMS)
            q = sum(m * m for m in c.values())
            est.append(float(np.mean([x["est"] for x in lv])))
            s2n = float(np.var([x["est"] for x in lv], ddof=1)) / K
            out["between"] += s2n / T**2
            for k in ("layout", "seed"):
                out[k] += shared(float(np.mean([x[k] for x in lv])), q, K) / T**2
            if len(c) > 1:
                out["parts"].append((s2n / T**2, len(c) - 1))
        out["est"] = float(np.mean(est))
        out["var"] = sum(out[k] for k in PARTS)
        return out

    def single(arms: dict, g: str) -> dict:
        lv = {n: level(n, arms[n], g) for n in KEPT}
        out = {"est": float(np.mean([lv[n]["est"] for n in KEPT])), "between": 0.0, "parts": []}
        for k in ("layout", "seed"):
            out[k] = sum(lv[n][k] for n in KEPT) / T**2
        out["var"] = out["layout"] + out["seed"]
        return out

    def diff(x: dict, y: dict) -> dict:
        r = interval(x["est"] - y["est"], x["var"] + y["var"], x["parts"] + y["parts"])
        r.update({k: x[k] + y[k] for k in PARTS})
        return r

    # post hoc: the fixed rule on the four fixed remedies' final results (learning: test; dL stand-in: -(b)(c))
    tested = {}
    for n in KEPT:
        es = [{"arm": e["arm"], "seeds": {"1000": {"learn": level(n, e["arm"], "test")["est"],
                                                   "dL": -level(n, e["arm"], "bc")["est"]}}} for e in seeded[n]]
        tested[n] = rule_pick(es)["arm"]

    out = {"best_fixed": fixed, "test_selected_fixed": tested, "picks": pick, "diffs": {}, "per_task": {}}
    pp = lambda x: 100 * x  # noqa: E731
    print("best_fixed (probes):", fixed)
    print("test-selected fixed (post hoc):", tested)
    print("\n| comparison | set | est | 95% CI | df | q | SD searches | SD layouts | SD seeds | SE |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for g in SETS:
        rule, rnd = per_run(g), per_task(g)
        for name, y in (("H2 rule-best_fixed", single(fixed, g)), ("H3 rule-random", rnd),
                        ("post hoc rule-test_selected_fixed", single(tested, g))):
            d = diff(rule, y)
            out["diffs"].setdefault(name, {})[g] = d
            sd = [math.sqrt(max(d[k], 0.0)) for k in PARTS]
            print(f"| {name} | {g} | {pp(d['est']):+.2f} | [{pp(d['lo']):+.2f}, {pp(d['hi']):+.2f}] | {d['df']:.2f} | "
                  f"{d['q']:.3f} | {pp(sd[0]):.2f} | {pp(sd[1]):.2f} | {pp(sd[2]):.2f} | {pp(math.sqrt(d['var'])):.2f} |")

    print("\nper task (points; learning / retention):")
    for n in KEPT:
        r = {g: float(np.mean([level(n, pick[t][n], g)["est"] for t in AGENTS])) for g in ("test", "bc")}
        q = {g: float(np.mean([level(n, pick[t][n], g)["est"] for t in RANDOMS])) for g in ("test", "bc")}
        f = {g: level(n, fixed[n], g)["est"] for g in ("test", "bc")}
        out["per_task"][n] = {"rule": r, "random": q, "best_fixed": f}
        print(f"- {n}: rule {pp(r['test']):+.1f}/{pp(r['bc']):+.1f}; random {pp(q['test']):+.1f}/{pp(q['bc']):+.1f}; "
              f"best_fixed {pp(f['test']):+.1f}/{pp(f['bc']):+.1f}; H2 {pp(r['test'] - f['test']):+.1f}/"
              f"{pp(r['bc'] - f['bc']):+.1f}; H3 {pp(r['test'] - q['test']):+.1f}/{pp(r['bc'] - q['bc']):+.1f}")

    f1 = PILOT / "jl_analysis" / "final.md"
    d1 = json.loads(f1.read_text())["diffs"].get("agent-best_fixed") if f1.exists() else None
    out["jl1_agent-best_fixed"] = d1
    if d1:
        print("\njl1 agent - best_fixed: " + "; ".join(
            f"{g} {pp(d1[g]['est']):+.3f} [{pp(d1[g]['lo']):+.3f}, {pp(d1[g]['hi']):+.3f}] df {d1[g]['df']:.2f}"
            for g in SETS if g in d1 and "lo" in d1[g]))

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
