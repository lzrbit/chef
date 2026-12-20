#!/usr/bin/env python3
"""Run from the package root with python evaluation/reproduce.py."""

import sys

sys.dont_write_bytecode = True

import numpy as np

from inference import BASE, FIXED, METRICS, NEW, TASKS, Study, average, check, load, read
from probes import diagnostics, probes, select, selection


def pp(values):
    return tuple(round(float(v) * 100) for v in values)


def show(label, estimates, reference, margin=None, expected=None):
    """Check printed points and bounds. Apply decision criteria at full precision."""
    intervals = [r.interval() for r in estimates]
    check(tuple(pp(v) for v in intervals), reference, label)
    text = "   ".join(f"{100*x:+6.2f} [{100*l:+6.2f}, {100*h:+6.2f}]" for x, l, h in intervals)
    decision = ""
    if margin is not None:
        met = bool(intervals[0][1] > margin and intervals[1][1] > 0)
        check(met, expected, f"{label} criteria")
        decision = "met" if met else "unmet"
    print(f"  {label:32} {text}  {decision}".rstrip())


def levels(study, runs, modal):
    print("\nPer-task learning / retention in pp       Spatial          Goal            Object")
    rows = [
        ("Naive SFT", [dict.fromkeys(TASKS, FIXED[0])], (38, -70, 20, -64, -12, -50)),
        ("Tuned SFT", [dict.fromkeys(TASKS, FIXED[1])], (65, -47, 7, -70, -11, -45)),
        ("KL anchor", [dict.fromkeys(TASKS, FIXED[2])], (21, -23, -10, -8, -2, -3)),
        ("RETAIN", [dict.fromkeys(TASKS, FIXED[3])], (10, -24, 22, -8, -10, -6)),
        ("CHEF most frequent", [modal], (72, -34, 36, 0, 3, -1)),
        ("CHEF", runs["b"], (71, -34, 32, -2, 1, -1)),
        ("Random search", runs["q"], (67, -44, 22, -8, -6, -4)),
    ]
    check([len(study.outcomes(n, BASE, "test")[0]) for n in TASKS], [82, 74, 94], "test sizes")
    base = np.array([[study.rate(n, BASE, g) for g in METRICS] for n in TASKS])
    check(pp(base.flatten()), (21, 97, 15, 96, 22, 89), "task base rates")
    check(pp(base.mean(axis=0)), (19, 94), "mean base rates")
    deviations = []
    means = {}
    for name, group, expected in rows:
        result = np.array([[[study.gain(n, run[n], g) for g in METRICS] for n in TASKS]
                           for run in group])
        for run in group:
            for n in TASKS:
                for g in METRICS:
                    rates = study.outcomes(n, run[n], g)[2].mean(axis=1)
                    deviations.extend(abs(rates - rates.mean()))
        cells = result.mean(axis=0)
        check(pp(cells.flatten()), expected, name)
        means[name] = cells.mean(axis=0)
        print(f"  {name:33}" + "  ".join(f"{x*100:+6.2f}/{y*100:+6.2f}" for x, y in cells))
    check(round(max(deviations)*100, 1), 4.3, "largest deviation from seed mean")
    print("\nMean changes in pp and absolute success rates in percent")
    print(f"  {'Base':22} {'':17} {100*base[:,0].mean():5.2f} / {100*base[:,1].mean():5.2f}")
    for (name, x), ref in zip(means.items(), [(15, -61), (21, -54), (3, -11), (8, -13),
                                             None, (34, -13), None]):
        if ref:
            check(pp(x), ref, name)
        absolute = x + base.mean(axis=0)
        if name in ("CHEF", "Naive SFT"):
            check(pp(absolute), (54, 81) if name == "CHEF" else (35, 33), name + " rates")
        print(f"  {name:22} {x[0]*100:+6.2f} / {x[1]*100:+6.2f}  "
              f"{absolute[0]*100:5.2f} / {absolute[1]*100:5.2f}")


def main_comparisons(data, study, runs, fixed, modal):
    print("\nMain comparisons in pp with 95% CIs          Learning                   Retention")
    naive = dict.fromkeys(TASKS, "j_none")
    tested = {n: select({a: (study.gain(n, a, "test"), -study.gain(n, a, "bc"))
                         for a in FIXED}) for n in TASKS}
    check(list(tested.values()), ["j_data", "j_retain", "j_kl"], "post hoc test selections")
    chef = {g: study.policy(runs["b"], g) for g in (*METRICS, "a")}
    comparisons = [
        ("H1 CHEF - naive", [naive], ((19, 10, 28), (48, 42, 54)), 0.),
        ("H2 CHEF - best fixed", [fixed], ((8, -1, 17), (8, 2, 13)), -.10),
        ("H3 CHEF - random", runs["q"], ((7, -2, 15), (6, 1, 11)), -.10),
        ("CHEF - test fixed (post hoc)", [tested], ((6, -3, 15), (6, 1, 12)), None),
    ]
    secondary = []
    for label, group, ref, margin in comparisons:
        diff = [chef[g] - study.policy(group, g, independent=True) for g in METRICS]
        show(label, diff, ref, margin, True)
        if margin == -.10:
            secondary.append((label, diff[1], chef["a"] - study.policy(group, "a", True)))
    third = Study(data, "main", third=True)
    for n in TASKS:
        for a in (modal[n], naive[n]):
            check(third.outcomes(n, a, "test")[1], [2000, 3000, 4000], "third seed")
    robust = [average([third.paired(n, modal[n], naive[n], g, f"jl:{n}:robust:{g}")
                       for n in TASKS]) for g in METRICS]
    show("Most frequent - naive, 3 seeds", robust, ((24, 17, 30), (49, 45, 54)), 0., True)
    print("\nRetention SE in pp, components from searches, layouts and seeds, then df")
    for (label, r, _), ref in zip(secondary, [(2.6, 1.1, 2., 1.2, 52), (2.3, 1.6, 1.4, 1., 21)]):
        parts = np.sqrt([r.variance, r.search, r.layout, r.seed]) * 100
        check((*np.round(parts, 1), round(r.df)), ref, label + " SE")
        print(f"  {label:32} " + "  ".join(f"{x:.3f}" for x in parts) + f"  {r.df:.2f}")
    print("\nTier (a) in pp")
    same = [study.policy([naive], "a").value, chef["a"].value]
    check(pp(same), (-75, -19), "tier (a) changes")
    print(f"  Naive and CHEF against base      {same[0]*100:+.2f}   {same[1]*100:+.2f}")
    for (label, _, r), ref in zip(secondary, [(6, -2, 14), (3, -2, 9)]):
        show(label, [r], (ref,))


def controls(study):
    print("\nPaired controls and ablations in pp           Learning                   Retention")
    groups = read("comparators")

    def compare(x, y, key, tasks=TASKS):
        def arm(n, label):
            return label if label == "j_none" else groups[n][label]
        return [average([study.paired(n, arm(n, x), arm(n, y), g, f"jl:{n}:{key}:{g}")
                         for n in tasks]) for g in METRICS]
    show("Replay - naive", compare("j_rep", "j_none", "jrep:replay-naive"),
         ((0, -6, 7), (23, 17, 29)))
    show("Most frequent - replay", compare("full", "j_rep", "jrep:full-replay"),
         ((21, 14, 28), (26, 21, 32)))
    show("Full - no anti-forgetting", compare("full", "noaf", "abl_noaf"),
         ((12, 6, 18), (42, 36, 47)))
    changed = [n for n in TASKS if groups[n]["full"] != groups[n]["nolr"]]
    check(changed, [TASKS[0]], "optimizer reset")
    show("Full - reset optimizer, Spatial", compare("full", "nolr", "abl_nolr", changed),
         ((26, 15, 37), (20, 10, 31)))
    show("Unmasked flow loss - full", compare("nomask", "full", "abl_nomask"),
         ((2, -2, 6), (-2, -6, 2)))
    show("Extra takeover data - full", compare("px", "full", "abl_px"),
         ((-13, -20, -7), (-7, -13, -2)))


def transfer(data, fixed):
    print("\nS1 transfer in pp                            Learning                   Retention")
    s1 = Study(data, "s1")

    def compare(x, y):
        def arm(n, label):
            return {"transfer": "j847d9315", "best_fixed": fixed[n]}.get(label, label)
        return [average([s1.paired(n, arm(n, x), arm(n, y), g, f"s1:{n}:{x}-{y}:{g}")
                         for n in NEW]) for g in METRICS]
    for x, label, bounds, margin in [
        ("j_none", "Recipe - naive", ((-32, -37, -26), (60, 55, 65)), 0.),
        ("best_fixed", "Recipe - best fixed", ((-36, -41, -30), (43, 39, 47)), -.10),
        ("j_data", "Recipe - tuned SFT", ((-38, -44, -31), (65, 61, 70)), -.10)
    ]:
        show(label, compare("transfer", x), bounds, margin, False)
    show("Recipe - base", compare("transfer", BASE), ((1, -2, 4), (-4, -7, -1)))
    for x, name, expected in [("best_fixed", "Best fixed", (37, -47)),
                              ("j04eccf17", "Unscaled", (43, -29))]:
        delta = [r.value for r in compare(x, BASE)]
        check(pp(delta), expected, "S1 " + name)
        print(f"  {name + ' - base':32} {100*delta[0]:+6.2f}                     {100*delta[1]:+6.2f}")
    show("Unscaled - naive (post hoc)", compare("j04eccf17", "j_none"),
         ((10, 4, 17), (35, 30, 41)))
    show("Scaled - unscaled (post hoc)", compare("j847d9315", "j04eccf17"),
         ((-42, -47, -36), (25, 20, 29)))


def sequential(data):
    print("\nS2 changes in pp by stage, learned-task mean / retention, then final BWT")
    seq = Study(data, "s2")
    orders = {"A": TASKS, "B": (TASKS[2], TASKS[0], TASKS[1])}
    refs = {"A_none": (-58, -39), "B_none": (-78, -21),
            "A_full": (-22, -13), "B_full": (-21, -21)}
    for order, tasks in orders.items():
        for policy in ("none", "rep", "full"):
            ctx = f"{order}_{policy}"
            stages = []
            task_gains = []
            for k in range(1, 4):
                a = f"{ctx}_k{k}"
                gains = [seq.gain(n, a, "test") for n in tasks]
                task_gains.append(gains)
                stages.append((np.mean(gains[:k]), np.mean([seq.gain(n, a, "bc") for n in TASKS])))
            bwt = np.mean([task_gains[-1][i] - task_gains[i][i] for i in (0, 1)])
            if ctx in refs:
                check(pp([stages[-1][1], bwt]), refs[ctx], ctx)
            if ctx == "A_none":
                check(pp([stages[0][0], stages[1][0], task_gains[1][0]]), (38, 2, -20), ctx)
            if ctx == "A_full":
                check(pp([stages[1][0], stages[2][0]]), (46, 30), ctx)
                check(pp([row[0] for row in task_gains]), (73, 46, 45), ctx)
            print(f"  {ctx:12}" + "    ".join(f"{x*100:+6.2f}/{y*100:+6.2f}" for x, y in stages)
                  + f"    {bwt*100:+6.2f}")
    print("\nS2 pooled order contrasts in pp                 ACC                      Retention")
    for x, ref in [("full", ((35, 30, 39), (47, 43, 51))), ("rep", ((6, 1, 11), (11, 7, 15)))]:
        diff = []
        for g, metric in zip(METRICS, ("acc", "ret")):
            estimates = [average([seq.paired(n, f"{o}_{x}_k3", f"{o}_none_k3", g,
                                             f"s2:{o}:{x}-none:{metric}:{n}") for n in TASKS])
                         for o in orders]
            diff.append(average(estimates))
        show(("CHEF" if x == "full" else "Replay") + " - naive", diff, ref,
             0. if x == "full" else None, True)


def goal_case(data, scores, modal):
    n = TASKS[1]
    case = [("RETAIN", "j_retain", 40, .1573),
            ("Round 1 with replay", "jd1695227", 38, .0285),
            ("Round 2 with replay", modal[n], 52, .0445)]
    print("\nGoal case, probe learning in pp and mean loss increase")
    for label, arm, gain, loss in case:
        x, y = scores[n][arm]
        check((round(100*x), round(y, 4)), (gain, loss), label)
        print(f"  {label:32} {100*x:+6.2f}    {y:.5f}")
    print("  Test outcomes in base, naive, RETAIN and most frequent order")
    for unit, expected in [(("libero_goal_swap_wide_itest2", 1, 1607), [0, 1, 0, 1]),
                           (("libero_goal", 4, 14), [1, 0, 1, 1])]:
        outcomes = [int(data["main", n, a, None if a == BASE else 2000][unit])
                    for a in (BASE, "j_none", "j_retain", modal[n])]
        check(outcomes, expected, "Goal episode")
        print(f"  {unit[0]} task {unit[1]} seed {unit[2]}    ", *outcomes)


def main():
    print("Checking 109,808 episodes, 288,800 loss samples and recorded candidate sets")
    data = load()
    scores = probes(data)
    print("\nDevelopment selections in Spatial, Goal and Object order")
    runs, fixed, modal = selection(scores)
    study = Study(data, "main")
    levels(study, runs, modal)
    main_comparisons(data, study, runs, fixed, modal)
    controls(study)
    sequential(data)
    transfer(data, fixed)
    print("\nFirst study, agent choice against best fixed")
    first = Study(data, "first")
    diff = [first.policy(runs["a"], g) - first.policy([fixed], g) for g in METRICS]
    show("First study", diff, ((9, 0, 19), (3, -19, 25)))
    check(round(diff[0].interval()[1] * 100, 1), -.5, "first study lower bound")
    print("\nProbe diagnostics, post hoc")
    diagnostics(study, scores, fixed)
    goal_case(data, scores, modal)
    print("\nAll checks passed. The three S1 comparisons fail the learning criterion as reported.")


if __name__ == "__main__":
    main()
