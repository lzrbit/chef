"""Compute development probes and select candidates before reading test outcomes."""

import csv
import hashlib
import json
import gzip
from collections import Counter, defaultdict
from statistics import median

import numpy as np
from scipy.stats import rankdata

from inference import BASE, DATA, FIXED, METRICS, NEW, TASKS, TIERS, check, read


def probes(data):
    """Return development gain and paired mean loss increase for each task and arm."""
    losses = defaultdict(dict)
    with gzip.open(DATA / "losses.csv.gz", "rt", encoding="ascii") as f:
        reader = csv.reader(f)
        next(reader)
        for n, a, suite, task, demo, frame, value in reader:
            sample = (suite, int(task), int(demo), int(frame))
            if sample in losses[n, a]:
                raise ValueError(f"Repeated sample {n} {a} {sample}")
            losses[n, a][sample] = float(value)
    check(sum(map(len, losses.values())), 288800, "loss samples")
    scores = defaultdict(dict)
    for (k, n, a, seed), rows in data.items():
        if k not in ("dev", "s1_dev") or a == BASE:
            continue
        check(seed, 1000, "probe seed")
        check(len(rows), 60, "probe layouts")
        gain = np.mean(list(rows.values())) - np.mean(list(data[k, n, BASE, None].values()))
        ref = losses[n, BASE]
        monitor = {tuple(x) for g in "bc" for x in TIERS[n][g]}
        check({u[:2] for u in ref}, monitor, "loss tiers")
        check(losses[n, a].keys(), ref.keys(), f"paired losses {n} {a}")
        change = np.mean([val - ref[u] for u, val in losses[n, a].items()])
        scores[n][a] = float(gain), float(change)
    return scores


def select(scores, arms=FIXED, floor=None):
    if floor is None:
        floor = max(scores[a][0] for a in arms) - .10
    eligible = (a for a in arms if scores[a][0] >= floor - 1e-12)
    return min(eligible, key=lambda a: (scores[a][1], a))


def adapter(config):
    """Settings that require training. Interpolation can reuse the same adapter."""
    return tuple(sorted((k, v) for k, v in config.items() if k != "alpha"))


def selection(scores):
    recorded = read("choices")
    cfg = read("configurations")
    for a, params in cfg.items():
        if a.startswith("j") and a not in FIXED:
            encoded = json.dumps(params, sort_keys=True).encode()
            check(a, "j" + hashlib.sha1(encoded).hexdigest()[:8], "configuration ID")
    seeded = {adapter(cfg[x]) for x in FIXED}
    candidates = defaultdict(list)
    with (DATA / "candidates.csv").open(encoding="ascii") as f:
        for row in csv.DictReader(f):
            candidates[row["run"], row["context"]].append(row)
    fixed = {n: select(scores[n]) for n in TASKS + NEW}
    check([fixed[n] for n in TASKS + NEW], ["j_data", "j_retain", "j_retain",
          "j_data", "j_data", "j_retain"], "fixed selections")
    runs = defaultdict(list)
    for kind in "arbq":
        total = Counter()
        for i in "123":
            tag = kind + i
            picks = {}
            bases = set()
            for n in TASKS:
                entries = candidates[tag, n]
                arms = [r["arm"] for r in entries]
                check(len(arms), len(set(arms)), f"unique entries {tag} {n}")
                check({r["arm"] for r in entries if r["source"] == "seed"}, set(FIXED), "round 0")
                floor, loss = scores[n][fixed[n]]
                pick = select(scores[n], arms, floor if kind in "bq" else None)
                check(pick, recorded[tag]["rule"][n], f"rule {tag} {n}")
                picks[n] = recorded[tag]["agent"][n] if kind == "a" else pick
                total["replaced"] += int(pick != fixed[n])
                for r in entries:
                    a = r["arm"]
                    if r["source"] == "seed":
                        continue
                    gain, change = scores[n][a]
                    total["entries"] += 1
                    total["eligible"] += int(gain >= floor - 1e-12)
                    if r["source"] == "base":
                        continue
                    total["explicit"] += 1
                    if gain >= floor - 1e-12:
                        total["passed"] += 1
                        total["improved"] += int(change < loss)
                    base = adapter(cfg[a])
                    if base not in seeded:
                        bases.add((n, base))
            runs[kind].append(picks)
            if kind in "bq":
                check(len(bases), 7 if kind == "b" else 18, f"new adapters {tag}")
                print(f"  {tag}   {'  '.join(picks.values())}    {len(bases)} new adapters")
        if kind in "bq":
            fields = ("explicit", "passed", "improved", "entries", "eligible", "replaced")
            expected = (54, 24, 24, 68, 25, 8) if kind == "b" else (54, 25, 7, 78, 31, 3)
            check(tuple(total[k] for k in fields), expected, "candidate counts")
            print(f"  {total['passed']}/54 proposals met the floor, {total['improved']} also reduced loss")
            print(f"  Including unscaled entries, {total['eligible']}/{total['entries']} met the floor"
                  f" and {total['replaced']}/9 selections replaced the fixed choice")
    # Counter retains insertion order for ties.
    modal = {n: Counter(run[n] for run in runs["b"]).most_common(1)[0][0] for n in TASKS}
    check(modal, {n: row["full"] for n, row in read("comparators").items()}, "most frequent")
    winners = [cfg[a] for run in runs["b"] for a in run.values()]
    recipe = {k: median(c[k] for c in winners) for k in ("lr", "steps_mult", "lam", "alpha")}
    recipe["data"] = Counter(c["data"] for c in winners).most_common(1)[0][0]
    check({c["tau0"] for c in winners}, {None}, "ConSFT disabled in every selection")
    recipe["tau0"] = None
    check(recipe, cfg["j847d9315"], "S1 recipe")
    check({**recipe, "alpha": 1.}, cfg["j04eccf17"], "unscaled recipe")
    print("  Best fixed on training tasks   ", *[fixed[n] for n in TASKS])
    print("  Best fixed on transfer tasks   ", *[fixed[n] for n in NEW])
    print(f"  Distilled recipe  {recipe['data']}  lambda {recipe['lam']}  lr {recipe['lr']}  "
          f"step multiplier {recipe['steps_mult']}  alpha {recipe['alpha']}  ConSFT off")
    return runs, fixed, modal


def diagnostics(study, scores, fixed):
    """Within-task midranks and a task-stratified configuration bootstrap."""
    tables = []
    gaps = []
    agreement = []
    for n in TASKS:
        arms = sorted(a for a in scores[n] if (n, a) in study.records)
        rows = []
        for a in arms:
            dev, loss = scores[n][a]
            test, retention, same = [study.gain(n, a, g) for g in (*METRICS, "a")]
            gaps.append(dev - test)
            if a != fixed[n]:
                agreement.append((dev >= scores[n][fixed[n]][0]) ==
                                 (test >= study.gain(n, fixed[n], "test")))
            seeds = [value - study.rate(n, BASE, g) for g in METRICS
                     for value in study.outcomes(n, a, g)[2].mean(axis=1)]
            rows.append([dev, loss, test, retention, same, *seeds])
        tables.append(np.array(rows))
    sizes = list(map(len, tables))
    check(sizes, [9, 6, 10], "probe coverage")
    check((sum(agreement), len(agreement), sum(x > 0 for x in gaps), round(np.mean(gaps)*100, 1)),
          (21, 22, 22, 8.5), "probe agreement")
    print(f"  Floor agreement {sum(agreement)}/{len(agreement)}, overestimates "
          f"{sum(x > 0 for x in gaps)}/{len(gaps)}, mean gap {100*np.mean(gaps):+.2f} pp")
    rng = np.random.default_rng(0)
    samples = [[np.arange(n)] for n in sizes]
    for _ in range(4000):
        for ids, n in zip(samples, sizes):
            ids.append(rng.integers(0, n, n))
    scaled = []
    for table, ids, n in zip(tables, samples, sizes):
        ranks = rankdata(table[np.array(ids)], axis=1)
        scaled.append((ranks - 1) / (n - 1) - .5)
    ranks = np.concatenate(scaled, axis=1)
    pairs = [
        ("Probe gain / learning", 0, 2, (.80, .47, .95)),
        ("Loss / retention", 1, 3, (-.78, -.96, -.41)),
        ("Loss / tier (a)", 1, 4, (-.74, -.94, -.33)),
        ("Probe gain / retention", 0, 3, (.30,)),
        ("Loss / learning", 1, 2, (-.17,)),
        ("Seed agreement on learning", 5, 6, (.82,)),
        ("Seed agreement on retention", 7, 8, (.87,)),
    ]
    for name, i, j, expected in pairs:
        x, y = ranks[:, :, i], ranks[:, :, j]
        rho = (x*y).sum(1) / np.sqrt((x*x).sum(1) * (y*y).sum(1))
        values = (rho[0], *np.quantile(rho[1:], [.025, .975]))
        check(tuple(round(v, 2) for v in values[:len(expected)]), expected, name)
        print(f"  {name:32} {rho[0]:+.4f} [{values[1]:+.4f}, {values[2]:+.4f}]")
