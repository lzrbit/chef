"""Paired layout bootstrap and search uncertainty for CHEF."""

import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import norm, t

DATA = Path(__file__).resolve().parent / "data"
BASE = "v044"
TASKS = ("libero_spatial_swap_0", "libero_goal_swap_1", "libero_object_swap_0")
NEW = ("libero_spatial_swap_7", "libero_goal_swap_4", "libero_object_swap_2")
METRICS = ("test", "bc")
FIXED = ("j_none", "j_data", "j_kl", "j_retain")


def read(name):
    return json.loads((DATA / (name + ".json")).read_text(encoding="utf-8"))


def check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label} expected {expected}, got {actual}")


TIERS = read("tiers")
REPLAY_SEEDS = read("replay_seeds")


def load():
    """Index all episodes and verify each evaluation against the planned layout IDs."""
    plans = read("plans")
    expected = {(k, n): {(s, i, e) for s, i, seeds in plan for e in seeds}
                for k, tasks in plans.items() for n, plan in tasks.items()}
    records = defaultdict(dict)
    with gzip.open(DATA / "episodes.csv.gz", "rt", encoding="ascii") as f:
        rows = csv.reader(f)
        next(rows)
        for study, ctx, arm, seed, suite, task, ev, y, steps in rows:
            key = study, ctx, arm, int(seed) if seed else None
            unit = suite, int(task), int(ev)
            if unit in records[key] or y not in ("0", "1") or int(steps) <= 0:
                raise ValueError(f"Invalid or duplicate episode {key} {unit}")
            records[key][unit] = float(y)
    for (study, ctx, arm, seed), rows in records.items():
        plan = expected[study, "s2" if study == "s2" else ctx]
        if rows.keys() != plan:
            raise ValueError(f"Unpaired observations for {study} {ctx} {arm} {seed}")
    for k, ctx, arm, seed in records:
        if arm == BASE:
            check(seed, None, "base policy")
        elif k in ("dev", "s1_dev"):
            check(seed, 1000, "probe training seed")
        else:
            for s in (2000, 3000):
                if (k, ctx, arm, s) not in records:
                    raise ValueError(f"Missing seed {s} for {k} {ctx} {arm}")
    check(sum(map(len, records.values())), 109808, "episode count")
    return records


def cluster_var(units, delta, name, draws):
    """Resample clusters in a stable order and renormalize by sampled episode count."""
    seed = REPLAY_SEEDS.get(name)
    if seed is None:
        seed = int(hashlib.sha256(name.encode()).hexdigest()[:12], 16)
    clusters = [(s, i, e % 50) for s, i, e in units]
    indices = {key: i for i, key in enumerate(sorted(set(clusters)))}
    ids = [indices[key] for key in clusters]
    sums = np.bincount(ids, weights=delta)
    sizes = np.bincount(ids)
    picks = np.random.default_rng(seed).integers(0, len(sums), size=(draws, len(sums)))
    means = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    return float(np.var(means))


@dataclass(frozen=True)
class Estimate:
    value: float
    layout: float = 0.
    seed: float = 0.
    # Each independent search variance carries its own degrees of freedom.
    parts: tuple = ()

    @property
    def search(self):
        return sum(v for v, df in self.parts)

    @property
    def variance(self):
        return self.layout + self.seed + self.search

    @property
    def df(self):
        den = sum(v ** 2 / df for v, df in self.parts if df)
        return self.variance ** 2 / den if den else math.inf

    def interval(self):
        q = t.ppf(.975, self.df) if math.isfinite(self.df) else norm.ppf(.975)
        half = q * math.sqrt(self.variance)
        return self.value, self.value - half, self.value + half

    def __sub__(self, other):
        return Estimate(self.value - other.value, self.layout + other.layout,
                        self.seed + other.seed, self.parts + other.parts)


def average(rows):
    """Equal-weight mean for independent paired comparisons."""
    n = len(rows)
    return Estimate(float(np.mean([r.value for r in rows])),
                    sum(r.layout for r in rows) / n ** 2,
                    sum(r.seed for r in rows) / n ** 2)


class Study:
    """One seed-variance pool per study and outcome, also per task for S2."""

    def __init__(self, data, study, third=False):
        self.study = study
        self.tasks = NEW if study == "s1" else TASKS
        self.records = defaultdict(dict)
        for (k, ctx, arm, seed), rows in data.items():
            if k == study and (third or seed != 4000):
                self.records[ctx, arm][seed] = rows
        self.groups = {}
        for n in self.tasks:
            ctx = self.context(n, BASE)
            prefix, index = n.rsplit("_", 1)
            self.groups[n, "test"] = sorted({
                (s, i) for s, i, _ in self.records[ctx, BASE][None]
                if s.startswith(prefix + "_wide_") and i == int(index)
            })
            for g in ("bc", "a"):
                self.groups[n, g] = [tuple(z) for tier in g for z in TIERS[n][tier]]

    def context(self, n, arm):
        if self.study != "s2":
            return n
        return "seq" if arm == BASE else arm.rsplit("_k", 1)[0]

    @lru_cache(None)
    def outcomes(self, n, arm, g):
        rows = self.records[self.context(n, arm), arm]
        seeds = sorted(rows)
        group = self.groups[n, g]
        units = sorted(u for u in rows[seeds[0]] if u[:2] in group)
        if not units:
            raise ValueError(f"No observations for {n} {arm} {g}")
        values = np.array([[rows[s][u] for u in units] for s in seeds])
        return units, seeds, values

    def rate(self, n, arm, g):
        return float(self.outcomes(n, arm, g)[2].mean())

    def gain(self, n, arm, g):
        return self.rate(n, arm, g) - self.rate(n, BASE, g)

    @lru_cache(None)
    def seed_pool(self, g, seq_task):
        terms = defaultdict(list)
        for ctx, arm in sorted(self.records):
            if arm == BASE:
                continue
            n = seq_task or ctx
            units, seeds, y = self.outcomes(n, arm, g)
            for i, j in combinations(range(len(seeds)), 2):
                delta = y[i] - y[j]
                name = f"s2:{ctx}/{arm}:{seeds[i]}:{seeds[j]}:{self.groups[n, g]}"
                noise = cluster_var(units, delta, name, 2000)
                terms[arm].append((delta.mean() ** 2 - noise) / 2)
        pooled = np.mean([x for values in terms.values() for x in values])
        return {a: max(0., float(pooled), float(np.mean(v))) for a, v in terms.items()}

    @lru_cache(None)
    def paired(self, n, a, b, g, name):
        if a == b:
            return Estimate(0.)
        u, sa, ya = self.outcomes(n, a, g)
        v, sb, yb = self.outcomes(n, b, g)
        check(u, v, name)
        delta = ya.mean(axis=0) - yb.mean(axis=0)
        layout = cluster_var(u, delta, name, 10000)
        pool = self.seed_pool(g, n if self.study == "s2" else None)
        seed = sum(pool[x] / len(s) for x, s in ((a, sa), (b, sb)) if x != BASE)
        return Estimate(float(delta.mean()), layout, seed)

    def level(self, n, a, g):
        return self.paired(n, a, BASE, g, f"jl:{n}:{a}-v044:{g}")

    def policy(self, runs, g, independent=False):
        """CHEF couples tasks within each search. Random search draws per task."""
        count, nt = len(runs), len(self.tasks)
        columns = [[self.level(n, run[n], g) for run in runs] for n in self.tasks]
        if count == 1:
            return average([c[0] for c in columns])
        layout = seed = 0.
        parts = []
        for n, col in zip(self.tasks, columns):
            freq = Counter(run[n] for run in runs)
            q = sum(v ** 2 for v in freq.values())
            share = (q - count) / (count * (count - 1) * nt ** 2)
            layout += share * np.mean([r.layout for r in col])
            seed += share * np.mean([r.seed for r in col])
            if independent and len(freq) > 1:
                var = np.var([r.value for r in col], ddof=1) / (count * nt ** 2)
                parts.append((var, len(freq) - 1))
        means = np.mean([[r.value for r in col] for col in columns], axis=0)
        if not independent:
            distinct = len({tuple(run[n] for n in self.tasks) for run in runs})
            if distinct > 1:
                parts.append((np.var(means, ddof=1) / count, distinct - 1))
        return Estimate(float(means.mean()), layout, seed, tuple(parts))
