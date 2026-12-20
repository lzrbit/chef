"""Round-3 statistics : crossed bootstrap intervals for arm differences.

Results are namespaced by their eval subdirectory, the new task the adapter was trained for: load_round names arms
"<task>/<arm>" (e.g. libero_goal_swap_1/guided3), so the same arm name of two tasks stays two arms on a retention task
they share. A key written by two directories (an episode both in sealed/ and outside it, or two rounds merged without
a prefix) is an error, never a silent overwrite.

Every adapter is evaluated on the same layouts with the same evaluation seeds, so layouts and training seeds are
crossed, not nested. The interval of a difference A - B is
    est +- 1.96 sqrt(Var_layout + s2_A / S_A + s2_B / S_B),
Var_layout from a cluster bootstrap over layouts (initial states), shared by both arms so the pairing is kept, on the
seed-averaged outcome of each episode: B = 10000, the generator seeded from sha256 of the comparison's name, units and
clusters in sorted order, so a result never depends on the process's hash seed. s2_X is the variance one training
seed adds to an adapter of arm X. Over a set of seed pairs (two seeds of one arm give one degree of freedom),
    s2 = mean over the pairs of [(d^2 - Var_layout(d)) / 2], d = rate(s1) - rate(s2), at least 0,
each arm paired on its own task's evaluation group. s2_X is the larger of two such values: pooled over the arms of
X's kind across tasks (every D_ref arm; every same-snapshot arm, whichever program it repairs with; ...) and pooled
over every arm with several seeds. A kind without seed pairs gets the all-arms value. Small-data arms such as D_ref
differ much more between seeds than the program arms (rounds 1-2), so the all-arms value alone would make their
intervals too narrow. v044 has no training seed (its term is 0).

"""

import collections
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

EQUIV = 0.10
BOUNDARY = 0.005  # half a point: the margin of the 边界 note


def rng_for(name: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha256(name.encode()).hexdigest()[:12], 16))


def parse_tag(tag: str) -> tuple[str, int | None]:
    """'guided3_s1000' -> ('guided3', 1000); 'v044' -> ('v044', None)."""
    tag = tag.removesuffix("_wide")
    arm, _, s = tag.rpartition("_s")
    return (arm, int(s)) if arm and s.isdigit() else (tag, None)


def load_round(round_dir: Path, sealed: bool = False, prefix: str = "") -> dict:
    """{(arm, train_seed, suite, task_id): {eval_seed: success}} with arm "<prefix><eval subdir>/<arm>"; train_seed
    None for v044. Sealed results (round 3's locked test) only with sealed=True, which the caller may set only once
    the round is complete. An episode written by two directories (an eval subdirectory and its sealed/) is an error;
    one a directory holds more than once (round 3's v044 plan evaluates dev1's seeds again within dev3) counts once,
    with its mean outcome."""
    if sealed and not (round_dir / "UNBLIND").exists():
        raise SystemExit(f"{round_dir}/UNBLIND does not exist: the locked test stays sealed until every adapter is done")
    outcomes: dict = collections.defaultdict(lambda: collections.defaultdict(list))
    source: dict = {}
    for d in sorted(p for p in (round_dir / "eval").glob("*") if p.is_dir()):
        for sub in [d] + ([d / "sealed"] if sealed else []):
            for f in sorted(sub.glob("results.*.jsonl")):
                for line in f.read_text().splitlines():
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    arm, seed = parse_tag(r["tag"])
                    key = (f"{prefix}{d.name}/{arm}", seed, r["suite"], r["task_id"])
                    if source.setdefault((key, r["seed"]), sub) != sub:
                        raise ValueError(f"{key}, eval seed {r['seed']}: written by two directories, {source[key, r['seed']]} and {sub}")
                    outcomes[key][r["seed"]].append(float(r["success"]))
    return {key: {ev: float(np.mean(ys)) for ev, ys in sorted(evs.items())} for key, evs in outcomes.items()}


def merge(*datas: dict) -> dict:
    """Several load_round results as one; a key that two of them have is an error."""
    out: dict = {}
    for data in datas:
        for k, v in data.items():
            if k in out:
                raise ValueError(f"{k}: written by two directories (give each round its own prefix)")
            out[k] = v
    return out


def task_of(arm: str) -> str:
    """The namespace of a loaded arm: '<prefix><eval subdir>'."""
    if "/" not in arm:
        raise ValueError(f"arm {arm!r} has no task: arms are named '<eval subdir>/<arm>' (load_round)")
    return arm.rsplit("/", 1)[0]


def kind(arm: str) -> str:
    """An arm's kind across tasks: its name without the task; the same-snapshot arms (same_<program>) are one kind."""
    task_of(arm)
    base = arm.rsplit("/", 1)[1]
    return "same" if base.startswith("same_") else base


def seeds_of(data: dict, arm: str) -> list:
    task_of(arm)
    return sorted({k[1] for k in data if k[0] == arm}, key=lambda s: (s is None, s))


def episodes(data: dict, arm: str, tasks: list[tuple[str, int]]) -> dict:
    """{train_seed: {(suite, task, eval_seed): success}} over the given evaluation tasks."""
    out: dict = collections.defaultdict(dict)
    for seed in seeds_of(data, arm):
        for suite, task in tasks:
            for ev, y in data.get((arm, seed, suite, task), {}).items():
                out[seed][(suite, task, ev)] = y
    return out


def cluster_var(diff_by_unit: dict, rng: np.random.Generator, draws: int) -> float:
    """Bootstrap variance of the mean episode difference, resampling initial states (suite, task, seed % 50)."""
    clusters: dict = collections.defaultdict(list)
    for (suite, task, ev), d in sorted(diff_by_unit.items()):
        clusters[(suite, task, ev % 50)].append(d)
    keys = sorted(clusters)
    sums = np.array([sum(clusters[k]) for k in keys])
    counts = np.array([len(clusters[k]) for k in keys])
    pick = rng.integers(0, len(sums), (draws, len(sums)))
    return float(np.var(sums[pick].sum(1) / counts[pick].sum(1)))


class SeedVariance:
    """s2 of one adapter, per arm, on one kind of evaluation set (rule in the module docstring). groups:
    {task: [(suite, task_id), ...]}, the evaluation group each task's arms are paired on."""

    def __init__(self, data: dict, groups: dict, draws: int = 2000):
        self.terms: dict = {}  # arm -> one term per seed pair
        for arm in sorted({k[0] for k in data}):
            tasks = groups.get(task_of(arm))
            if not tasks:
                continue
            eps = episodes(data, arm, tasks)
            seeds = [s for s in eps if s is not None and eps[s]]
            for i, s1 in enumerate(seeds):
                for s2 in seeds[i + 1 :]:
                    common = sorted(set(eps[s1]) & set(eps[s2]))
                    if len(common) < 10:
                        continue
                    diff = {u: eps[s1][u] - eps[s2][u] for u in common}
                    d = float(np.mean(list(diff.values())))
                    var = cluster_var(diff, rng_for(f"s2:{arm}:{s1}:{s2}:{tasks}"), draws)
                    self.terms.setdefault(arm, []).append((d * d - var) / 2)

    def without(self, *arms: str) -> "SeedVariance":
        """The same estimate with some arms left out (the A/A check leaves out the arm it tests)."""
        sv = copy.copy(self)
        sv.terms = {a: t for a, t in self.terms.items() if a not in arms}
        return sv

    def pooled(self, of_kind: str | None = None) -> tuple[float | None, int]:
        """(s2 pooled over the seed pairs of every arm, or of one kind's arms, None without pairs; pairs used)."""
        ts = [t for a, v in self.terms.items() if of_kind is None or kind(a) == of_kind for t in v]
        return (max(0.0, float(np.mean(ts))) if ts else None), len(ts)

    def of(self, arm: str) -> float:
        """s2 of one adapter of this arm: the larger of its kind's value and the all-arms value."""
        if kind(arm) == "v044":
            return 0.0
        return max(self.pooled(kind(arm))[0] or 0.0, self.pooled()[0] or 0.0)


def result(name: str, est: float, var: float, **extra) -> dict:
    half = 1.96 * math.sqrt(var)
    lo, hi = est - half, est + half
    return {"name": name, **extra, "est": est, "lo": lo, "hi": hi, "var": var, "outcome": outcome(lo, hi), "note": note(lo, hi)}


def compare(data: dict, a: str, b: str, tasks: list[tuple[str, int]], s2, name: str, draws: int = 10000,
            seeds_a: list | None = None, seeds_b: list | None = None) -> dict:
    """A - B over the evaluation tasks: estimate, interval, outcome. Episodes are those every seed of both arms has.
    s2: a SeedVariance (each arm its own s2), or one number for both arms (0: evaluation noise only)."""
    ea, eb = episodes(data, a, tasks), episodes(data, b, tasks)
    sa = [s for s in (seeds_a or list(ea)) if ea.get(s)]
    sb = [s for s in (seeds_b or list(eb)) if eb.get(s)]
    common = sorted(set.intersection(*(set(ea[s]) for s in sa), *(set(eb[s]) for s in sb))) if sa and sb else []
    if not common:
        return {"name": name, "n": 0}
    diff = {u: float(np.mean([ea[s][u] for s in sa]) - np.mean([eb[s][u] for s in sb])) for u in common}
    est = float(np.mean(list(diff.values())))
    s2a, s2b = (s2.of(a), s2.of(b)) if isinstance(s2, SeedVariance) else (s2, s2)
    var = cluster_var(diff, rng_for(name), draws)
    var += (s2a / len(sa) if sa != [None] else 0) + (s2b / len(sb) if sb != [None] else 0)
    return result(name, est, var, n=len(common), seeds=(len(sa), len(sb)))


def pooled(results: list[dict], name: str) -> dict:
    """Equal-weight mean over tasks (independent evaluations, stratified by task), with its interval and outcome."""
    rs = [r for r in results if r.get("n")]
    if not rs:
        return {"name": name, "tasks": 0, "outcome": "不适用"}
    return result(name, float(np.mean([r["est"] for r in rs])), sum(r["var"] for r in rs) / len(rs) ** 2, tasks=len(rs))


def outcome(lo: float, hi: float) -> str:
    if lo > 0:
        return "有效"
    if hi < 0:
        return "显著更差"
    if lo > -EQUIV and hi < EQUIV:
        return "等价"
    return "不确定"


def small(lo: float, hi: float) -> bool:
    """The note 差小于 10 个点: an 有效 or 显著更差 interval that lies inside (-10, +10) points."""
    return (lo > 0 or hi < 0) and lo > -EQUIV and hi < EQUIV


def note(lo: float, hi: float) -> str:
    notes = ["差小于 10 个点"] if small(lo, hi) else []
    label = (outcome(lo, hi), small(lo, hi))
    if any((outcome(lo + x, hi + y), small(lo + x, hi + y)) != label for x in (-BOUNDARY, 0, BOUNDARY) for y in (-BOUNDARY, 0, BOUNDARY)):
        notes.append("边界")
    return "；".join(notes)


def fmt(r: dict) -> str:
    if not r.get("n") and not r.get("tasks"):
        return "–"
    s = f"{100 * r['est']:+.0f} [{100 * r['lo']:+.0f}, {100 * r['hi']:+.0f}] {r['outcome']}"
    return s + (f"（{r['note']}）" if r.get("note") else "")


def holm(ps: list[float]) -> list[float]:
    """Holm's step-down adjusted p-values, in the input order: the k-th smallest p times (m - k + 1), then the
    cumulative maximum along that order, at most 1."""
    adj, run = [1.0] * len(ps), 0.0
    for k, i in enumerate(sorted(range(len(ps)), key=lambda i: (ps[i], i))):
        run = max(run, min(1.0, ps[i] * (len(ps) - k)))
        adj[i] = run
    return adj


def exact_bootstrap(d: list[int]) -> tuple[float, float, float]:
    """Mean of paired differences in {-1, 0, 1} and its exact bootstrap percentile interval. A bootstrap sample of n
    holds i of the +1s and j of the -1s, (i, j, n - i - j) ~ Multinomial(n; observed shares); its mean is (i - j) / n,
    and the bounds are the 2.5% and 97.5% quantiles of that distribution (the smallest value whose CDF reaches the
    level). All differences equal give a zero-width interval, which does not mean there is no uncertainty."""
    n, plus, minus = len(d), sum(x == 1 for x in d), sum(x == -1 for x in d)
    if not n or sum(x == 0 for x in d) + plus + minus != n:
        raise ValueError(f"exact_bootstrap needs paired differences in {{-1, 0, 1}}, got {sorted(set(d))}")
    share = {"i": plus / n, "j": minus / n, "k": (n - plus - minus) / n}
    pmf: dict = collections.defaultdict(float)
    for i in range(n + 1):
        for j in range(n + 1 - i):
            counts = {"i": i, "j": j, "k": n - i - j}
            if any(c and not share[x] for x, c in counts.items()):
                continue
            lp = math.lgamma(n + 1) + sum(c * math.log(share[x]) - math.lgamma(c + 1) if c else 0.0 for x, c in counts.items())
            pmf[i - j] += math.exp(lp)
    xs = sorted(pmf)
    cdf = np.cumsum([pmf[x] for x in xs])
    lo, hi = (xs[int(np.searchsorted(cdf, q - 1e-12))] / n for q in (0.025, 0.975))
    return (plus - minus) / n, lo, hi
