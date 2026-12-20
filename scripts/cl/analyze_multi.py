"""Shared-arm covariance adjustment and the preregistered confidence intervals."""
import math
from collections import Counter

import numpy as np
from scipy.stats import norm, t as student


def shared(vbar: float, q: int, n: int) -> float:
    """The part of a mean's variance that the runs' shared arms add: vbar (Q - n) / (n (n - 1)) (0 for n = 1)."""
    return 0.0 if n < 2 else vbar * (q - n) / (n * (n - 1))


def per_run(levels: dict, arms: dict, tasks: list) -> dict:
    """agent or rule over R runs, the run as the unit. levels[t][n] = {est, var}; arms[t][n] = arm name."""
    runs = list(levels)
    R, T = len(runs), len(tasks)
    L = [float(np.mean([levels[t][n]["est"] for n in tasks])) for t in runs]
    est = float(np.mean(L))
    extra = 0.0
    for n in tasks:
        vbar = float(np.mean([levels[t][n]["var"] for t in runs]))
        q = sum(m * m for m in Counter(arms[t][n] for t in runs).values())
        extra += shared(vbar, q, R) / T**2
    vectors = len({tuple(arms[t][n] for n in tasks) for t in runs})
    if R < 2:
        return {"est": est, "var": float(np.mean([sum(levels[t][n]["var"] for n in tasks) / T**2 for t in runs])),
                "parts": [], "n": R, "distinct": vectors}
    s2n = float(np.var(L, ddof=1)) / R
    parts = [(s2n, vectors - 1)] if vectors > 1 else []
    return {"est": est, "var": s2n + extra, "parts": parts, "n": R, "distinct": vectors}


def per_task(levels: dict, arms: dict, tasks: list) -> dict:
    """random over K draws, each task on its own (draws pick each task independently)."""
    draws = list(levels)
    K, T = len(draws), len(tasks)
    est, var, parts = [], 0.0, []
    for n in tasks:
        xs = [levels[t][n]["est"] for t in draws]
        vbar = float(np.mean([levels[t][n]["var"] for t in draws]))
        c = Counter(arms[t][n] for t in draws)
        est.append(float(np.mean(xs)))
        if K < 2:
            var += vbar / T**2
            continue
        s2n = float(np.var(xs, ddof=1)) / K
        var += (s2n + shared(vbar, sum(m * m for m in c.values()), K)) / T**2
        if len(c) > 1:
            parts.append((s2n / T**2, len(c) - 1))
    return {"est": float(np.mean(est)), "var": var, "parts": parts, "n": K, "distinct": None}


def single(levels: dict, tasks: list) -> dict:
    T = len(tasks)
    return {"est": float(np.mean([levels[n]["est"] for n in tasks])), "var": sum(levels[n]["var"] for n in tasks) / T**2,
            "parts": [], "n": 1, "distinct": 1}


def interval(est: float, var: float, parts: list) -> dict:
    """est with its 95% interval; parts = [(s² part of the variance, its df)] for Welch-Satterthwaite."""
    den = sum(c * c / d for c, d in parts if c > 0 and d > 0)
    df = var * var / den if den > 0 else math.inf
    q = float(student.ppf(0.975, df)) if math.isfinite(df) else float(norm.ppf(0.975))
    half = q * math.sqrt(max(var, 0.0))
    return {"est": est, "lo": est - half, "hi": est + half, "var": var, "df": df, "q": q}


def pct(x: float) -> str:
    return f"{100 * x:+.0f}"


def show(r: dict) -> str:
    if "lo" not in r:
        return f"{pct(r['est'])}（没有区间）"
    df = "∞" if not math.isfinite(r["df"]) else f"{r['df']:.1f}"
    return f"{pct(r['est'])} [{pct(r['lo'])}, {pct(r['hi'])}]（df {df}）"
