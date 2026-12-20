import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm, t as student

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "cl"))
import analyze_multi as M  # noqa: E402

V = 0.0004  # an evaluation variance (2 points standard error)
TASKS = ["t1", "t2", "t3"]


def lv(est: float, var: float = V) -> dict:
    return {"est": est, "var": var}


def test_per_task_distinct_and_shared_arms():
    one = ["t1"]
    d = M.per_task({"a": {"t1": lv(0.1)}, "b": {"t1": lv(0.2)}, "c": {"t1": lv(0.3)}}, {"a": {"t1": "x"}, "b": {"t1": "y"}, "c": {"t1": "z"}}, one)
    assert math.isclose(d["var"], np.var([0.1, 0.2, 0.3], ddof=1) / 3) and d["parts"][0][1] == 2
    same = M.per_task({k: {"t1": lv(0.2)} for k in "abc"}, {k: {"t1": "x"} for k in "abc"}, one)
    assert math.isclose(same["var"], V) and same["parts"] == []  # one shared arm: its evaluation variance
    two = M.per_task({"a": {"t1": lv(0.2)}, "b": {"t1": lv(0.2)}, "c": {"t1": lv(0.4)}}, {"a": {"t1": "x"}, "b": {"t1": "x"}, "c": {"t1": "y"}}, one)
    assert math.isclose(two["var"], np.var([0.2, 0.2, 0.4], ddof=1) / 3 + V * (5 - 3) / (3 * 2)) and two["parts"][0][1] == 1


def test_per_run_takes_the_run_as_the_unit():
    lev = {"r1": {n: lv(x) for n, x in zip(TASKS, (0.1, 0.3, 0.2))}, "r2": {n: lv(x) for n, x in zip(TASKS, (0.2, 0.2, 0.2))},
           "r3": {n: lv(x) for n, x in zip(TASKS, (0.3, 0.1, 0.3))}}
    arms = {r: {n: f"{r}{n}" for n in TASKS} for r in lev}
    d = M.per_run(lev, arms, TASKS)
    L = [0.2, 0.2, 0.7 / 3]
    assert math.isclose(d["est"], np.mean(L)) and math.isclose(d["var"], np.var(L, ddof=1) / 3) and d["parts"][0][1] == 2
    arms["r2"] = dict(arms["r1"])  # r1 and r2 pick the same arms on every task: 2 distinct choice vectors
    lev["r2"] = dict(lev["r1"])
    d = M.per_run(lev, arms, TASKS)
    L = [0.2, 0.2, 0.7 / 3]
    assert math.isclose(d["var"], np.var(L, ddof=1) / 3 + 3 * V * (5 - 3) / (3 * 2) / 9) and d["parts"][0][1] == 1


def test_interval_uses_welch_satterthwaite():
    r = M.interval(0.0, 0.01, [(0.005, 2), (0.005, 2)])
    assert math.isclose(r["df"], 4.0) and math.isclose(r["hi"], student.ppf(0.975, 4) * 0.1)
    r = M.interval(0.0, 0.01, [])  # no s² part: the normal quantile
    assert not math.isfinite(r["df"]) and math.isclose(r["hi"], norm.ppf(0.975) * 0.1)

