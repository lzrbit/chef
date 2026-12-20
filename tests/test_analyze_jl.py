"""analyze_jl (the merged loop's final analysis, 11-23) on made-up roots: no real result is read. Checks the
blinding gate, the cutoff, the completeness rule, the fixed rule's pick and the H1-before-H2 order."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "jl"))
import analyze_jl as A  # noqa: E402
import jl_schema as S  # noqa: E402

TEST = "{}_wide_itest0"
BC, TA = ("libero_10", 1), ("libero_10", 2)


@pytest.fixture(autouse=True)
def jl1_fixture(monkeypatch):
    # The synthetic plans and hypothesis names below come from the first study.
    monkeypatch.setattr(S, "JL2", False)


def make(tmp: Path, rates: dict, late: set = frozenset(), unblind: bool = True, runs=("a1", "a2", "r1", "r2"),
         seed4000: dict | None = None):
    """rates[(task, arm)] = (learn rate, bc rate, a rate); 40 layouts per set, seeds 2000/3000."""
    jl, jlf = tmp / "jl", tmp / "jlf"
    (jlf / "plans").mkdir(parents=True)
    (jlf / "done").mkdir()
    cfg = {"tasks": {}}
    rng, rng4 = np.random.default_rng(0), np.random.default_rng(4)  # seed 4000 draws apart: same data otherwise
    for n in A.KEPT:
        suite = n.rsplit("_", 1)[0]
        cfg["tasks"][n] = {"tiers": {"a": [list(TA)], "b": [list(BC)], "c": [], "d": []}}
        (jlf / "plans" / f"{n}.final.json").write_text(json.dumps([{"suite": TEST.format(suite), "task": 0, "seeds": list(range(40)), "sealed": True}]))
        d = jlf / "eval" / n
        (d / "sealed").mkdir(parents=True)
        for (m, arm), (pl, pb, pa) in rates.items():
            if m != n:
                continue
            seeds = [None] if arm == "v044" else list(A.SEEDS)
            for s in seeds + ([A.ROBUST_SEED] if (seed4000 or {}).get(arm) else []):
                pl, pb, pa = seed4000[arm] if s == A.ROBUST_SEED else rates[m, arm]
                tag = arm if s is None else f"{arm}_s{s}"
                for sub, (st, p) in ((d / "sealed", ((TEST.format(suite), 0), pl)), (d, (BC, pb)), (d, (TA, pa))):
                    with open(sub / f"results.{tag}.jsonl", "a") as f:
                        for e in range(40):
                            g = rng4 if s == A.ROBUST_SEED else rng
                            f.write(json.dumps({"tag": tag, "suite": st[0], "task_id": st[1], "seed": e, "success": float(g.random() < p)}) + "\n")
                if s is not None:
                    mk = jlf / "done" / f"{n}_{arm}_s{s}"
                    mk.touch()
                    # fixed dates (12-01): a marker dated today fell after jl1's cutoff once 11-28 had passed
                    os.utime(mk, (2e9, 2e9) if (n, arm) in late else (1.7e9, 1.7e9))
    (jlf / "config.json").write_text(json.dumps(cfg))
    if unblind:
        (jlf / "UNBLIND").touch()
    seeded = {a: S.canon(c) for a, c in S.SEEDED.items()}
    entries = [{"config": c, "arm": a, "by": "seed", "seeds": {"1000": {"learn": l, "dL": dl}}, "learn": l, "dL": dl}
               for (a, c), (l, dl) in zip(seeded.items(), ((0.3, 0.02), (0.25, 0.01), (0.1, 0.0), (0.4, 0.05)))]
    for t in runs:
        loop = jl / f"loop_{t}"
        loop.mkdir(parents=True)
        (loop / "ledger_r2.json").write_text(json.dumps({n: {"entries": entries} for n in A.KEPT}))
        pick = {n: {"config": seeded["j_kl"] if t.startswith("a") else seeded["j_none"]} for n in A.KEPT}
        rule = {n: {"config": seeded["j_retain"]} for n in A.KEPT}
        (loop / "final_choices.json").write_text(json.dumps({"agent": pick, "rule": rule}))
    return ["--jl", str(jl), "--jlf", str(jlf), "--agents", "a1,a2", "--randoms", "r1,r2", "--draws", "200"]


def rates(**over):
    r = {}
    for n in A.KEPT:
        r[n, "v044"] = (0.2, 0.8, 0.8)
        for b in (*S.SEEDED, "x_j_none"):
            r[n, b] = over.get(b, (0.5, 0.7, 0.7))
    return r


def run(tmp, args):
    out = tmp / "out.json"
    assert A.main(args + ["--out", str(out)]) == 0
    return json.loads(out.read_text())


def test_sealed_stays_sealed_without_unblind(tmp_path):
    with pytest.raises(SystemExit, match="UNBLIND"):
        A.main(make(tmp_path, rates(), unblind=False))


def test_fixed_rule_and_h1_h2(tmp_path):
    # the rule on the probes: best learning 0.4 (j_data), within 10 points j_none 0.3, smallest dL first -> j_none
    o = run(tmp_path, make(tmp_path, rates(j_kl=(0.9, 0.95, 0.9))))
    assert set(o["best_fixed"].values()) == {"j_none"}
    assert o["agent_runs"] == ["a1", "a2"] and o["random_runs"] == ["r1", "r2"]
    assert o["reading"]["agent-best_fixed"]["text"] == "成立"
    assert o["reading"]["agent-random"]["text"] in ("成立", "没有证明")


def test_h2_not_tested_when_h1_fails(tmp_path):
    o = run(tmp_path, make(tmp_path, rates(j_kl=(0.1, 0.3, 0.3))))
    assert o["reading"]["agent-best_fixed"]["text"] == "没有证明"
    assert o["reading"]["agent-random"]["text"] == "没有检验（H1 不成立）"


def test_late_or_missing_arm_leaves_the_run_out(tmp_path):
    o = run(tmp_path, make(tmp_path, rates(), late={(A.KEPT[0], "j_kl")}))
    assert o["agent_runs"] == [] and {"a1", "a2"} <= set(o["left_out"])
    assert "agent-best_fixed" not in o["diffs"]


def test_seed_4000_is_left_out_of_the_main_comparisons(tmp_path):
    # jl2 amendment 5: seed 4000 adapters only enter the robustness table; H1/H2 read seeds 2000 and 3000
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    o1 = run(a, make(a, rates(j_kl=(0.9, 0.95, 0.9))))
    o2 = run(b, make(b, rates(j_kl=(0.9, 0.95, 0.9)), seed4000={"j_kl": (0.0, 0.0, 0.0)}))
    for g in ("test", "bc"):
        assert o2["diffs"]["agent-best_fixed"][g]["est"] == pytest.approx(o1["diffs"]["agent-best_fixed"][g]["est"])
