"""analyze_s2 (S2 task sequences, 11-28) on a made-up root: the blinding gate, the levels and the main reading."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "supp"))
import analyze_s2 as A  # noqa: E402

BC = ("libero_10", 1)


def make(tmp: Path, rate, unblind=True):
    """rate(sub, stage, task_or_None) -> success probability; None = the retention tier."""
    root = tmp / "s2"
    (root / "plans").mkdir(parents=True)
    plan, cfg = [], {"tasks": {}}
    for n in A.TASKS:
        base, tid = n.rsplit("_", 1)
        plan.append({"suite": f"{base}_wide_itest2", "task": int(tid), "seeds": list(range(30)), "sealed": True})
        cfg["tasks"][n] = {"tiers": {"a": [], "b": [list(BC)], "c": [], "d": []}}
    (root / "plans" / "s2.json").write_text(json.dumps(plan))
    (tmp / "cfg.json").write_text(json.dumps(cfg))
    rng = np.random.default_rng(0)

    def write(sub, tag, p_of):
        d = root / "eval" / sub
        (d / "sealed").mkdir(parents=True, exist_ok=True)
        for g in plan:
            n = f"{g['suite'].split('_wide_')[0]}_{g['task']}"
            with open(d / "sealed" / f"results.{tag}.jsonl", "a") as f:
                for e in g["seeds"]:
                    f.write(json.dumps({"tag": tag, "suite": g["suite"], "task_id": g["task"], "seed": e, "success": float(rng.random() < p_of(n))}) + "\n")
        with open(d / f"results.{tag}.jsonl", "a") as f:
            for e in range(30):
                f.write(json.dumps({"tag": tag, "suite": BC[0], "task_id": BC[1], "seed": e, "success": float(rng.random() < p_of(None))}) + "\n")

    write("seq", "v044", lambda n: rate("seq", 0, n))
    for o in A.ORDERS:
        for arm in ("none", "full"):
            sub = f"{o}_{arm}"
            for k in (1, 2, 3):
                for s in A.SEEDS:
                    write(sub, f"{sub}_k{k}_s{s}", lambda n, sub=sub, k=k: rate(sub, k, n))
    if unblind:
        (root / "UNBLIND").touch()
    return ["--root", str(root), "--cfg", str(tmp / "cfg.json"), "--arms", "none,full", "--draws", "200", "--out", str(tmp / "o.json")]


def test_stays_sealed_without_unblind(tmp_path):
    with pytest.raises(SystemExit, match="UNBLIND"):
        A.main(make(tmp_path, lambda *a: 0.5, unblind=False))


def test_full_beats_none_on_acc_and_retention(tmp_path):
    def rate(sub, k, n):
        if sub == "seq":
            return 0.1 if n else 0.9
        good = sub.endswith("full")
        return (0.8 if good else 0.4) if n else (0.85 if good else 0.4)
    assert A.main(make(tmp_path, rate)) == 0
    o = json.loads((tmp_path / "o.json").read_text())
    d = o["diffs"]["full-none"]
    assert d["holds"] is True and d["acc"]["est"] == pytest.approx(0.4, abs=0.1) and d["ret"]["est"] == pytest.approx(0.45, abs=0.1)
    assert o["levels"]["A_none"]["acc"]["est"] == pytest.approx(0.3, abs=0.1)
