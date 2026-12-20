"""analyze_s1 (S1, the recipe on three new tasks, 12-01) on a made-up root: no real result is read. Checks the blinding
gate, the main reading, the secondary readings, the cutoff and best_fixed equal to a final arm."""
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "supp"))
import analyze_s1 as A  # noqa: E402

BC, TA = ("libero_10", 1), ("libero_10", 2)
N_EP = 60


def make(tmp: Path, rates: dict, best: dict | None, late: set = frozenset(), unblind: bool = True):
    """rates[name] = (learn, bc, a) success rates per task; name in v044, j_none, j_data, transfer, j_retain, j_kl."""
    root = tmp / "s1"
    (root / "plans").mkdir(parents=True)
    (root / "done").mkdir()
    cfg = {"tasks": {}}
    for n in A.P.TASKS:
        base, tid = n.rsplit("_", 1)
        cfg["tasks"][n] = {"tiers": {"a": [list(TA)], "b": [list(BC)], "c": [], "d": []}}
        test = (f"{base}_wide_itest4", int(tid))
        (root / "plans" / f"{n}.final.json").write_text(json.dumps(
            [{"suite": test[0], "task": test[1], "seeds": list(range(N_EP)), "sealed": True},
             {"suite": BC[0], "task": BC[1], "seeds": list(range(N_EP))}, {"suite": TA[0], "task": TA[1], "seeds": list(range(N_EP))}]))
        d = root / "eval" / n
        (d / "sealed").mkdir(parents=True)
        for name, (pl, pb, pa) in rates.items():
            arm = A.ARMS.get(name, name)
            for s in [None] if name == "v044" else list(A.P.FINAL_SEEDS):
                tag = arm if s is None else f"{arm}_s{s}"
                rng = np.random.default_rng(zlib.crc32(f"{n}:{arm}:{s}".encode()))
                for sub, (st, p) in ((d / "sealed", (test, pl)), (d, (BC, pb)), (d, (TA, pa))):
                    with open(sub / f"results.{tag}.0of2.jsonl", "a") as f:
                        for e in range(N_EP):
                            f.write(json.dumps({"tag": tag, "suite": st[0], "task_id": st[1], "seed": e, "success": float(rng.random() < p)}) + "\n")
                if s is not None:
                    mk = root / "done" / f"{n}_{arm}_s{s}"
                    mk.touch()
                    os.utime(mk, (2e9, 2e9) if name in late else (1.7e9, 1.7e9))  # fixed dates: not today's
    (root / "config.json").write_text(json.dumps(cfg))
    if best is not None:
        (root / "best_fixed.json").write_text(json.dumps(best))
    if unblind:
        (root / "UNBLIND").touch()
    return ["--root", str(root), "--draws", "200", "--out", str(tmp / "o.json")]


def rates(**over):
    r = {"v044": (0.2, 0.8, 0.8), "j_none": (0.4, 0.2, 0.2), "j_data": (0.5, 0.15, 0.2), "transfer": (0.85, 0.75, 0.7),
         "j_retain": (0.3, 0.75, 0.7), "j_kl": (0.25, 0.75, 0.75)}
    r.update(over)
    return r


def run(tmp, args):
    assert A.main(args) == 0
    return json.loads((tmp / "o.json").read_text())


def test_stays_sealed_without_unblind(tmp_path):
    with pytest.raises(SystemExit, match="UNBLIND"):
        A.main(make(tmp_path, rates(), {n: "j_retain" for n in A.P.TASKS}, unblind=False))


def test_main_and_secondary_readings(tmp_path):
    o = run(tmp_path, make(tmp_path, rates(), {n: "j_retain" for n in A.P.TASKS}))
    m = o["diffs"]["transfer-j_none"]
    assert o["reading"]["transfer-j_none"] == {"holds": True, "text": "迁移成立"}
    assert m["test"]["est"] == pytest.approx(0.45, abs=0.1) and m["bc"]["est"] == pytest.approx(0.55, abs=0.1)
    # best_fixed (j_retain): learns less, keeps as much: learning above the -10 margin, retention not above 0
    assert o["diffs"]["transfer-best_fixed"]["test"]["est"] == pytest.approx(0.55, abs=0.1)
    assert o["reading"]["transfer-best_fixed"]["holds"] is False
    assert o["reading"]["transfer-j_data"]["holds"] is True
    assert o["levels"]["transfer"]["test"]["est"] == pytest.approx(0.65, abs=0.1)
    assert set(o["per_task"]) == set(A.P.TASKS)


def test_late_arm_is_not_read(tmp_path):
    o = run(tmp_path, make(tmp_path, rates(), {n: "j_retain" for n in A.P.TASKS}, late={"j_retain"}))
    assert o["reading"]["transfer-best_fixed"] == {"holds": None, "text": "缺正式结果"}
    assert "transfer-best_fixed" not in o["diffs"] and o["incomplete"]["best_fixed"] == list(A.P.TASKS)
    assert o["reading"]["transfer-j_none"]["holds"] is True


def test_no_best_fixed_file(tmp_path):
    o = run(tmp_path, make(tmp_path, rates(), None))
    assert o["reading"]["transfer-best_fixed"]["text"] == "缺正式结果"


def test_best_fixed_can_be_a_final_arm(tmp_path):
    best = dict(zip(A.P.TASKS, ("j_none", "j_retain", "j_data")))
    o = run(tmp_path, make(tmp_path, rates(), best))
    n0 = A.P.TASKS[0]
    assert o["per_task"][n0]["best_fixed"] == o["per_task"][n0]["j_none"]
    assert "best_fixed 是 j_none" in o["reading"]["transfer-best_fixed"]["text"]
