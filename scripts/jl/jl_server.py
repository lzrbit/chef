#!/usr/bin/env python3
"""Server side of the merged ("joint") loop, 11-19 (records/preregistrations/jl_prereg.md).

    python scripts/jl/jl_server.py setup                      # roots, plans, FM root, v044 / seeded / baseline job lists
    python scripts/jl/jl_server.py submit LOOP ROUND PROPS    # proposals -> LOOP/round<ROUND>.jobs and .json
    python scripts/jl/jl_server.py ledger LOOP OUT            # every probed config of each task with its proxies
    python scripts/jl/jl_server.py final LOOP TAG             # LOOP/final_choices.json -> JLF/jobs_final.<TAG>.txt

Probes (root JL = outputs/pilot/jloop): one full-length run per config at seed 1000 (the task's round-3 full steps of
its data x steps_mult, cl.combo, the config's lr), evaluated on P60 = the first 60 usable seeds of the dev and test0
groups (unsealed; round 3's locked test is a development set since 11-04); alpha < 1 scales the config's base run.
Proxies used here are learning = success on P60 minus v044's there; forgetting = dL on the task's (b)(c) tier from
the FM probe (JL_fm). Final (root JLF = outputs/pilot/jloop_full): the chosen configs and the fixed baselines at fresh
seeds 2000 and 3000, evaluated on the sealed itest0 + itest1 groups (learning) and round 3's retention groups (50
initial states each, unsealed). LOOP is a run's state dir (JL/loop_<tag>).

jl2 (JL2=1, records/preregistrations/jl2_prereg.md): probes stay in JL (a config already probed there is not trained again); the final
root is JLF = outputs/pilot/jl2_full, evaluated on the new sealed itest2 + itest3 groups; x_ext is not run. A final
adapter that jloop_full already trained (same task, arm and seed) is linked into JLF's train dir, so its job only
evaluates it (arm_job_combo.sh checks the manifest); setup writes JL/jobs_baselines2.txt and the shared initialization lists.

jl2 component ablation (records/preregistrations/jl2_prereg.md amendment 2, 11-27): once all of ABL_AGENTS have final_choices.json, every
`final` call writes JLF/ablation.json and rewrites JL/jobs_baselines2.txt as setup's list (jobs_baselines2.core.txt)
plus the ablation's jobs, so they run in the same final batch. Per task, the full config C is the rule pick made in
most of b1-b3 (ties: the earliest of b1-b3 whose pick is tied). Its ablations, at seeds 2000 and 3000:
  noaf   C without anti-forgetting: lam 0, ConSFT off, alpha 1, rep20 -> p;
  nomask C with pi0.5's own unmasked flow loss (cl.combo masked=false; arms "u_" + arm);
  nolr   C with lr 1e-4 and steps_mult 1 (data-side tuning off);
  px     C on half its dataset's frames and half takeover data (build_px.py, JLF/datasets/<task>/px_<data>;
         arms "px_" + arm).
"""
import argparse
import json
import math
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cl"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pilot"))
import jl_schema as S  # noqa: E402
from loop_server import KEPT, R3, dataset, full_steps, jobs_of, setup  # noqa: E402
from analyze_round3 import fm_delta, fm_file  # noqa: E402
from stats3 import load_round  # noqa: E402

PILOT = R3.parent
JL = PILOT / "jloop"
JL_FM = PILOT / "jloop_fm"
JLF = PILOT / "jloop_full"
R4FM = PILOT / "round3_fm"
SEED, FINAL_SEEDS = 1000, (2000, 3000)
ROBUST_SEED = 4000  # jl2 amendment 5 (11-28): the full config and j_none once more, a robustness check only
J_REP = {**S.DEFAULT, "data": "rep20"}  # jl2 amendment 6 (11-28): replay baseline, descriptive; not in SEEDED
P60_GROUPS, P60_N = ("dev", "test0"), 60
TEST_GROUPS = ("itest0", "itest1")
JLF1 = JLF
if S.JL2:
    JLF, TEST_GROUPS = PILOT / "jl2_full", ("itest2", "itest3")
EXT = PILOT / "external"  # optional takeover data
# fixed methods trained in JLF, plus "x_ext" (j_none on EXT). All four seeded methods: H1's comparator is the fixed
# rule's pick among their probes, per task, so any of them may be needed (prereg amendment 2, 11-23)
BASELINES = tuple(S.SEEDED)
JOB = "bash scripts/jl/arm_job_combo.sh"
ABL_AGENTS = ("b1", "b2", "b3")
if (JL / "ablation_agents.txt").exists():  # amendment 3: "b1,b2,b3" there if the runs are cut to 3 + 3
    ABL_AGENTS = tuple(t for t in (JL / "ablation_agents.txt").read_text().strip().split(",") if t)
ABLATIONS = ("noaf", "nomask", "nolr", "px")


def suite_task(n: str) -> tuple[str, int]:
    base, t = n.rsplit("_", 1)
    return base, int(t)


def usable(suite: str, task: int) -> list[int]:
    out = subprocess.run([sys.executable, "scripts/pilot/usable_seeds.py", suite, str(task)], capture_output=True,
                         text=True, cwd=Path(__file__).resolve().parents[2])
    if out.returncode != 0:
        raise SystemExit(f"{suite} task {task}: not ready ({out.stderr.strip()[-300:]})")
    return [int(x) for x in out.stdout.split()]


def p60(n: str) -> list[dict]:
    base, t = suite_task(n)
    groups, left = [], P60_N
    for g in P60_GROUPS:
        seeds = usable(f"{base}_wide_{g}", t)[:left]
        if seeds:
            groups.append({"suite": f"{base}_wide_{g}", "task": t, "seeds": seeds})
            left -= len(seeds)
    if left:
        raise SystemExit(f"{n}: only {P60_N - left} usable dev/test0 layouts, want {P60_N}")
    return groups


def final_plan(n: str) -> list[dict]:
    base, t = suite_task(n)
    groups = [{"suite": f"{base}_wide_{g}", "task": t, "seeds": usable(f"{base}_wide_{g}", t), "sealed": True} for g in TEST_GROUPS]
    main = json.loads((R3 / "plans" / f"{n}.main.json").read_text())
    groups += [{k: v for k, v in g.items() if k not in ("sealed", "archive")} for g in main if "_wide" not in g["suite"]]
    return groups


def program_of(data: Path) -> str:
    return json.loads((data / "pilot_summary.json").read_text()).get("arm")


def train_line(root: Path, n: str, c: dict, arm: str, seed: int, steps: int, plan: Path, data: Path, extra: dict | None = None) -> str:
    spec = S.learner_spec(c, program_of(data))
    spec["cfg"].update(extra or {})
    return (f"STEPS={steps} LR={c['lr']:g} {JOB} {root} {n} {arm} {seed} train {shlex.quote(json.dumps(spec))} {plan} {data}")


def scale_line(root: Path, n: str, arm: str, base_arm: str, seed: int, alpha: float, plan: Path) -> str:
    # The adapter must be trained before it is scaled.
    return f"{JOB} {root} {n} {arm} {seed} scale {base_arm} {alpha:g} {plan}"


def steps_of(full: dict, n: str, p: str, c: dict) -> int:
    return max(100, int(round(full_steps(full, n, p, c["data"], SEED) * c["steps_mult"])))


def reuse(root: Path, n: str, arm: str, seed: int) -> None:
    """jl2: link jloop_full's adapter of (n, arm, seed) into root's train dir (only an evaluation is left to do)."""
    if not (S.JL2 and root == JLF):
        return
    src, dst = JLF1 / "train" / f"{n}_{arm}_s{seed}", root / "train" / f"{n}_{arm}_s{seed}"
    if (src / "checkpoints" / "last" / "pretrained_model" / "adapter_model.safetensors").exists() and not dst.exists() and not dst.is_symlink():
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(src)


def arms_of(n: str, p: str, c: dict, data: Path | None = None, prefix: str | None = None) -> tuple[str, str]:
    """(base run's arm, config's arm): plain names on the config's own dataset, else prefix (default "x_") + name."""
    c = S.canon(c)
    if prefix is None:
        prefix = "" if data is None or data == dataset(n, p, c["data"]) else "x_"
    return prefix + S.arm(S.base(c)), prefix + S.arm(c)


def config_jobs(root: Path, n: str, p: str, full: dict, c: dict, seeds, plan: Path, data: Path | None = None,
                prefix: str | None = None, extra: dict | None = None) -> list[str]:
    """Jobs for config c (its base run first when alpha < 1), at the given seeds."""
    c = S.canon(c)
    ba, a = arms_of(n, p, c, data, prefix)
    data = data or dataset(n, p, c["data"])
    out = []
    for s in seeds:
        b = S.base(c)
        reuse(root, n, ba, s)
        if c["alpha"] != 1.0:
            reuse(root, n, a, s)
        if not (root / "done" / f"{n}_{ba}_s{s}").exists():
            out.append(train_line(root, n, b, ba, s, steps_of(full, n, p, b), plan, data, extra))
        if c["alpha"] != 1.0:
            out.append(scale_line(root, n, a, ba, s, c["alpha"], plan))
    return out


def px_dir(n: str, data: str) -> Path:
    return JLF / "datasets" / n / f"px_{data}"


def ablation_configs(n: str, p: str, c: dict) -> dict:
    """{ablation: (config, dataset or None, arm prefix or None, learner extra or None)} around the full config c."""
    c = S.canon(c)
    noaf = S.canon({**c, "lam": 0.0, "tau0": None, "alpha": 1.0, "data": "p" if c["data"] == "rep20" else c["data"]})
    return {"noaf": (noaf, None, None, None), "nomask": (c, None, "u_", {"masked": False}),
            "nolr": (S.canon({**c, "lr": 1e-4, "steps_mult": 1.0}), None, None, None), "px": (c, px_dir(n, c["data"]), "px_", None)}


def modal_choice() -> dict | None:
    """{task: (config, [runs that picked it])}: per task the rule pick made in most of ABL_AGENTS (ties: earliest run)."""
    picks = {}
    for t in ABL_AGENTS:
        f = JL / f"loop_{t}" / "final_choices.json"
        if not f.exists():
            return None
        picks[t] = json.loads(f.read_text())["rule"]
    out = {}
    for n in KEPT:
        arms = [S.arm(picks[t][n]["config"]) for t in ABL_AGENTS]
        top = max(arms.count(x) for x in arms)
        first = next(i for i, x in enumerate(arms) if arms.count(x) == top)
        out[n] = (S.canon(picks[ABL_AGENTS[first]][n]["config"]), [t for t, x in zip(ABL_AGENTS, arms) if x == arms[first]])
    return out


def write_ablation() -> None:
    """jl2: JLF/ablation.json and JL/jobs_baselines2.txt = core list + ablation jobs (nothing until b1-b3 all chose)."""
    m = modal_choice()
    if m is None:
        return
    _, prim, full = setup()
    jobs, rec = [], {"agents": list(ABL_AGENTS), "tasks": {}}
    for n in KEPT:
        c, by = m[n]
        r = {"full": {"config": c, "arm": S.arm(c), "text": S.text(c), "picked_by": by}}
        fp = JLF / "plans" / f"{n}.final.json"
        for k, (cc, data, prefix, extra) in ablation_configs(n, prim[n], c).items():
            if data is not None and not (data / "pilot_summary.json").exists():
                print(f"Optional external-data arm skipped, missing {data}")
                continue
            r[k] = {"config": cc, "arm": arms_of(n, prim[n], cc, data, prefix)[1], "text": S.text(cc), "same_as_full": False}
            r[k]["same_as_full"] = r[k]["arm"] == r["full"]["arm"]
            jobs += config_jobs(JLF, n, prim[n], full, cc, FINAL_SEEDS, fp, data, prefix, extra)
        for cc in (c, S.SEEDED["j_none"]):  # amendment 5: seed 4000 of the full config and of j_none
            jobs += config_jobs(JLF, n, prim[n], full, cc, (ROBUST_SEED,), fp)
        r["robust_seed"] = ROBUST_SEED
        jobs += config_jobs(JLF, n, prim[n], full, J_REP, FINAL_SEEDS, fp)  # amendment 6
        r["j_rep"] = {"config": S.canon(J_REP), "arm": S.arm(J_REP), "text": S.text(J_REP)}
        rec["tasks"][n] = r
    core = (JL / "jobs_baselines2.core.txt").read_text()
    jobs = list(dict.fromkeys(jobs))
    (JLF / "ablation.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n")
    (JL / "jobs_baselines2.txt").write_text(core + "".join(j + "\n" for j in jobs))
    print(f"ablation: {len(jobs)} jobs added to {JL / 'jobs_baselines2.txt'}")


def cmd_setup() -> int:
    _, prim, full = setup()
    for root in (JL, JLF):
        (root / "plans").mkdir(parents=True, exist_ok=True)
        if not (root / "config.json").exists():
            shutil.copy2(R3 / "config.json", root / "config.json")
    (JL_FM / "probe_set").mkdir(parents=True, exist_ok=True)
    for f in ("meta.json", "probe_set.npz"):
        if not (JL_FM / "probe_set" / f).exists():
            shutil.copy2(R4FM / "probe_set" / f, JL_FM / "probe_set" / f)
    if not (JL_FM / "v044.json").exists():
        shutil.copy2(R4FM / "v044.json", JL_FM / "v044.json")  # the FM run checks v044 against it bit for bit
    v044, seeded, base = [], [], []
    for n in KEPT:
        pp, fp = JL / "plans" / f"{n}.p60.json", JLF / "plans" / f"{n}.final.json"
        if not pp.exists():
            pp.write_text(json.dumps(p60(n)) + "\n")
        v044.append(f"{JOB} {JL} {n} v044 - v044 {pp}")
        for a, c in S.SEEDED.items():
            seeded += config_jobs(JL, n, prim[n], full, c, (SEED,), pp)
        if not fp.exists():
            try:
                plan = final_plan(n)
            except SystemExit as e:  # the itest groups are made by scripts/cl/make_itest.sh; run setup again after it
                print(f"{n}: final plan not written yet: {e}")
                continue
            fp.write_text(json.dumps(plan) + "\n")
        base.append(f"{JOB} {JLF} {n} v044 - v044 {fp}")  # in the final batch (jobs_baselines.txt), not round 0's list
        for a in BASELINES:
            base += config_jobs(JLF, n, prim[n], full, S.SEEDED[a], FINAL_SEEDS, fp)
        ext = EXT / n / "ext_takeover"
        if ext.is_dir() and not S.JL2:
            base += config_jobs(JLF, n, prim[n], full, S.SEEDED["j_none"], FINAL_SEEDS, fp, data=ext)
    seeded = list(dict.fromkeys(seeded))
    lists = (("jobs_v044.txt", v044), ("jobs_seeded.txt", seeded), ("jobs_baselines2.txt", base), ("jobs_baselines2.core.txt", base)) if S.JL2 else (("jobs_v044.txt", v044), ("jobs_seeded.txt", seeded), ("jobs_baselines.txt", base))
    for name, jobs in lists:
        (JL / name).write_text("".join(j + "\n" for j in jobs))
        print(f"{JL / name}: {len(jobs)} jobs")
    return 0


def cmd_submit(loop: Path, rnd: int, path: str) -> int:
    _, prim, full = setup()
    props = json.loads(Path(path).read_text())
    loop.mkdir(parents=True, exist_ok=True)
    rec, jobs = {"round": rnd, "tasks": {}}, []
    for n in KEPT:
        rec["tasks"][n] = []
        for item in props["tasks"].get(n, []):
            c = S.canon(item["config"])
            rec["tasks"][n].append({"config": c, "arm": S.arm(c), "why": item.get("why", ""), "by": item.get("by", "agent")})
            if c["alpha"] != 1.0:
                b = S.base(c)
                rec["tasks"][n].append({"config": b, "arm": S.arm(b), "why": f"{S.text(c)} 的底座", "by": "base"})
            jobs += config_jobs(JL, n, prim[n], full, c, (SEED,), JL / "plans" / f"{n}.p60.json")
    jobs = list(dict.fromkeys(jobs))
    (loop / f"round{rnd}.jobs").write_text("".join(j + "\n" for j in jobs))
    (loop / f"round{rnd}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n")
    print(f"round {rnd}: {len(jobs)} jobs -> {loop / f'round{rnd}.jobs'}")
    return 0


def cmd_ledger(loop: Path, out: str) -> int:
    cfg = json.loads((JL / "config.json").read_text())
    data = load_round(JL)  # the probe plans have no sealed group
    fp = json.loads((JL_FM / "probe_set" / "meta.json").read_text())["fingerprint"]
    lv, why, ref = fm_file(JL_FM / "v044.json", fp, None, "v044")
    if lv is None:
        raise SystemExit(f"{JL_FM}/v044.json: {why}")
    _, prim, _ = setup()
    rounds = sorted(loop.glob("round*.json"), key=lambda f: int(f.stem[5:])) if loop.is_dir() else []
    res, missing = {}, []
    for n in KEPT:
        groups = json.loads((JL / "plans" / f"{n}.p60.json").read_text())
        tier = {tuple(x) for k in ("b", "c") for x in cfg["tasks"][n]["tiers"][k]}

        def rate(arm: str, s):
            got, want = [], 0
            for g in groups:
                e = data.get((f"{n}/{arm}", s, g["suite"], g["task"]), {})
                got += [e[x] for x in g["seeds"] if x in e]
                want += len(g["seeds"])
            return (float(np.mean(got)) if len(got) == want else None), len(got)

        v, _ = rate("v044", None)
        entries = {a: {"config": S.canon(c), "arm": a, "round": 0, "by": "seed", "why": "固定方法，所有运行共用"} for a, c in S.SEEDED.items()}
        for f in rounds:
            rec = json.loads(f.read_text())
            for e in rec["tasks"].get(n, []):
                entries.setdefault(e["arm"], {**e, "round": rec["round"]})
        for e in entries.values():
            r, k = rate(e["arm"], SEED)
            f = JL_FM / n / f"{e['arm']}_s{SEED}.json"
            la = fm_file(f, fp, n, f"{e['arm']}_s{SEED}", ref)[0] if f.exists() else None
            dl = fm_delta(la, lv, tier, f"jl:{n}:{e['arm']}:bc") if la else {"n": 0}
            e.update(seeds={str(SEED): {"learn": None if r is None or v is None else r - v, "episodes": k, "dL": dl.get("est")}},
                     learn=None if r is None or v is None else r - v, dL=dl.get("est"), text=S.text(e["config"]))
            if e["learn"] is None or e["dL"] is None:
                missing.append(f"{n}/{e['arm']}")
        info = json.loads((R3 / "datasets" / n / prim[n] / "pilot_summary.json").read_text())
        res[n] = {"instruction": info.get("instruction"), "primary": prim[n], "v044_rate": v, "entries": list(entries.values())}
    Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    print(f"ledger -> {out}: " + ", ".join(f"{n} {len(r['entries'])}" for n, r in res.items()) + (f"; incomplete: {', '.join(missing)}" if missing else ""))
    return 0


def cmd_final(loop: Path, tag: str) -> int:
    _, prim, full = setup()
    ch = json.loads((loop / "final_choices.json").read_text())
    jobs = []
    for n in KEPT:
        for c in ch["tasks"][n]:
            jobs += config_jobs(JLF, n, prim[n], full, c, FINAL_SEEDS, JLF / "plans" / f"{n}.final.json")
    jobs = list(dict.fromkeys(jobs))
    out = JLF / f"jobs_final.{tag}.txt"
    out.write_text("".join(j + "\n" for j in jobs))
    print(f"final {tag}: {len(jobs)} jobs -> {out}")
    if S.JL2:
        write_ablation()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup")
    a = sub.add_parser("submit")
    a.add_argument("loop", type=Path)
    a.add_argument("round", type=int)
    a.add_argument("proposals")
    b = sub.add_parser("ledger")
    b.add_argument("loop", type=Path)
    b.add_argument("out")
    sub.add_parser("ablation")  # jl2: write_ablation() by hand (it also runs at every final)
    c = sub.add_parser("final")
    c.add_argument("loop", type=Path)
    c.add_argument("tag")
    x = ap.parse_args(argv)
    if getattr(x, "tag", "") and not x.tag.isalnum():
        ap.error("a run tag must be alphanumeric")
    if any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_./-" for c in str(PILOT)):
        ap.error("use a DATA_ROOT containing only letters, digits, slash, period, underscore and dash")
    if x.cmd == "setup":
        return cmd_setup()
    if x.cmd == "ablation":
        write_ablation()
        return 0
    if x.cmd == "submit":
        return cmd_submit(x.loop, x.round, x.proposals)
    return cmd_ledger(x.loop, x.out) if x.cmd == "ledger" else cmd_final(x.loop, x.tag)


if __name__ == "__main__":
    sys.exit(main())
