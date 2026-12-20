"""Wide-jitter initial states for one LIBERO-PRO task (pilot layouts, research_plan.md "试点阶段").

LIBERO-PRO's 50 initial states per task differ only by 1-3 cm of object jitter with identical robot joints, so a
policy trained on some of them can pass the others by memorising one layout. This widens, by --widen metres on each
side, the table regions the task's movable objects start in, samples new layouts with LIBERO's placement sampler
and writes them as suite <suite>_wide (rounds 1-2) or <suite>_wide_<group> (round 3: one suite per group of at most
50 layouts, e.g. train0, dev, test0): that task gets the widened BDDL and the new states, every other task links to
the original files, so task ids, order and step limits stay those of the base suite.

State k comes from seed seed_offset + k. seed_offset is a multiple of 50, so evaluating with that seed picks state
(seed % 50) = k and places the fixtures exactly as here (LIBERO seeds the global RNG with it). Generation is
deterministic (the same seed gives the same state bit for bit), which --revalidate relies on.

Usable layouts, rule version 2 (docs/pilot_round3_design.md section 3). A seed is rejected, for these reasons, when
after LIBERO's 10 settling steps and at most SETTLE more
  unsettled      something still moves faster than RESTING;
  goal_at_start  the goal already holds;
  tipped         a movable object's tilt differs by more than TIPPED from how it lies in the original layout;
  off_table      a movable object ends beyond OFF_TABLE in x or y, or was placed above FLOOR_Z and ends below it
                 (objects the sampler puts into each other are shot apart, up to 14 m);
  displaced      a movable object ends more than DISPLACED away, horizontally, from where the sampler put it;
  verify         (--verify) reset through the evaluation env, some body is more than VERIFY_TOL from its pose here
                 (goal_swap/1 test0 seed 1218: a bowl leaning on the wine bottle burst away, 26 cm).
Rule version 1 (phase 0, until 2026-11-02 evening) had only the first three, and checked a few groups as a whole.

The record, <init file>.json, is what usable_seeds.py and round3.py read:
  usable_rule_version  2
  usable_seeds         seeds that pass every rule, ascending; layouts are taken from the front
  usable_seeds_v1      what rule version 1 kept (phase 0 used these), for comparison only
  reasons              {seed: [reason, ...]} for every seed of the group not in usable_seeds
  unsettled, goal_at_start, tipped, off_table, displaced, verify_failed
                       the details: [seed, max |qvel|]; seed; [seed, [object, ...]]; [seed, [object, ...]];
                       [seed, [[object, metres], ...]]; [seed, body, metres]
  sampled, poses       {seed: {body: [x, y, z, qw, qx, qy, qz]}} where the sampler put each body, and in the saved state
  sha256               of the init file; widen, seed_offset, n and widened_regions as generated
  verify               written by --verify: passed (true), usable_seeds (what it left: every one reset within
                       tolerance), sha256 (of the init file it checked), tolerance_m, max_diff_m {seed: metres} over
                       every seed it reset, dropped [seed, ...], max_steps, at
A record without usable_rule_version is version 1. A group is ready for use only when usable_rule_version == 2,
verify.passed, verify.usable_seeds == usable_seeds and verify.sha256 == sha256 == the init file's hash: not_ready()
below (usable_seeds.py --check). --verify resets every seed in usable_seeds each time it runs, so a rerun never trusts
an earlier attempt; if more than a tenth of them (and more than 2) come back moved, it fails and changes nothing, as
the evaluation path itself must have changed. --revalidate brings a version-1 record to version 2 from a replay of its
generation, which must reproduce the saved states and poses exactly; it never rewrites the init file.

    python scripts/pilot/make_wide_states.py --suite libero_spatial_swap --task 0 --widen 0.08 --group test0 --seed-offset 1200
    python scripts/pilot/make_wide_states.py --suite libero_spatial_swap --task 0 --group test0 --verify
    python scripts/pilot/make_wide_states.py --suite libero_spatial_swap --task 0 --group test0 --revalidate
"""

import argparse
import datetime
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from aprpt.envs.libero import N_INIT_STATES, PRO_DATA, PRO_FARM, get_suite

TIPPED = 0.6  # rad of change in an object's tilt from how it lies in the original layout: fallen over
SETTLE = 50  # extra no-op steps at most for objects placed on others (a bowl on the ramekin is still dropping after
# LIBERO's own 10); the state is saved once nothing moves faster than RESTING
RESTING = 0.1
OFF_TABLE = 0.7  # m from the table centre in x or y; the widened start regions end within about 0.4
FLOOR_Z = 0.5  # m, between the floor (0) and the table top (about 0.9)
DISPLACED = 0.10  # m, horizontally, between the sampler's placement and the saved state
VERIFY_TOL = 0.005  # m. Objects still creep by up to a few mm during the evaluation's 10 wait steps (a saved state
# counts as at rest below RESTING): 0.1-4.1 mm on 2026-11-02, when 1e-4 proved too tight. A layout that does not come
# back as generated moves centimetres.
RULE_VERSION = 2
RULES = ("unsettled", "goal_at_start", "tipped", "off_table", "displaced")  # at generation; --verify adds "verify"
V1_REASONS = RULES[:3]
NOOP = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)  # LIBERO's dummy action: hold the pose, gripper open


def widen_bddl(text: str, widen: float) -> tuple[str, list[str]]:
    objects = set()
    block = re.search(r"\(:objects(.*?)\)\s*\(:", text, re.S)
    for line in block.group(1).splitlines():
        if " - " in line:
            objects.update(line.split(" - ")[0].split())
    starts = {region for obj, region in re.findall(r"\((?:On|In)\s+(\w+)\s+(\w+)\)", text) if obj in objects}
    pattern = re.compile(r"\((\w+)\s*\(:target\s+(\w+)\)\s*\(:ranges\s*\(\s*((?:\(\s*[-\d.\s]+\)\s*)+)\)")
    widened, out = [], text
    for m in reversed(list(pattern.finditer(text))):
        full = f"{m.group(2)}_{m.group(1)}"
        if full not in starts:
            continue
        tuples = []
        for t in re.findall(r"\(([-\d.\s]+)\)", m.group(3)):
            x1, y1, x2, y2 = map(float, t.split())
            tuples.append(f"({x1 - widen:.4f} {y1 - widen:.4f} {x2 + widen:.4f} {y2 + widen:.4f})")
        out = out[: m.start(3)] + "\n              " + "\n              ".join(tuples) + "\n            " + out[m.end(3) :]
        widened.append(full)
    return out, widened


def poses(inner) -> dict[str, list[float]]:
    """World position and wxyz quaternion of every object and fixture body LIBERO tracks."""
    d = inner.sim.data
    return {name: [*map(float, d.body_xpos[bid]), *map(float, d.body_xquat[bid])] for name, bid in inner.obj_body_id.items()}


def tilt(quat_wxyz: list[float]) -> float:
    w, x, y, z = quat_wxyz
    return float(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1.0, 1.0)))  # angle of the body z axis from world z


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_record(path: Path, meta: dict) -> None:
    tmp = path.with_suffix(".json.tmp")  # never leave a half-written record behind
    tmp.write_text(json.dumps(meta, indent=1))
    tmp.replace(path)


def not_ready(meta: dict, init: Path) -> str:
    """Why a group's layouts may not be used yet, or "" when they may (see the module docstring)."""
    if meta.get("usable_rule_version") != RULE_VERSION:
        return f"usable rule version {meta.get('usable_rule_version', 1)}, not {RULE_VERSION} (run --revalidate)"
    v = meta.get("verify") or {}
    if v.get("passed") is not True or v.get("usable_seeds") != meta["usable_seeds"]:
        return "the current usable seeds have not passed --verify"
    if not v.get("sha256") == meta["sha256"] == sha256(init):
        return "the init file changed after verification"
    return ""


def generate(suite: str, out_name: str, task_id: int, seed_offset: int, n: int, settle: bool) -> dict:
    """Sample and settle the group's layouts: the states to save, and what the rules judge them by."""
    from lerobot.envs.libero import LiberoEnv

    src, wide = get_suite(suite), get_suite(out_name)
    # how each object lies in the original layout: some lie on their side by design (LIBERO-object's milk carton)
    ref = LiberoEnv(src, task_id, suite, obs_type="pixels_agent_pos", observation_height=64, observation_width=64)
    ref._ensure_env()
    ref.init_state_id = 0
    ref.reset(seed=0)
    upright = {k: tilt(v[3:]) for k, v in poses(ref._env.env).items()}
    ref.close()
    env = LiberoEnv(wide, task_id, out_name, obs_type="pixels_agent_pos", init_states=False, observation_height=64, observation_width=64)
    env._ensure_env()
    inner = env._env.env
    n_init = len(inner.object_property_initializers)  # same trim as LiberoSuiteEnv.reset (reset drift fix)
    placed, reset = [], env._env.reset

    def reset_and_record():
        # LeRobot's reset seeds the RNG, calls this, then takes its settling steps: these poses are where the sampler
        # put every body, before any physics step. Only read, so the states stay those of plain resets.
        obs = reset()
        placed.append(poses(inner))
        return obs

    env._env.reset = reset_and_record
    out = {"states": [], "sampled": {}, "poses": {}, "qvel": {}, "goal": {}, "upright": upright, "objects": set(inner.objects_dict)}
    for seed in range(seed_offset, seed_offset + n):
        del inner.object_property_initializers[n_init:]
        env.reset(seed=seed)
        for _ in range(SETTLE if settle else 0):  # rounds 1-2 (no group) saved the state right after LIBERO's steps
            if np.abs(inner.sim.data.qvel).max() <= RESTING:
                break
            env._env.step(NOOP)
        out["sampled"][str(seed)] = placed.pop()
        out["qvel"][seed] = float(np.abs(inner.sim.data.qvel).max())
        out["poses"][str(seed)] = poses(inner)
        out["goal"][seed] = bool(inner._check_success())
        out["states"].append(np.asarray(env._env.get_sim_state(), dtype=np.float64))
    env.close()
    return out


def judge(gen: dict) -> dict[str, list]:
    """Rule version 2 on a generated group, but for --verify's part: {reason: details}, seeds ascending."""
    out: dict[str, list] = {r: [] for r in RULES}
    for seed in sorted(gen["qvel"]):
        now, then = gen["poses"][str(seed)], gen["sampled"][str(seed)]
        movable = sorted(k for k in now if k in gen["objects"])
        if gen["qvel"][seed] > RESTING:
            out["unsettled"].append([seed, round(gen["qvel"][seed], 3)])
        if gen["goal"][seed]:
            out["goal_at_start"].append(seed)
        tipped = [k for k in movable if abs(tilt(now[k][3:]) - gen["upright"].get(k, 0.0)) > TIPPED]
        off = [k for k in movable if max(abs(now[k][0]), abs(now[k][1])) > OFF_TABLE or then[k][2] > FLOOR_Z > now[k][2]]
        moved = {k: float(np.hypot(now[k][0] - then[k][0], now[k][1] - then[k][1])) for k in movable if k not in off}
        for reason, hit in (("tipped", tipped), ("off_table", off), ("displaced", [[k, round(d, 3)] for k, d in moved.items() if d > DISPLACED])):
            if hit:
                out[reason].append([seed, hit])
    return out


def make_record(out_name: str, task_id: int, widen: float, seed_offset: int, n: int, widened: list[str], gen: dict, sha: str) -> dict:
    rejected = judge(gen)
    seeds = range(seed_offset, seed_offset + n)
    reasons: dict[str, list[str]] = {}
    for reason, entries in rejected.items():
        for e in entries:
            reasons.setdefault(str(e if isinstance(e, int) else e[0]), []).append(reason)
    return {
        "suite": out_name,
        "task": task_id,
        "widen": widen,
        "seed_offset": seed_offset,
        "n": n,
        "widened_regions": widened,
        "usable_rule_version": RULE_VERSION,
        "usable_seeds": [s for s in seeds if str(s) not in reasons],
        "usable_seeds_v1": [s for s in seeds if not set(reasons.get(str(s), ())) & set(V1_REASONS)],
        "reasons": {str(s): reasons[str(s)] for s in seeds if str(s) in reasons},
        **rejected,
        "verify_failed": [],
        "sha256": sha,
        "sampled": gen["sampled"],
        "poses": gen["poses"],
    }


def verify(out_name: str, task_id: int, init: Path, record: Path) -> None:
    """Reset every usable seed through the evaluation env, compare every body with the record, drop the seeds beyond
    VERIFY_TOL and write down what was checked."""
    from aprpt.core.registry import build
    from aprpt.core.types import TaskSpec

    meta = json.loads(record.read_text())
    if meta.get("usable_rule_version") != RULE_VERSION:
        raise SystemExit(f"{record} follows usable rule version {meta.get('usable_rule_version', 1)}: run --revalidate first")
    sha = sha256(init)
    if sha != meta["sha256"]:
        raise SystemExit(f"{init} changed since generation")
    env = build("env", "libero")
    worst = {}  # seed -> (body, metres)
    for seed in meta["usable_seeds"]:
        env.reset(TaskSpec(out_name, task_id), seed)
        now = poses(env._inner)
        worst[seed] = max(((k, float(np.abs(np.subtract(now[k][:3], v[:3])).max())) for k, v in meta["poses"][str(seed)].items()), key=lambda kd: kd[1])
    max_steps = env.max_steps
    env.close()
    dropped = [s for s, (_, d) in worst.items() if d > VERIFY_TOL]
    top = max(worst.items(), key=lambda kv: kv[1][1], default=(None, ("-", 0.0)))
    print(f"{out_name}:{task_id}: max position difference over {len(worst)} usable seeds {top[1][1]:.2e} m (seed {top[0]}, "
          f"{top[1][0]}); beyond {VERIFY_TOL} m: {[(s, *worst[s]) for s in dropped]}; max_steps {max_steps}")
    # a few layouts that do not come back are expected (1 in 40-50); many mean the evaluation path changed, and dropping
    # them would empty the group for good
    if len(dropped) > max(2, len(worst) // 10):
        raise SystemExit(f"{len(dropped)} of {len(worst)} layouts differ at evaluation: record left as it was")
    for s in dropped:
        meta["reasons"].setdefault(str(s), []).append("verify")
        meta["verify_failed"].append([s, worst[s][0], round(worst[s][1], 4)])
    meta["reasons"] = dict(sorted(meta["reasons"].items(), key=lambda kv: int(kv[0])))
    meta["usable_seeds"] = [s for s in meta["usable_seeds"] if s not in dropped]
    meta["verify"] = {
        "passed": True,
        "usable_seeds": meta["usable_seeds"],
        "sha256": sha,
        "tolerance_m": VERIFY_TOL,
        "max_diff_m": {str(s): d for s, (_, d) in worst.items()},
        "dropped": dropped,
        "max_steps": max_steps,
        "at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    write_record(record, meta)
    print(f"{out_name}:{task_id}: verified; {len(meta['usable_seeds'])} usable")


def revalidate(suite: str, out_name: str, task_id: int, init: Path, record: Path, settle: bool) -> None:
    """Rule version 2 for a record written under version 1, from a replay of its generation; the init file stays."""
    import torch

    meta = json.loads(record.read_text())
    if meta.get("usable_rule_version") == RULE_VERSION:
        print(f"{out_name}:{task_id}: record already follows usable rule version {RULE_VERSION}")
        return
    if sha256(init) != meta["sha256"]:
        raise SystemExit(f"{init} differs from its record")
    task = get_suite(suite).get_task(task_id)
    text, widened = widen_bddl((PRO_DATA / "bddl_files" / suite / task.bddl_file).read_text(), meta["widen"])
    if (init.parent / task.bddl_file).read_text() != text or widened != meta["widened_regions"]:
        raise SystemExit(f"the BDDL of {out_name}:{task_id} is not the one generation wrote")
    gen = generate(suite, out_name, task_id, meta["seed_offset"], meta["n"], settle)
    # the replay must be the generation itself: same states, same poses, same version-1 rejections and usable seeds
    if not np.array_equal(np.stack(gen["states"]), torch.load(init, weights_only=False)):
        raise SystemExit(f"replaying {out_name}:{task_id} does not reproduce the saved states")
    new = make_record(out_name, task_id, meta["widen"], meta["seed_offset"], meta["n"], widened, gen, meta["sha256"])
    same = gen["poses"] == meta["poses"] and new["usable_seeds_v1"] == meta["usable_seeds"]
    if not same or any(json.loads(json.dumps(new[r])) != meta[r] for r in V1_REASONS):
        raise SystemExit(f"replaying {out_name}:{task_id} does not reproduce its record (stale record? regenerate it)")
    write_record(record, new)
    gone = {s: new["reasons"][str(s)] for s in new["usable_seeds_v1"] if s not in new["usable_seeds"]}
    print(f"{out_name}:{task_id}: rule version {RULE_VERSION}, {len(new['usable_seeds_v1'])} -> {len(new['usable_seeds'])} usable; "
          f"now rejected {gone}; off_table {new['off_table']}; displaced {new['displaced']}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", required=True)
    p.add_argument("--task", type=int, required=True)
    p.add_argument("--widen", type=float, help="metres on each side; required when generating (rounds 1-3 use 0.08)")
    p.add_argument("--group", help="round 3: writes suite <suite>_wide_<group>; without it, <suite>_wide as in rounds 1-2")
    p.add_argument("--seed-offset", type=int, default=0, help="first seed, a multiple of 50")
    p.add_argument("--n", type=int, default=N_INIT_STATES)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="only check an existing suite through the evaluation env")
    mode.add_argument("--revalidate", action="store_true", help="only rewrite a rule-version-1 record from a replay")
    args = p.parse_args()

    out_name = f"{args.suite}_wide" + (f"_{args.group}" if args.group else "")
    src = get_suite(args.suite)
    task = src.get_task(args.task)
    farm = PRO_FARM / out_name
    init = farm / task.init_states_file
    record = init.with_suffix(".json")
    if args.verify:
        verify(out_name, args.task, init, record)
        return
    if args.revalidate:
        revalidate(args.suite, out_name, args.task, init, record, settle=bool(args.group))
        return
    if args.widen is None:
        raise SystemExit("--widen is required")
    # LeRobot picks state (seed % number of states): only with exactly 50 states and an offset that is a multiple of
    # 50 does seed offset + k land on state k (a 6-state test suite loaded seed 2002's layout for seed 2000)
    if args.seed_offset % N_INIT_STATES or not 0 < args.n <= N_INIT_STATES or (args.group and args.n != N_INIT_STATES):
        raise SystemExit(f"--seed-offset must be a multiple of {N_INIT_STATES}, and a --group suite has exactly {N_INIT_STATES} states")
    if init.exists() and not init.is_symlink():
        raise SystemExit(f"{init} exists; layouts already generated for this task and group are never overwritten")

    import torch

    farm.mkdir(parents=True, exist_ok=True)
    for t in src.tasks:  # every task links to the original files, so ids stay aligned
        for f in (t.bddl_file, t.init_states_file):
            link = farm / f
            if not link.exists() and not link.is_symlink():
                link.symlink_to((PRO_DATA / "bddl_files" / args.suite / f) if f.endswith(".bddl") else (PRO_DATA / "init_files" / args.suite / f))
    text, widened = widen_bddl((PRO_DATA / "bddl_files" / args.suite / task.bddl_file).read_text(), args.widen)
    bddl = farm / task.bddl_file
    if bddl.is_symlink():
        bddl.unlink()
    bddl.write_text(text)
    print(f"widened by {args.widen} m: {widened}")

    if [t.name for t in get_suite(out_name).tasks] != [t.name for t in src.tasks]:
        raise SystemExit(f"task order of {out_name} differs from {args.suite}")
    gen = generate(args.suite, out_name, args.task, args.seed_offset, args.n, settle=bool(args.group))
    if init.is_symlink():
        init.unlink()
    torch.save(np.stack(gen["states"]), init)
    meta = make_record(out_name, args.task, args.widen, args.seed_offset, args.n, widened, gen, sha256(init))
    write_record(record, meta)
    print(f"wrote {len(gen['states'])} states to {init}; {len(meta['usable_seeds'])} usable (rule version {RULE_VERSION}, "
          f"{len(meta['usable_seeds_v1'])} by version 1); rejected: { {r: meta[r] for r in RULES if meta[r]} }")


if __name__ == "__main__":
    main()
