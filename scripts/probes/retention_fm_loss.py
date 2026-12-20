"""Round 3's retention flow-matching probe (plan "secondary-metrics" (b); the definitions and the file formats are in
src/aprpt/probes/fm_loss.py, which this script pins by its sha256 together with src/aprpt/learners/pi05_flow.py).

    python scripts/probes/retention_fm_loss.py probe-set [--workers 8] [--verify | --rebuild]      # CPU, once
    bash scripts/probes/run_fm_gpu.sh check              # the files against scripts/probes/FM_PROBE.sha256 (no GPU)
    bash scripts/probes/run_fm_gpu.sh GPU smoke+full     # GPU: tests/frozen, the GPU tests, `run --smoke`, then `run`

--round DIR (default $ROUND3_ROOT, else $DATA_ROOT/outputs/pilot/round3) is only read: config.json, done/ and the
adapters under train/. Nothing under eval/ is read (the probe needs no evaluation result) and no path with "sealed"
is touched. Everything is written under FMR = DIR.with_name(DIR.name + "_fm") ($DATA_ROOT/outputs/pilot/round3_fm).

probe-set: the retention tasks from config.json (they must be the 12 of EXPECTED_RETENTION), their demonstrations in
$DATA_ROOT/datasets/libero_lerobot matched by instruction (the four suites must have SUITE_TOTALS episodes), 8 frames
each, decoded as lerobot-train decodes them, with fixed noise and time; FMR/probe_set/{probe_set.npz, meta.json}. An
existing probe set is kept; --verify builds it again into a temporary file and compares the fingerprint (nothing is
replaced), --rebuild replaces it (results made with the old fingerprint are then recomputed by `run`).

run: needs CUDA_VISIBLE_DEVICES and MUJOCO_EGL_DEVICE_ID set to the same single GPU (no pick_gpus). The probe set is
taken by its fingerprint (meta.json names the script version that built it, which may be an earlier one); before any
loss, every stored seed, noise and time is checked against the definition with the loaded policy's time sampling.
v044 once (FMR/v044.json), afresh only with --after-gpu-tests (the job's GPU tests passed) and only when FMR holds no
adapter result made against another v044. Then, in every run and before any adapter, v044 again on each task's first
batch and on its last when that one is not full: it must give the stored losses bit for bit (also when v044.json comes
from an earlier run; else v044 does not reproduce them in this process / on this GPU and no adapter is computed), and
with both images turned by 180 degrees a clearly higher loss. Then every adapter with a done marker except v044's
(FMR/<task>/<tag>.json), each after the first and the last batch of its first retention task with the adapter
disabled gave v044's losses. Resumable: files made with this probe set, script, adapter and versions are kept. Errors
are printed with their traceback, the other adapters go on, and the exit code is 1; a CUDA out-of-memory error stops
the run at once. --smoke: v044 and two adapters (one without, one with replay), with timings; their files are the real
results. --tol (default 0, bit for bit) only for the written fallback rule. The log names the CUDA setup once the
model is loaded (fm_loss.cuda_report) and the peak CUDA memory at the end.
"""

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

from aprpt import paths
from aprpt.probes import fm_loss
from aprpt.probes.fm_loss import (
    META,
    Pi05Probe,
    TimeSampling,
    build_probe_set,
    match_episodes,
    refuse_sealed,
    retention_tasks,
    run_probe,
    save_npz,
    sha256_file,
    task_languages,
    union_tasks,
    versions,
    write_probe_set,
)

MODULE_SHA256 = {  # sha256 of the module files this script was reviewed with: a change is reviewed, then pinned here
    "aprpt.probes.fm_loss": "37460212ae25ac6a1c935da4ad52fc9a859efdb8afa1954da313927413928331",
    "aprpt.learners.pi05_flow": "fb0d95190b79d0dd45f6d122ebd45a99c69b139693cf66ed63126139a1f2ae17",
}
EXPECTED_RETENTION = {  # the plan: spatial 0, 2, 3, 7; goal 1, 4, 7, 8; object 0, 1, 3; libero_10 5
    *(("libero_spatial", k) for k in (0, 2, 3, 7)), *(("libero_goal", k) for k in (1, 4, 7, 8)),
    *(("libero_object", k) for k in (0, 1, 3)), ("libero_10", 5),
}
SUITE_TOTALS = {"libero_spatial": 432, "libero_object": 454, "libero_goal": 428, "libero_10": 379}  # docs/progress.md
HORIZON, ACTION_DIMS = 50, 32  # v044's chunk_size and max_action_dim
V044 = paths.PRETRAINED / "pi05_libero_finetuned_v044"
DATASET = paths.DATASETS / "libero_lerobot"


def round_dir(arg: Path | None) -> Path:
    return arg if arg is not None else Path(os.environ.get("ROUND3_ROOT", paths.OUTPUTS / "pilot" / "round3"))


def fm_root(R: Path) -> Path:
    return R.with_name(R.name + "_fm")


def script_sha256() -> str:
    return sha256_file(__file__)


def module_file(name: str) -> str:
    """The file of a module as imported, or as it would be imported (without importing it)."""
    mod = sys.modules.get(name)
    return mod.__file__ if mod is not None else importlib.util.find_spec(name).origin


def check_module() -> None:
    """Exit unless the loss code that is (or would be) imported is the pinned code."""
    for name, want in MODULE_SHA256.items():
        path = module_file(name)
        have = sha256_file(path)
        if have != want:
            raise SystemExit(f"{path} ({name}) has sha256 {have[:16]}, this script was written against {want[:16]}: "
                             "review the change, then update MODULE_SHA256")


def load_cfg(R: Path) -> dict:
    return json.loads((R / "config.json").read_text())


def training_dataset(dataset: Path, v044: Path):
    """(metadata, LeRobotDataset) as lerobot-train's make_dataset opens the dataset for --policy.path=v044:
    delta_timestamps from v044's config (the H-step action chunk only), uint8 frames, no image transforms, the
    default video backend, tolerance 1e-4 s."""
    import lerobot.policies.pi05.configuration_pi05  # noqa: F401  registers "pi05" with PreTrainedConfig
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.import_utils import get_safe_default_video_backend

    policy_cfg = PreTrainedConfig.from_pretrained(v044)
    meta = LeRobotDatasetMetadata("local/" + dataset.name, root=dataset)
    delta = resolve_delta_timestamps(policy_cfg, meta)
    if delta != {"action": [i / meta.fps for i in range(HORIZON)]}:
        raise SystemExit(f"delta_timestamps {delta}: want the {HORIZON}-step action chunk only")
    ds = LeRobotDataset("local/" + dataset.name, root=dataset, delta_timestamps=delta, return_uint8=True,
                        tolerance_s=1e-4, video_backend=get_safe_default_video_backend())
    return meta, ds


def probe_set(args: argparse.Namespace) -> int:
    import numpy as np

    R = round_dir(args.round)
    fmr, dataset = fm_root(R), args.dataset
    out = fmr / "probe_set"
    refuse_sealed(R, fmr, out, dataset, args.v044)
    check_module()
    ret = retention_tasks(load_cfg(R))
    union = union_tasks(ret)
    for name, tasks in ret.items():
        print(f"{name}: retention tasks {', '.join(f'{s}:{k}' for s, k in tasks)}")
    print(f"union: {len(union)} tasks")
    if set(union) != EXPECTED_RETENTION:
        raise SystemExit(f"the retention tasks are not the plan's 12: extra {sorted(set(union) - EXPECTED_RETENTION)}, "
                         f"missing {sorted(EXPECTED_RETENTION - set(union))}")
    exists = (out / META).exists()
    if exists and not (args.verify or args.rebuild):
        print(f"{out} exists (fingerprint {json.loads((out / META).read_text())['fingerprint']}): kept; --verify or --rebuild")
        return 0
    if args.verify and not exists:
        raise SystemExit(f"--verify: no probe set in {out}")

    from aprpt.envs.libero import get_suite

    v = json.loads((args.v044 / "config.json").read_text())
    if (v["chunk_size"], v["max_action_dim"]) != (HORIZON, ACTION_DIMS):
        raise SystemExit(f"v044's chunk_size and max_action_dim are {v['chunk_size']}, {v['max_action_dim']}, want {HORIZON}, {ACTION_DIMS}")
    sampling = TimeSampling.of(v)
    meta, ds = training_dataset(dataset, args.v044)
    episodes = match_episodes((meta.episodes[i] for i in range(len(meta.episodes))), task_languages(SUITE_TOTALS, get_suite))
    totals = {s: sum(e.suite == s for e in episodes) for s in SUITE_TOTALS}
    print(f"dataset {dataset}: {len(episodes)} episodes, by suite {totals}")
    if totals != SUITE_TOTALS or len(episodes) != meta.total_episodes:
        raise SystemExit(f"episodes by suite {totals} ({len(episodes)} of {meta.total_episodes}), want {SUITE_TOTALS}")
    arrays, info = build_probe_set(ds, episodes, union, HORIZON, ACTION_DIMS, sampling, workers=args.workers,
                                   log=lambda m: print(m, flush=True))
    sha = script_sha256()
    if args.verify:
        old = json.loads((out / META).read_text())
        tmp = out / f".verify.{os.getpid()}.npz"
        try:
            save_npz(tmp, arrays)
            fingerprint = sha256_file(tmp)
        finally:
            tmp.unlink(missing_ok=True)
        same = fingerprint == old["fingerprint"] and info["tasks"] == old["tasks"] and info["skipped_short_demos"] == old["skipped_short_demos"]
        print(f"--verify: rebuilt fingerprint {fingerprint}, meta.json {old['fingerprint']}: {'SAME' if same else 'DIFFERENT'}"
              + ("" if sha == old["script_sha256"] else f" (meta.json names script {old['script_sha256'][:16]}, this is {sha[:16]})"))
        return 0 if same else 1
    m = write_probe_set(out, arrays, info, HORIZON, sha)
    for t in m["tasks"]:
        print(f"  {t['suite']}:{t['task_id']}: {t['demos']} demos, {t['samples']} samples")
    print(f"wrote {out}: {int(np.sum([t['samples'] for t in m['tasks']]))} samples of {len(m['tasks'])} tasks, "
          f"{m['skipped_short_demos']} short demos skipped, {(out / fm_loss.NPZ).stat().st_size / 1e9:.2f} GB")
    print(f"fingerprint {m['fingerprint']}")
    print(f"script_sha256 {sha}")
    return 0


def run(args: argparse.Namespace) -> int:
    R = round_dir(args.round)
    fmr = fm_root(R)
    refuse_sealed(R, fmr, args.v044)
    if not (math.isfinite(args.tol) and args.tol >= 0):
        raise SystemExit(f"--tol {args.tol}: want a number >= 0 (0: bit for bit)")
    check_module()
    gpu, egl = os.environ.get("CUDA_VISIBLE_DEVICES", ""), os.environ.get("MUJOCO_EGL_DEVICE_ID", "")
    if not gpu.isdigit() or egl != gpu:
        raise SystemExit(f"CUDA_VISIBLE_DEVICES={gpu!r} MUJOCO_EGL_DEVICE_ID={egl!r}: give one idle GPU explicitly, "
                         "the same index to both (run_fm_gpu.sh does; no pick_gpus)")
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit(f"want exactly one visible GPU, have {torch.cuda.device_count() if torch.cuda.is_available() else 0}")
    sha = script_sha256()
    vers = versions()
    print(f"retention FM probe: script {sha}, " + ", ".join(f"{k} {w}" for k, w in MODULE_SHA256.items())
          + f"; aprpt from {Path(fm_loss.__file__).parents[1]}, GPU {gpu}, {vers}; round {R} -> {fmr}" + (" (smoke)" if args.smoke else "")
          + (f"; tol {args.tol:g}" if args.tol else "") + ("; after the GPU tests" if args.after_gpu_tests else ""), flush=True)

    def make_model() -> Pi05Probe:
        model = Pi05Probe(args.v044)
        print(fm_loss.cuda_report(), flush=True)  # the flags as loading v044 set them, in effect for every loss
        return model

    try:
        return run_probe(R, fmr, load_cfg(R), make_model, sha, vers, smoke=args.smoke, tol=args.tol, gpu=gpu,
                         fresh_ok=args.after_gpu_tests, log=lambda m: print(m, flush=True))
    finally:
        print(fm_loss.cuda_memory(), flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("probe-set", help="build the probe set (CPU)")
    a.add_argument("--dataset", type=Path, default=DATASET)
    a.add_argument("--workers", type=int, default=8, help="DataLoader workers decoding the videos (0: in this process)")
    g = a.add_mutually_exclusive_group()
    g.add_argument("--verify", action="store_true", help="build again into a temporary file and compare the fingerprint")
    g.add_argument("--rebuild", action="store_true", help="replace an existing probe set")
    b = sub.add_parser("run", help="the losses (GPU)")
    b.add_argument("--smoke", action="store_true", help="v044 and two adapters (one without, one with replay), then stop")
    b.add_argument("--tol", type=float, default=0.0,
                   help="tolerance of the repeat checks (v044 again, the adapter disabled): 0 (default) bit for bit; > 0: every "
                        "sample within TOL and each batch's mean difference within TOL / 5, only for the written fallback rule")
    b.add_argument("--after-gpu-tests", action="store_true",
                   help="the GPU tests of tests/test_fm_probe.py passed in this job (run_fm_gpu.sh says so): only then may "
                        "v044 be computed afresh")
    for x in (a, b):
        x.add_argument("--round", type=Path, default=None, help="round directory (default $ROUND3_ROOT or outputs/pilot/round3)")
        x.add_argument("--v044", type=Path, default=V044)
    args = p.parse_args(argv)
    return {"probe-set": probe_set, "run": run}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
