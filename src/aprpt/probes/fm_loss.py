"""The retention flow-matching probe of round 3: the training loss of v044 and of every round-3 adapter on held-out
demonstrations of the retention tasks (docs/pilot_round3_design.md section 7, secondary metrics; the plan
"secondary-metrics" (b)). scripts/probes/retention_fm_loss.py is the command line; the analysis reads its files.

Probe set (CPU, built once; the sha256 of its npz is the fingerprint every result file names):
- demonstrations: the LeRobot dataset libero_lerobot (OpenVLA's LIBERO no_noops, v044's training source, so v044's
  loss there is in-sample). A dataset episode belongs to LIBERO task (suite, id) when its instruction is exactly
  get_suite(suite).get_task(id).language; every episode must match exactly one task;
- tasks: round 3's retention tasks, the union of the tiers a-d of the tasks in round3/config.json;
- frames: FRAMES_PER_DEMO per demonstration, t_k = floor((k + 1/2) (L - H + 1) / 8), k = 0..7, with H the policy's
  chunk size (50): every action chunk [t_k, t_k + H) lies inside the episode, so no action is padded. A demo with
  L < H + 7 has no 8 such frames: it is skipped and counted;
- a sample is the dataset item as lerobot-train reads it (LeRobotDataset with the policy's action delta_timestamps,
  return_uint8=True, no image transforms): both camera images as decoded (uint8, C x H x W), the state, the action
  chunk and the instruction; plus its own noise and time from numpy's default_rng(seed), seed =
  int(sha256("fm:<suite>:<task id>:<episode>:<frame>")[:16], 16): first eps ~ N(0, I) of shape (H, max_action_dim)
  in float32, then t = scale * Beta(alpha, beta) + offset with the policy's time sampling (0.999 Beta(1.5, 1) +
  0.001), as float32. Every policy sees the same noise and time on the same sample (common random numbers);
- the arrays go into one uncompressed npz whose zip entries carry a fixed timestamp, so the same data give the same
  bytes and the same fingerprint. The probe set is named by that fingerprint alone: `run` may be a later version of
  the script than the one that built it (meta.json keeps the builder's sha256), but before computing anything it
  checks every stored seed, noise and time against the definition above with the loaded policy's time sampling.

Loss (GPU): one step of lerobot-train without the update, with the stored draws. The batch is what its loop hands the
preprocessor (uint8 images to float32 / 255; the other keys as the dataset gives them), then v044's preprocessor
(normalization, state tokens, tokenizer; lerobot-train saved v044's statistics into every adapter, which check_adapter
verifies), then PI05Policy.forward's computation through aprpt.learners.pi05_flow (flow_batch with noise and time
given, flow_forward) under the autocast lerobot-train's Accelerator uses for the policy's dtype (bf16 for v044), in
eval mode under no_grad, with no parameter requiring grad (see Pi05Probe: on the CPU that flag alone moved v044's bf16
losses), deterministic cuDNN kernels. A sample's loss is PI05Policy.forward(batch, reduction="none"): the mean of
(u - v)^2 over the H steps and the 7 real action dims. Batches are fixed: each task's samples in stored order, BATCH
at a time, the same for v044 and every adapter. v044 is loaded once (aprpt.policies.pi05, as screen.py loads it); each
adapter is put on with PeftModel.from_pretrained and taken off with unload(), and before its losses are used, the first
and the last batch of its first retention task with the adapter disabled must give v044's stored losses. Before any
adapter, every run computes v044 again on each task's first batch and on its last batch when that one is not full (so
every batch shape of the run is checked), also when v044.json comes from an earlier run: the losses must be the stored
ones bit for bit (else v044 does not reproduce its stored losses in this process / on this GPU, and no adapter is
computed), and with both camera images turned by 180 degrees they must be clearly higher. A tolerance (tol > 0) is only
for the written fallback rule: then a check passes when every sample is within tol and the batch's mean difference
within tol / 5. A CUDA out-of-memory error stops the run at once (the GPU is shared; the next run resumes). v044 is
computed afresh only after the job's GPU tests passed, and only when no adapter result a run would keep is in FMR (it
was made against another v044).

Result files (shared with analyze_round3.py; FMR = R.with_name(R.name + "_fm")):
    FMR/probe_set/probe_set.npz, FMR/probe_set/meta.json = {"fingerprint", "chunk_size", "frames_per_demo",
        "tasks": [{"suite", "task_id", "demos", "samples"}], "skipped_short_demos", "script_sha256"}
    FMR/v044.json, FMR/<task>/<tag>.json = {"task" (null for v044), "tag", "probe_fingerprint", "script_sha256",
        "adapter_sha256" (null for v044), "versions": {"torch", "lerobot", "peft"},
        "samples": [[suite, task_id, episode, frame, loss], ...]}
An adapter's file holds only the samples of its task's retention tasks; episode is the dataset's episode_index,
frame the index within the episode. No path containing "sealed" is ever read or written. While a run goes, FMR also
holds run.lock and, for a moment, .run.lock.<pid>, .v044.json.tmp.<pid> and <task>/.<tag>.json.tmp.<pid>; the next run
removes the ones a killed run left (RunLock.sweep).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import stat
import time
import traceback
import warnings
import zipfile
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

FRAMES_PER_DEMO = 8
BATCH = 32  # samples per forward; with the per-task order, every policy sees the same batches
ROTATION_MIN_RATIO = 1.25  # v044's loss with both images turned by 180 degrees, over its loss as they are
IMAGE_KEYS = ("observation.images.image", "observation.images.image2")
STATE_KEY = "observation.state"
ACTION_KEY = "action"
NPZ, META = "probe_set.npz", "meta.json"
META_KEYS = ("fingerprint", "chunk_size", "frames_per_demo", "tasks", "skipped_short_demos", "script_sha256")
RESULT_KEYS = ("task", "tag", "probe_fingerprint", "script_sha256", "adapter_sha256", "versions", "samples")
VERSION_KEYS = ("torch", "lerobot", "peft")
ARRAYS = ("suite", "task_id", "episode", "frame", "index", "instruction", *IMAGE_KEYS, STATE_KEY, ACTION_KEY, "noise", "time", "seed")
# config.json keys that change PI05Policy.forward on a preprocessed batch: v044's must hold for every adapter
FORWARD_CONFIG_KEYS = (
    "type", "input_features", "output_features", "paligemma_variant", "action_expert_variant", "dtype", "chunk_size",
    "max_state_dim", "max_action_dim", "min_period", "max_period", "image_resolution", "empty_cameras",
    "tokenizer_max_length", "normalization_mapping",
)
ADAPTER_WEIGHTS = "adapter_model.safetensors"
TRAJECTORY = re.compile(r"_p\d+(?:\.\d+)?$")  # analyze_round3.py's: a step-trajectory point of an arm, <arm>_p2.5, <arm>_p10
# what a run writes for a moment (write_json_atomic, RunLock), named with its writer's pid: in FMR, in a task directory
LEFTOVER_ROOT = re.compile(r"\.(?:v044\.json\.tmp|run\.lock)\.(\d+)")
LEFTOVER_TASK = re.compile(r"\..+\.json\.tmp\.(\d+)")


def refuse_sealed(*paths: str | os.PathLike | None) -> None:
    """Exit before touching any path (as given or resolved) with "sealed" in it: the locked test stays sealed."""
    for p in paths:
        if p is not None and ("sealed" in str(p) or "sealed" in os.path.realpath(p)):
            raise SystemExit(f"refusing a path with 'sealed' in it: {p}")


# ---------------------------------------------------------------- probe set: frames, draws, demonstrations


def frame_positions(length: int, horizon: int, n: int = FRAMES_PER_DEMO) -> list[int]:
    """t_k = floor((k + 1/2)(L - H + 1)/n), k < n: n distinct frames whose H-step action chunk lies inside the
    episode; [] when L < H + n - 1 (the demo is skipped)."""
    span = length - horizon + 1
    if span < n:
        return []
    return [(2 * k + 1) * span // (2 * n) for k in range(n)]


def sample_key(suite: str, task_id: int, episode: int, frame: int) -> str:
    return f"fm:{suite}:{int(task_id)}:{int(episode)}:{int(frame)}"


def sample_seed(suite: str, task_id: int, episode: int, frame: int) -> int:
    return int(hashlib.sha256(sample_key(suite, task_id, episode, frame).encode()).hexdigest()[:16], 16)


@dataclass(frozen=True)
class TimeSampling:
    """PI05Config's flow-matching time: t = scale * Beta(alpha, beta) + offset."""

    alpha: float
    beta: float
    scale: float
    offset: float

    @classmethod
    def of(cls, config: dict[str, Any] | Any) -> TimeSampling:
        """From a config.json dict or a PI05Config."""
        get = config.__getitem__ if isinstance(config, dict) else lambda k: getattr(config, k)
        return cls(*(float(get(f"time_sampling_{k}")) for k in ("beta_alpha", "beta_beta", "scale", "offset")))


def draw(seed: int, horizon: int, dims: int, sampling: TimeSampling) -> tuple[np.ndarray, np.float32]:
    """One sample's noise (H x dims, float32) and time (float32), in PI05Policy.forward's order: noise, then time."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((horizon, dims), dtype=np.float32)
    t = np.float32(sampling.scale * rng.beta(sampling.alpha, sampling.beta) + sampling.offset)
    return noise, t


def check_draws(arrays: dict[str, np.ndarray], sampling: TimeSampling) -> None:
    """Raise unless every sample's stored seed, noise and time are the ones its (suite, task id, episode, frame) and
    this time sampling give (draw); about a second for the 4,304 samples."""
    n, horizon, dims = arrays["noise"].shape
    for i in range(n):
        key = (str(arrays["suite"][i]), int(arrays["task_id"][i]), int(arrays["episode"][i]), int(arrays["frame"][i]))
        seed = sample_seed(*key)
        if int(arrays["seed"][i]) != seed:
            raise ValueError(f"sample {i} {key}: stored seed {int(arrays['seed'][i])}, the definition gives {seed}")
        noise, t = draw(seed, horizon, dims, sampling)
        if not np.array_equal(arrays["noise"][i], noise) or arrays["time"][i] != t:
            raise ValueError(f"sample {i} {key}: stored noise or time differ from the definition's draw with {sampling}")


def retention_tasks(cfg: dict[str, Any]) -> dict[str, list[tuple[str, int]]]:
    """{task name: its retention tasks (suite, task id), tiers a-d in order} from round3/config.json."""
    out = {}
    for name, t in cfg["tasks"].items():
        tiers = t["tiers"]
        if sorted(tiers) != ["a", "b", "c", "d"]:
            raise ValueError(f"{name}: tiers {sorted(tiers)}, want a, b, c and d")
        tasks = [(str(s), int(k)) for tier in "abcd" for s, k in tiers[tier]]
        if len(set(tasks)) != len(tasks):
            raise ValueError(f"{name}: a retention task appears in two tiers: {tasks}")
        out[name] = tasks
    return out


def union_tasks(ret: dict[str, list[tuple[str, int]]]) -> list[tuple[str, int]]:
    return sorted({x for tasks in ret.values() for x in tasks})


@dataclass(frozen=True)
class Episode:
    index: int  # the dataset's episode_index
    suite: str
    task_id: int
    length: int
    start: int  # dataset_from_index: the global index of frame 0
    instruction: str


def task_languages(suites: Iterable[str], get_suite: Callable[[str], Any]) -> dict[str, tuple[str, int]]:
    """{instruction: (suite, task id)} of LIBERO suites; an instruction shared by two tasks is an error."""
    out: dict[str, tuple[str, int]] = {}
    for s in suites:
        suite = get_suite(s)
        for k in range(suite.n_tasks):
            lang = suite.get_task(k).language
            if lang in out:
                raise ValueError(f"{s}:{k} and {out[lang][0]}:{out[lang][1]} share the instruction {lang!r}")
            out[lang] = (s, k)
    return out


def match_episodes(rows: Iterable[dict[str, Any]], languages: dict[str, tuple[str, int]]) -> list[Episode]:
    """Dataset episodes (LeRobot v3 meta/episodes rows) with their LIBERO task, by exact instruction match."""
    out = []
    for e in rows:
        tasks = list(e["tasks"])
        if len(tasks) != 1:
            raise ValueError(f"episode {e['episode_index']} has {len(tasks)} instructions: {tasks}")
        if tasks[0] not in languages:
            raise ValueError(f"episode {e['episode_index']}: {tasks[0]!r} is the instruction of no LIBERO task")
        if int(e["dataset_to_index"]) - int(e["dataset_from_index"]) != int(e["length"]):
            raise ValueError(f"episode {e['episode_index']}: index range and length disagree")
        suite, k = languages[tasks[0]]
        out.append(Episode(int(e["episode_index"]), suite, k, int(e["length"]), int(e["dataset_from_index"]), tasks[0]))
    if len({e.index for e in out}) != len(out):
        raise ValueError("an episode_index appears twice in the dataset's episode table")
    return out


def iter_items(dataset: Any, indices: list[int], workers: int = 0) -> Iterator[dict[str, Any]]:
    """dataset[i] for i in indices, in order (DataLoader workers when workers > 0, as lerobot-train loads them)."""
    if workers <= 0:
        for i in indices:
            yield dataset[i]
        return
    from torch.utils.data import DataLoader, Subset

    yield from DataLoader(Subset(dataset, indices), batch_size=None, shuffle=False, num_workers=workers)


def _numpy(x: Any) -> np.ndarray:
    return x.numpy() if hasattr(x, "numpy") else np.asarray(x)


def build_probe_set(dataset: Any, episodes: list[Episode], tasks: Iterable[tuple[str, int]], horizon: int, dims: int,
                    sampling: TimeSampling, frames: int = FRAMES_PER_DEMO, workers: int = 0,
                    log: Callable[[str], None] = print) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The probe set's arrays (samples ordered by task, episode, frame) and {"tasks", "skipped_short_demos"}."""
    by_task: dict[tuple[str, int], list[Episode]] = defaultdict(list)
    for e in episodes:
        by_task[(e.suite, e.task_id)].append(e)
    plan: list[tuple[str, int, int, int, int, str]] = []  # suite, task id, episode, frame, global index, instruction
    info, skipped = [], 0
    for s, k in sorted(set(tasks)):
        eps = sorted(by_task.get((s, k), []), key=lambda e: e.index)
        if not eps:
            raise ValueError(f"no demonstration of {s}:{k} in the dataset")
        first = len(plan)
        for e in eps:
            pos = frame_positions(e.length, horizon, frames)
            if not pos:
                skipped += 1
                log(f"{s}:{k} episode {e.index}: {e.length} frames < {horizon + frames - 1}, skipped")
            plan += [(s, k, e.index, f, e.start + f, e.instruction) for f in pos]
        info.append({"suite": s, "task_id": k, "demos": len(eps), "samples": len(plan) - first})
    n = len(plan)
    if n == 0:
        raise ValueError("the probe set would be empty")
    arrays: dict[str, np.ndarray] = {
        "suite": np.array([p[0] for p in plan]),
        "task_id": np.array([p[1] for p in plan], np.int64),
        "episode": np.array([p[2] for p in plan], np.int64),
        "frame": np.array([p[3] for p in plan], np.int64),
        "index": np.array([p[4] for p in plan], np.int64),
        "instruction": np.array([p[5] for p in plan]),
        "noise": np.empty((n, horizon, dims), np.float32),
        "time": np.empty(n, np.float32),
        "seed": np.array([sample_seed(*p[:4]) for p in plan], np.uint64),
    }
    for i, p in enumerate(plan):
        arrays["noise"][i], arrays["time"][i] = draw(int(arrays["seed"][i]), horizon, dims, sampling)
    start, last, read = time.monotonic(), 0.0, 0
    for i, item in enumerate(iter_items(dataset, [p[4] for p in plan], workers)):
        if i >= n:
            raise ValueError(f"the dataset gave more than the {n} items asked for")
        read = i + 1
        s, k, ep, f, idx, instruction = plan[i]
        got = (int(_numpy(item["episode_index"])), int(_numpy(item["frame_index"])), int(_numpy(item["index"])), item["task"])
        if got != (ep, f, idx, instruction):
            raise ValueError(f"dataset item {idx}: (episode, frame, index, task) {got}, want {(ep, f, idx, instruction)}")
        if "action_is_pad" in item and bool(_numpy(item["action_is_pad"]).any()):
            raise ValueError(f"dataset item {idx}: padded actions in the chunk")
        for key in IMAGE_KEYS:
            img = _numpy(item[key])
            if img.dtype != np.uint8 or img.ndim != 3 or img.shape[0] != 3:
                raise ValueError(f"dataset item {idx}: {key} is {img.dtype} {img.shape}, want uint8 3 x H x W (return_uint8)")
            if key not in arrays:
                arrays[key] = np.empty((n, *img.shape), np.uint8)
            arrays[key][i] = img
        state, action = _numpy(item[STATE_KEY]), _numpy(item[ACTION_KEY])
        if state.dtype != np.float32 or action.dtype != np.float32 or action.ndim != 2 or action.shape[0] != horizon:
            raise ValueError(f"dataset item {idx}: state {state.dtype} {state.shape}, action {action.dtype} {action.shape}")
        for key, x in ((STATE_KEY, state), (ACTION_KEY, action)):
            if key not in arrays:
                arrays[key] = np.empty((n, *x.shape), np.float32)
            arrays[key][i] = x
        if time.monotonic() - last > 30 or read == n:
            last = time.monotonic()
            log(f"probe set: {read}/{n} samples read ({last - start:.0f} s)")
    if read != n:
        raise ValueError(f"the dataset gave {read} items, want {n}")
    return arrays, {"tasks": info, "skipped_short_demos": skipped}


# ---------------------------------------------------------------- files


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def save_npz(path: str | os.PathLike, arrays: dict[str, np.ndarray]) -> None:
    """np.savez without the clock: entries sorted by name, stored uncompressed, each with the same fixed zip timestamp
    (np.savez stamps the current time into every entry, so two saves of the same arrays differ). np.load reads it."""
    from numpy.lib import format as npformat

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for name in sorted(arrays):
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o644 << 16
            with zf.open(info, "w", force_zip64=True) as f:
                npformat.write_array(f, np.ascontiguousarray(arrays[name]), allow_pickle=False)


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj) + "\n")
    os.replace(tmp, path)


def write_probe_set(out: Path, arrays: dict[str, np.ndarray], info: dict[str, Any], chunk_size: int, script_sha256: str,
                    frames: int = FRAMES_PER_DEMO) -> dict[str, Any]:
    """out/probe_set.npz, then out/meta.json, each written to a temporary name first and renamed."""
    refuse_sealed(out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f".{NPZ}.tmp.{os.getpid()}"
    try:
        save_npz(tmp, arrays)
        fingerprint = sha256_file(tmp)
        os.replace(tmp, out / NPZ)
    finally:
        tmp.unlink(missing_ok=True)
    meta = {"fingerprint": fingerprint, "chunk_size": int(chunk_size), "frames_per_demo": int(frames), "tasks": info["tasks"],
            "skipped_short_demos": int(info["skipped_short_demos"]), "script_sha256": script_sha256}
    write_json_atomic(out / META, meta)
    return meta


@dataclass
class ProbeSet:
    root: Path  # FMR/probe_set
    meta: dict[str, Any]
    arrays: dict[str, np.ndarray]

    @property
    def fingerprint(self) -> str:
        return self.meta["fingerprint"]

    @property
    def n(self) -> int:
        return len(self.arrays["time"])

    @property
    def tasks(self) -> list[tuple[str, int]]:
        return [(t["suite"], int(t["task_id"])) for t in self.meta["tasks"]]

    def keys(self, rows: np.ndarray | None = None) -> list[tuple[str, int, int, int]]:
        rows = np.arange(self.n) if rows is None else rows
        a = self.arrays
        return [(str(a["suite"][i]), int(a["task_id"][i]), int(a["episode"][i]), int(a["frame"][i])) for i in rows]

    def rows(self, tasks: Iterable[tuple[str, int]]) -> np.ndarray:
        """Sample rows of these tasks, in stored order."""
        want = set(tasks)
        a = self.arrays
        return np.array([i for i in range(self.n) if (str(a["suite"][i]), int(a["task_id"][i])) in want], np.int64)

    def batches(self, tasks: Iterable[tuple[str, int]]) -> list[np.ndarray]:
        """Each task's rows (tasks in stored order) in consecutive groups of BATCH: the same batches for every policy."""
        out = []
        for task in [t for t in self.tasks if t in set(tasks)]:
            rows = self.rows([task])
            out += [rows[i : i + BATCH] for i in range(0, len(rows), BATCH)]
        return out


def load_probe_set(fmr: Path, verify: bool = True) -> ProbeSet:
    """FMR/probe_set, checked: meta.json has the agreed keys, the npz has the fingerprint and the counts of meta."""
    root = fmr / "probe_set"
    refuse_sealed(root)
    if not (root / META).exists() or not (root / NPZ).exists():
        raise SystemExit(f"no probe set in {root}: run `retention_fm_loss.py probe-set` first")
    meta = json.loads((root / META).read_text())
    if list(meta) != list(META_KEYS):
        raise SystemExit(f"{root / META}: keys {list(meta)}, want {list(META_KEYS)}")
    if verify and sha256_file(root / NPZ) != meta["fingerprint"]:
        raise SystemExit(f"{root / NPZ} does not have the fingerprint of {root / META}")
    with np.load(root / NPZ, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    if sorted(arrays) != sorted(ARRAYS):
        raise SystemExit(f"{root / NPZ}: arrays {sorted(arrays)}, want {sorted(ARRAYS)}")
    probe = ProbeSet(root, meta, arrays)
    counts = [len(probe.rows([t])) for t in probe.tasks]
    if counts != [t["samples"] for t in meta["tasks"]] or sum(counts) != probe.n:
        raise SystemExit(f"{root}: per-task sample counts {counts} differ from meta.json")
    if probe.arrays["noise"].shape[1] != meta["chunk_size"] or probe.arrays[ACTION_KEY].shape[1] != meta["chunk_size"]:
        raise SystemExit(f"{root}: the chunks are not {meta['chunk_size']} steps")
    if meta["frames_per_demo"] != FRAMES_PER_DEMO:
        raise SystemExit(f"{root}: {meta['frames_per_demo']} frames per demonstration, the definition has {FRAMES_PER_DEMO}")
    return probe


# ---------------------------------------------------------------- result files


def result_doc(task: str | None, tag: str, fingerprint: str, script_sha256: str, adapter_sha256: str | None,
               versions: dict[str, str], keys: list[tuple[str, int, int, int]], losses: np.ndarray) -> dict[str, Any]:
    if len(keys) != len(losses) or not np.isfinite(losses).all():
        raise ValueError(f"{task}/{tag}: {len(keys)} samples, {len(losses)} losses, finite: {bool(np.isfinite(losses).all())}")
    return {
        "task": task, "tag": tag, "probe_fingerprint": fingerprint, "script_sha256": script_sha256,
        "adapter_sha256": adapter_sha256, "versions": {k: str(versions[k]) for k in VERSION_KEYS},
        "samples": [[s, k, e, f, float(x)] for (s, k, e, f), x in zip(keys, losses, strict=True)],
    }


def current_losses(path: Path, probe: ProbeSet, task: str | None, tag: str, script_sha256: str, adapter_sha256: str | None,
                   versions: dict[str, str], rows: np.ndarray) -> tuple[np.ndarray | None, str]:
    """(losses over rows, "") when path holds this run's result for these samples (same probe set, script, adapter
    and torch / lerobot / peft versions), else (None, why not)."""
    if not path.exists():
        return None, "no result yet"
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        return None, f"unreadable ({e})"
    if not isinstance(doc, dict) or list(doc) != list(RESULT_KEYS):
        return None, "not in the result format"
    want = {"task": task, "tag": tag, "probe_fingerprint": probe.fingerprint, "script_sha256": script_sha256, "adapter_sha256": adapter_sha256,
            "versions": {k: str(versions[k]) for k in VERSION_KEYS}}
    bad = [k for k, v in want.items() if doc[k] != v]
    if bad:
        return None, f"made with another {', '.join(bad)}"
    if [tuple(s[:4]) for s in doc["samples"]] != probe.keys(rows):
        return None, "other samples"
    losses = np.array([s[4] for s in doc["samples"]], np.float64)
    if not np.isfinite(losses).all():
        return None, "non-finite losses"
    return losses, ""


# ---------------------------------------------------------------- the loss


def raw_batch(arrays: dict[str, np.ndarray], rows: np.ndarray, rotate: bool = False) -> dict[str, Any]:
    """Samples as lerobot-train's loop hands them to the preprocessor (uint8 images to float32 / 255); rotate turns
    both images by 180 degrees (the orientation check)."""
    import torch

    batch: dict[str, Any] = {}
    for key in IMAGE_KEYS:
        img = torch.from_numpy(np.ascontiguousarray(arrays[key][rows]))
        if rotate:
            img = torch.flip(img, dims=(-2, -1))
        batch[key] = img.to(dtype=torch.float32) / 255.0
    batch[STATE_KEY] = torch.from_numpy(np.ascontiguousarray(arrays[STATE_KEY][rows]))
    batch[ACTION_KEY] = torch.from_numpy(np.ascontiguousarray(arrays[ACTION_KEY][rows]))
    batch["action_is_pad"] = torch.zeros(batch[ACTION_KEY].shape[:2], dtype=torch.bool)
    batch["task"] = [str(x) for x in arrays["instruction"][rows]]
    return batch


def training_autocast(dtype: str, device_type: str) -> contextlib.AbstractContextManager:
    """lerobot-train's precision: its Accelerator takes mixed_precision from the policy dtype (bfloat16 -> bf16,
    float32 -> no), and accelerate's bf16 autocast is torch.autocast(device_type, dtype=torch.bfloat16)."""
    import torch

    mixed = {"bfloat16": "bf16", "float16": "fp16", "float32": "no"}[dtype]
    if mixed == "no":
        return contextlib.nullcontext()
    return torch.autocast(device_type=device_type, dtype={"bf16": torch.bfloat16, "fp16": torch.float16}[mixed])


def per_sample_losses(policy: Any, preprocessor: Any, arrays: dict[str, np.ndarray], rows: np.ndarray,
                      autocast: Callable[[], contextlib.AbstractContextManager], rotate: bool = False) -> np.ndarray:
    """PI05Policy.forward(batch, reduction="none") on these samples with their stored noise and time (float64 copies
    of the float32 losses). policy is the PI05Policy itself (inside a PeftModel: peft.base_model.model)."""
    import torch

    from aprpt.learners.pi05_flow import flow_batch, flow_forward

    batch = preprocessor(raw_batch(arrays, rows, rotate))
    device = batch[ACTION_KEY].device
    noise = torch.from_numpy(np.ascontiguousarray(arrays["noise"][rows])).to(device)
    t = torch.from_numpy(np.ascontiguousarray(arrays["time"][rows])).to(device)
    with torch.no_grad(), autocast():
        loss = flow_forward(policy, flow_batch(policy, batch, noise=noise, time=t)).per_sample
    if loss.dtype != torch.float32 or loss.shape != (len(rows),) or not bool(torch.isfinite(loss).all()):
        raise RuntimeError(f"per-sample loss {loss.dtype} {tuple(loss.shape)} for {len(rows)} samples, finite: {bool(torch.isfinite(loss).all())}")
    return loss.double().cpu().numpy()


def normalized_features(config: dict[str, Any]) -> set[str]:
    """Features (config.json) whose type's normalization mode is not IDENTITY, i.e. the ones the normalizer changes;
    a type missing from normalization_mapping counts as normalized."""
    modes = config["normalization_mapping"]
    feats = {**config["input_features"], **config["output_features"]}
    return {k for k, f in feats.items() if modes.get(f["type"]) != "IDENTITY"}


def same_statistic(a: np.ndarray, b: np.ndarray, exact_shape: bool) -> bool:
    """The same values in the same order; the shapes must match too when exact_shape, else only the sizes."""
    if exact_shape and a.shape != b.shape:
        return False
    return a.size == b.size and np.array_equal(a.reshape(-1), b.reshape(-1))


def check_adapter(adapter: Path, v044: Path) -> None:
    """Raise unless v044's preprocessor and config serve this adapter: its adapter_config.json names v044 as the base,
    its config.json agrees on FORWARD_CONFIG_KEYS (relative actions off), its policy_preprocessor.json has v044's
    steps, and its normalizer state holds v044's statistics (build_dataset.py wrote them into every arm's dataset and
    lerobot-train saved those): the same keys with the same values, and the same shapes for the features the
    normalizer changes (normalized_features: state and action, MEAN_STD). For the others (the IDENTITY cameras, the
    index columns) only an array's layout may differ: lerobot-train stores a camera's count as (1, 1, 1) where v044's
    file has (1,)."""
    from peft import PeftConfig
    from safetensors.numpy import load_file

    base = PeftConfig.from_pretrained(str(adapter)).base_model_name_or_path
    if not base or os.path.realpath(Path(base) / "model.safetensors") != os.path.realpath(v044 / "model.safetensors"):
        raise ValueError(f"{adapter} was trained on {base}, not on {v044}")
    a, v = (json.loads((d / "config.json").read_text()) for d in (adapter, v044))
    diff = [k for k in FORWARD_CONFIG_KEYS if a.get(k) != v.get(k)] + (["use_relative_actions"] if a.get("use_relative_actions") else [])
    if diff:
        raise ValueError(f"{adapter}/config.json differs from v044's in {diff}")

    def steps(d: Path) -> list[Any]:
        s = json.loads((d / "policy_preprocessor.json").read_text())["steps"]
        return [x for x in s if x.get("registry_name") != "device_processor"]

    if steps(adapter) != steps(v044):
        raise ValueError(f"{adapter}/policy_preprocessor.json differs from v044's")
    (vs,), (as_,) = (sorted(d.glob("policy_preprocessor_step_*_normalizer_processor.safetensors")) for d in (v044, adapter))
    x, y = load_file(str(vs)), load_file(str(as_))
    normalized = normalized_features(v)
    bad = sorted(set(x) ^ set(y)) + [k for k in sorted(set(x) & set(y)) if not same_statistic(x[k], y[k], k.rsplit(".", 1)[0] in normalized)]
    if bad:
        raise ValueError(f"{adapter}: normalization statistics differ from v044's: {bad[:5]}")


class Pi05Probe:
    """v044 loaded once, as screen.py loads it (aprpt.policies.pi05: weights checked, eval mode, TF32 on as in
    lerobot-train), with its preprocessor; cuDNN kernels fixed so every policy gets the same arithmetic. Adapters go
    on with PeftModel.from_pretrained and come off with unload(), which leaves v044's own modules.

    Every loss is computed with no parameter requiring grad, v044's and every adapter's alike. On the real v044 under
    bf16 autocast (CPU, 2026-11-03) that flag alone moved a per-sample loss by up to 1e-4: v044 as loaded (every
    parameter requiring grad) gave other losses than v044 after an adapter had been put on and taken off (PEFT's
    inference-mode loading turns the flag off everywhere), and only the flag differed. PEFT also turns it back on for
    the LoRA weights when disable_adapter() ends. So it is turned off at loading and again before every batch."""

    def __init__(self, v044: Path, device: str = "cuda"):
        import torch

        from aprpt.core.types import CkptRef
        from aprpt.policies.pi05 import Pi05Policy

        loaded = Pi05Policy(CkptRef(str(v044)), device=device, seed=None)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        self.v044 = Path(v044)
        self.base = loaded.policy
        self.base.requires_grad_(False)
        self.preprocessor = loaded.preprocessor
        self.config = loaded.config
        self.device = loaded.device
        self.peft: Any = None

    @property
    def policy(self) -> Any:
        return self.base if self.peft is None else self.peft.base_model.model

    @property
    def sampling(self) -> TimeSampling:
        return TimeSampling.of(self.config)

    def autocast(self) -> contextlib.AbstractContextManager:
        return training_autocast(self.config.dtype, self.device.type)

    def check(self, probe: ProbeSet) -> None:
        h, d = probe.arrays["noise"].shape[1:]
        if (h, d) != (self.config.chunk_size, self.config.max_action_dim) or h != probe.meta["chunk_size"]:
            raise SystemExit(f"probe set chunks {h} x {d}, the policy {self.config.chunk_size} x {self.config.max_action_dim}")

    def losses(self, arrays: dict[str, np.ndarray], rows: np.ndarray, rotate: bool = False) -> np.ndarray:
        self.policy.requires_grad_(False)  # one arithmetic for every policy and batch (class docstring)
        return per_sample_losses(self.policy, self.preprocessor, arrays, rows, self.autocast, rotate)

    def put_on(self, adapter: Path, check: bool = True) -> None:
        """A failure that leaves LoRA layers on v044 ends the run (SystemExit): the next adapter would stack on them."""
        from peft import PeftModel

        if self.peft is not None:
            raise SystemExit("an adapter is already on v044")
        if check:
            check_adapter(adapter, self.v044)
        try:
            self.peft = PeftModel.from_pretrained(self.base, str(adapter))  # is_trainable=False: inference mode
        except Exception as e:
            if has_lora(self.base):
                traceback.print_exc()
                raise SystemExit(f"{adapter}: loading failed half-way{' (CUDA out of memory)' if is_oom(e) else ''} and left "
                                 "LoRA layers on v044: stopped") from None
            raise
        self.peft.eval()
        if not has_lora(self.peft):
            self.take_off()
            raise RuntimeError(f"{adapter}: no LoRA parameter after loading")

    def take_off(self) -> None:
        if self.peft is not None:
            self.base, self.peft = self.peft.unload(), None
        if has_lora(self.base):
            raise SystemExit("LoRA parameters left on v044 after unload(): stopped")
        self.base.eval()

    def disabled(self) -> contextlib.AbstractContextManager:
        return self.peft.disable_adapter()


def has_lora(module: Any) -> bool:
    return any("lora_" in n for n, _ in module.named_parameters())


def versions() -> dict[str, str]:
    import lerobot
    import peft
    import torch

    return {"torch": torch.__version__, "lerobot": lerobot.__version__, "peft": peft.__version__}


def is_oom(e: BaseException | None) -> bool:
    """A CUDA out-of-memory error: torch's OutOfMemoryError, or an error whose message says so, also as the cause or
    the context of another error."""
    seen = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if type(e).__name__ == "OutOfMemoryError" or "CUDA out of memory" in str(e):
            return True
        e = e.__cause__ or e.__context__
    return False


def cublas_version() -> str:
    """The version of the cuBLAS this process has loaded (torch's CUDA build loads it on import), or "?"; it never
    loads one itself."""
    import ctypes

    for name in ("libcublas.so.12", "libcublas.so.13", "libcublas.so"):
        try:
            lib = ctypes.CDLL(name, mode=os.RTLD_NOLOAD | os.RTLD_LAZY)
        except (OSError, AttributeError):
            continue
        parts = []
        for prop in (0, 1, 2):  # libraryPropertyType MAJOR_VERSION, MINOR_VERSION, PATCH_LEVEL
            v = ctypes.c_int()
            if lib.cublasGetProperty(prop, ctypes.byref(v)) != 0:
                return "?"
            parts.append(str(v.value))
        return ".".join(parts)
    return "?"


def cuda_report() -> str:
    """One line on this process's CUDA arithmetic, for the log once the model is loaded: torch's CUDA and cuDNN, the
    cuBLAS loaded, the device (name, UUID, PCI bus id, compute capability, SMs, memory) and the backend flags in
    effect."""
    import torch

    b = torch.backends
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # some of these flags are read through APIs torch is replacing
        flags = {
            "cudnn.deterministic": b.cudnn.deterministic, "cudnn.benchmark": b.cudnn.benchmark,
            "cudnn.allow_tf32": b.cudnn.allow_tf32, "cuda.matmul.allow_tf32": b.cuda.matmul.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda.matmul.allow_bf16_reduced_precision_reduction": getattr(b.cuda.matmul, "allow_bf16_reduced_precision_reduction", "?"),
            "cuda.matmul.fp32_precision": getattr(b.cuda.matmul, "fp32_precision", "?"),
        }
        device = "no CUDA device"
        if torch.cuda.is_available():
            i = torch.cuda.current_device()
            p = torch.cuda.get_device_properties(i)
            device = (f"device {i} {p.name}, UUID {getattr(p, 'uuid', '?')}, PCI {getattr(p, 'pci_bus_id', '?')}, "
                      f"sm_{p.major}{p.minor}, {p.multi_processor_count} SMs, {p.total_memory / 2**30:.1f} GiB")
    return (f"CUDA {torch.version.cuda}, cuDNN {b.cudnn.version()}, cuBLAS {cublas_version()}; {device}; "
            + ", ".join(f"{k} {v}" for k, v in flags.items()))


def cuda_memory() -> str:
    """This process's peak CUDA memory, for the log at its end."""
    import torch

    if not torch.cuda.is_initialized():
        return "CUDA memory: CUDA was not used"
    return (f"CUDA memory: max allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
            f"max reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB")


# ---------------------------------------------------------------- the run


def list_adapters(R: Path, cfg: dict[str, Any]) -> tuple[list[tuple[str, str, Path]], list[str]]:
    """([(task, tag, adapter dir)] of R/done, sorted; v044's markers left out (one v044.json serves every task)),
    [errors]: a done name of no configured task, or an adapter that is not where arm_job3.sh leaves it."""
    refuse_sealed(R)
    names = sorted(cfg["tasks"], key=len, reverse=True)
    out, errors = [], []
    for marker in sorted(p.name for p in (R / "done").iterdir()) if (R / "done").is_dir() else []:
        task = next((n for n in names if marker.startswith(n + "_")), None)
        if task is None:
            errors.append(f"done/{marker}: no task of config.json")
            continue
        tag = marker[len(task) + 1 :]
        if tag == "v044":
            continue
        adapter = R / "train" / marker / "checkpoints" / "last" / "pretrained_model"
        refuse_sealed(adapter)
        if not (adapter / ADAPTER_WEIGHTS).is_file():
            errors.append(f"done/{marker}: no {adapter / ADAPTER_WEIGHTS}")
            continue
        out.append((task, tag, adapter))
    return sorted(out), errors


def is_replay(tag: str) -> bool:
    """An arm with self-rollout replay: the tag without its seed (_s1000) and then without its step-trajectory point
    (TRAJECTORY, as analyze_round3.py strips it) ends with _rep. guided3_rep_s1000, guided3_rep_p2.5_s1000 -> True;
    guided3_s1000, guided3_p2.5_s1000 -> False."""
    return TRAJECTORY.sub("", tag.rsplit("_s", 1)[0]).endswith("_rep")


def smoke_pick(adapters: list[tuple[str, str, Path]]) -> list[tuple[str, str, Path]]:
    """The first adapter of an arm without replay and the first of a replay arm."""
    plain = [a for a in adapters if not is_replay(a[1])]
    rep = [a for a in adapters if is_replay(a[1])]
    if not plain or not rep:
        raise SystemExit(f"smoke needs a done adapter with and one without replay: {len(plain)} without, {len(rep)} with")
    return [plain[0], rep[0]]


def same(a: np.ndarray, b: np.ndarray, tol: float) -> bool:
    """The losses of one batch agree: bit for bit when tol is 0 (the rule), else every sample within tol and the batch's
    mean difference within tol / 5 (only for the written fallback rule)."""
    if np.shape(a) != np.shape(b):
        return False
    if tol == 0:
        return bool(np.array_equal(a, b))
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    return bool(np.all(np.abs(d) <= tol) and abs(d.mean()) <= tol / 5)


def diffs(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(max |a - b|, |mean(a - b)|) of one batch, for the log."""
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    return float(np.abs(d).max()), float(abs(d.mean()))


def exactly(tol: float) -> str:
    return "bit for bit" if tol == 0 else f"within tol {tol:g} per sample and {tol / 5:g} for a batch's mean"


def check_batches(probe: ProbeSet, tasks: Iterable[tuple[str, int]]) -> list[np.ndarray]:
    """The batches a check computes again, tasks in stored order: each task's first batch and its last when that one is
    not full (8, 16 or 24 samples in round 3), so that every batch shape of a run is checked too."""
    out = []
    for task in [t for t in probe.tasks if t in set(tasks)]:
        b = probe.batches([task])
        out += [b[0]] + ([b[-1]] if len(b) > 1 and len(b[-1]) < BATCH else [])
    return out


def shapes(batches: list[np.ndarray]) -> str:
    """'12 x 32, 4 x 16, 4 x 8': how many batches of each size, largest first."""
    sizes: dict[int, int] = defaultdict(int)
    for b in batches:
        sizes[len(b)] += 1
    return ", ".join(f"{n} x {s}" for s, n in sorted(sizes.items(), reverse=True))


def compute(model: Any, probe: ProbeSet, batches: list[np.ndarray], losses: np.ndarray, log: Callable[[str], None], what: str) -> float:
    """Fill losses[rows] batch by batch; returns the seconds it took."""
    start, last = time.perf_counter(), time.perf_counter()
    done = 0
    for rows in batches:
        losses[rows] = model.losses(probe.arrays, rows)
        done += len(rows)
        if time.perf_counter() - last > 60:
            last = time.perf_counter()
            log(f"  {what}: {done}/{sum(map(len, batches))} samples ({done / (last - start):.1f}/s)")
    return time.perf_counter() - start


def v044_checks(model: Any, probe: ProbeSet, v044: np.ndarray, tol: float, log: Callable[[str], None]) -> tuple[bool, bool]:
    """(repeat, rotation) on the check_batches of every task, each computed with v044 as it is and with both images
    turned by 180 degrees. repeat: the losses are v044's stored ones (same(): bit for bit with tol 0); v044 may have
    been computed in this process or by an earlier run (v044.json). rotation: the turned images make the loss clearly
    higher, overall ratio >= ROTATION_MIN_RATIO and > 1 on every task; a loss that does not rise means the images do
    not reach the model the way they reached it in training."""
    repeat, rotation, tot_n, tot_r, worst, every = True, True, 0.0, 0.0, (0.0, 0.0), []
    for task in probe.tasks:
        batches = check_batches(probe, [task])
        every += batches
        normal = [model.losses(probe.arrays, rows) for rows in batches]
        rotated = [model.losses(probe.arrays, rows, rotate=True) for rows in batches]
        again = all(same(x, v044[rows], tol) for x, rows in zip(normal, batches, strict=True))
        d = [diffs(x, v044[rows]) for x, rows in zip(normal, batches, strict=True)]
        worst = (max(worst[0], *(x[0] for x in d)), max(worst[1], *(x[1] for x in d)))
        n, r = np.concatenate(normal), np.concatenate(rotated)
        ratio = r.mean() / n.mean()
        tot_n, tot_r = tot_n + n.sum(), tot_r + r.sum()
        repeat &= again
        rotation &= ratio > 1
        log(f"  rotated images {task[0]}:{task[1]} ({len(batches)} batches, {len(n)} samples): loss {n.mean():.4f} -> "
            f"{r.mean():.4f} (x{ratio:.2f}), higher on {int((r > n).sum())}/{len(n)} samples; v044 repeats its stored losses: {again}"
            + ("" if again else f" (max |diff| {max(x[0] for x in d):.3g}, max |batch mean diff| {max(x[1] for x in d):.3g})"))
    ratio = tot_r / tot_n
    rotation &= ratio >= ROTATION_MIN_RATIO
    log(f"v044 repeat check: {len(every)} batches ({shapes(every)}; each task's first, and its last when not full) give "
        f"v044's stored losses {exactly(tol)}: {'PASSED' if repeat else 'FAILED'} (max |diff| {worst[0]:.3g}, "
        f"max |batch mean diff| {worst[1]:.3g})")
    log(f"rotated-image check on the same {len(every)} batches: overall x{ratio:.2f} (need >= {ROTATION_MIN_RATIO} and > 1 "
        f"on every task): {'PASSED' if rotation else 'FAILED'}")
    return repeat, rotation


class RunLock:
    """FMR/run.lock holding the owner's pid: one run at a time. The pid is written to a file of this process first,
    which is then hard-linked to run.lock: run.lock appears with its pid in it or not at all, and the link fails when
    it exists. A lock whose pid is no running process (/proc/<pid> gone) is taken over; a lock that holds anything but
    a pid (empty, not a number; this code never leaves one) counts as a run that is going, never taken over. Taking,
    taking over and removing the lock happen under an flock on the FMR directory itself (the kernel drops it when its
    process ends; no extra file), so two runs that start together, also on a stale lock, never both get it. Once it has
    the lock, the run removes what runs that are gone left behind (sweep; removed lists them)."""

    def __init__(self, fmr: Path):
        self.path = fmr / "run.lock"
        self.removed: list[Path] = []

    @contextlib.contextmanager
    def guard(self) -> Iterator[None]:
        import fcntl

        fd = os.open(self.path.parent, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    def __enter__(self) -> RunLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        mine = self.path.with_name(f".{self.path.name}.{os.getpid()}")
        mine.write_text(str(os.getpid()))
        try:
            with self.guard():
                try:
                    os.link(mine, self.path)
                except FileExistsError:
                    pid = self.path.read_text().strip()
                    if not pid.isdigit():
                        raise SystemExit(f"{self.path} holds {pid!r}, not a pid: taken as a run that is going "
                                         "(remove the file once no run is going)") from None
                    if Path(f"/proc/{pid}").exists():
                        raise SystemExit(f"{self.path}: another run (pid {pid}) is going") from None
                    os.replace(mine, self.path)  # its run is gone: taken over, run.lock never missing
                self.removed = self.sweep()
                return self
        finally:
            mine.unlink(missing_ok=True)

    def sweep(self) -> list[Path]:
        """Remove what runs whose process is gone left behind (killed between writing a file and renaming it): FMR's
        .v044.json.tmp.<pid> and .run.lock.<pid>, and .<tag>.json.tmp.<pid> in its task directories; those exact names,
        regular files only, and only when /proc/<pid> is gone. probe_set/ is not touched. A file (or task directory)
        that is gone by the time it is looked at is passed over: a run stopped while it waits for the guard removes its
        own .run.lock.<pid> meanwhile. Called under the guard by the run that has just taken the lock; returns what it
        removed."""
        fmr = self.path.parent
        found = [(p, LEFTOVER_ROOT) for p in fmr.iterdir()]
        for d in fmr.iterdir():
            if d.name != "probe_set" and d.is_dir() and not d.is_symlink():
                try:
                    found += [(p, LEFTOVER_TASK) for p in d.iterdir()]
                except FileNotFoundError:
                    continue
        removed = []
        for p, pattern in sorted(found, key=lambda x: x[0]):
            m = pattern.fullmatch(p.name)
            if not m or Path(f"/proc/{m.group(1)}").exists():
                continue
            try:
                regular = stat.S_ISREG(p.lstat().st_mode)
            except FileNotFoundError:
                continue
            if regular:
                p.unlink(missing_ok=True)
                removed.append(p)
        return removed

    def __exit__(self, *exc: Any) -> None:
        with self.guard():
            if self.path.exists() and self.path.read_text().strip() == str(os.getpid()):
                self.path.unlink()


def report(errors: list[str], log: Callable[[str], None]) -> int:
    log(f"{len(errors)} errors" + "".join(f"\n  {e}" for e in errors) if errors else "no errors")
    return 1 if errors else 0


def run_probe(R: Path, fmr: Path, cfg: dict[str, Any], make_model: Callable[[], Any], script_sha256: str,
              versions: dict[str, str], smoke: bool = False, tol: float = 0.0, log: Callable[[str], None] = print,
              gpu: str = "G", fresh_ok: bool = True) -> int:
    """v044.json, then FMR/<task>/<tag>.json for every adapter with a done marker (smoke: one without and one with
    replay). Current files are kept, others (re)computed; an adapter that fails is reported and the others go on, but a
    CUDA out-of-memory error stops the run (the GPU is shared: the next adapters would fail too and take memory from
    its other users; a later run resumes). The probe set is named by its fingerprint: the script that built it
    (meta.json) may be an earlier version than this one, and results name this run's script.
    Under RunLock (which first removes what killed runs left): v044 is computed afresh (v044.json missing or not
    current) only with fresh_ok (the job's GPU tests passed) and only when FMR holds no adapter result a run would keep
    (made against another v044: never mixed with a new one). Then make_model(), the stored draws checked against the
    definition with the model's time sampling, v044 (computed or kept) and v044_checks, before v044.json is written and
    before any adapter: when v044 does not give its stored losses again (in this process / on this GPU), or the rotated
    images do not raise the loss, no adapter is computed, each with its own ERROR line. tol 0: every repeat check (v044
    again, the adapter disabled) must give v044's losses bit for bit (same()). gpu names the GPU in the messages.
    Returns the exit code: 1 when anything failed."""
    refuse_sealed(R, fmr)
    probe = load_probe_set(fmr)
    ret = retention_tasks(cfg)
    if union_tasks(ret) != probe.tasks:
        raise SystemExit(f"config.json's retention tasks {union_tasks(ret)} are not the probe set's {probe.tasks}")
    adapters, errors = list_adapters(R, cfg)
    for e in errors:
        log(f"ERROR {e}")
    built_by = probe.meta["script_sha256"]
    log(f"probe set {probe.fingerprint}: {probe.n} samples of {len(probe.tasks)} tasks, built by script {built_by[:16]}"
        + ("" if built_by == script_sha256 else f" (this run: script {script_sha256[:16]})"))
    n_v044 = sum(1 for p in (R / "done").iterdir() if p.name.endswith("_v044")) if (R / "done").is_dir() else 0
    log(f"{len(adapters)} adapters with a done marker; {n_v044} v044 markers left out (v044.json serves every task)")
    restart = f"run_fm_gpu.sh {gpu} full{f' {tol:g}' if tol else ''}"  # how the handoff command is to be started again
    rerun = f"once the GPU is free, start the job again with the handoff command (run_fm_gpu.sh's header) as {restart}"
    with RunLock(fmr) as lock:
        if lock.removed:
            log(f"removed {len(lock.removed)} files that runs which are gone left behind: "
                + ", ".join(str(p.relative_to(fmr)) for p in lock.removed))
        path = fmr / "v044.json"
        have, why = current_losses(path, probe, None, "v044", script_sha256, None, versions, np.arange(probe.n))
        fresh = have is None
        if fresh and not fresh_ok:
            raise SystemExit(f"{path}: {why}; v044 would be computed afresh, which a job does only after its GPU tests "
                             f"passed: move v044.json (if any) to a directory outside FMR, then start the job again with the handoff "
                             f"command (run_fm_gpu.sh's header) as {restart}: it runs them first then")
        if fresh:
            mixed = [f"{task}/{tag}" for task, tag, adapter in adapters
                     if current_losses(fmr / task / f"{tag}.json", probe, task, tag, script_sha256, sha256_file(adapter / ADAPTER_WEIGHTS),
                                       versions, probe.rows(ret[task]))[0] is not None]
            if mixed:
                raise SystemExit(f"v044 is to be computed afresh ({path}: {why}), but FMR holds {len(mixed)} adapter results a "
                                 f"run would keep ({', '.join(mixed[:3])}{', ...' if len(mixed) > 3 else ''}), made against "
                                 "another v044: they are not mixed with a new one. To start over, first move v044.json (if any) "
                                 "and every <task>/<tag>.json to a directory outside FMR, keeping their relative paths")
        v044 = np.full(probe.n, np.nan)
        stage = "loading v044"
        try:
            model = make_model()
            model.check(probe)
            try:
                check_draws(probe.arrays, model.sampling)
            except ValueError as e:
                raise SystemExit(f"{probe.root}: {e}") from None
            log(f"noise and time of all {probe.n} samples: the definition's draws with the policy's {model.sampling}")
            if fresh:
                stage = "v044's losses"
                log(f"v044: {probe.n} samples ({why})")
                secs = compute(model, probe, probe.batches(probe.tasks), v044, log, "v044")
                log(f"v044: {probe.n} samples in {secs:.0f} s ({probe.n / secs:.1f}/s), mean loss {v044.mean():.4f}")
            else:
                v044[:] = have
                log(f"v044: kept {path}")
            stage = "v044's checks"
            repeat, rotation = v044_checks(model, probe, v044, tol, log)
        except Exception as e:
            if not is_oom(e):
                raise
            errors.append(f"v044 ({stage}): {type(e).__name__}: {e}")
            log(f"ERROR CUDA out of memory on GPU {gpu} during {stage}: stopped before any adapter"
                + (f"; {path} not written" if fresh else "") + f"; {rerun}")
            return report(errors, log)
        if not repeat and fresh:
            log(f"ERROR v044 does not repeat the losses it has just computed {exactly(tol)} in this process / on this GPU")
        elif not repeat:
            log(f"ERROR v044 does not reproduce its stored losses ({path}, from an earlier run) {exactly(tol)} in this "
                "process / on this GPU. Another process on this GPU can cause it (with little free memory cuDNN may choose "
                "other kernels): check nvidia-smi and run again once the GPU is free, on the GPU that computed them; only "
                "to start over on this GPU, first move v044.json and every <task>/<tag>.json to a directory outside FMR, "
                "keeping their relative paths")
        if not rotation:
            log("ERROR the rotated-image check failed")
        if not (repeat and rotation):
            log("no adapter is computed" + (f"; {path} not written" if fresh else ""))
            return 1
        if fresh:
            write_json_atomic(path, result_doc(None, "v044", probe.fingerprint, script_sha256, None, versions, probe.keys(), v044))
            log(f"wrote {path}")
        todo = smoke_pick(adapters) if smoke else adapters
        log(f"{len(todo)} of the {len(adapters)} adapters to check" + (" (smoke: one without, one with replay)" if smoke else ""))
        times, kept, failed, left = [], 0, 0, 0
        for i, (task, tag, adapter) in enumerate(todo):
            out = fmr / task / f"{tag}.json"
            try:
                refuse_sealed(out)
                sha = sha256_file(adapter / ADAPTER_WEIGHTS)
                rows = probe.rows(ret[task])
                have, why = current_losses(out, probe, task, tag, script_sha256, sha, versions, rows)
                if have is not None:
                    log(f"{task}/{tag}: kept {out}")
                    kept += 1
                    continue
                start = time.perf_counter()
                batches = probe.batches(ret[task])
                first = probe.batches([t for t in probe.tasks if t in set(ret[task])][:1])  # its first retention task's
                check = [first[0]] + ([first[-1]] if len(first) > 1 else [])
                losses = np.full(probe.n, np.nan)
                model.put_on(adapter)
                try:
                    with model.disabled():
                        base = [model.losses(probe.arrays, b) for b in check]
                    d = [diffs(x, v044[b]) for x, b in zip(base, check, strict=True)]
                    worst = (max(x[0] for x in d), max(x[1] for x in d))
                    if not all(same(x, v044[b], tol) for x, b in zip(base, check, strict=True)):
                        raise RuntimeError(f"with the adapter disabled, the check batches ({shapes(check)}) do not give v044's losses "
                                           f"{exactly(tol)} (max |diff| {worst[0]:.3g}, max |batch mean diff| {worst[1]:.3g}): "
                                           "the adapter is not on v044 as loaded")
                    compute(model, probe, batches, losses, log, f"{task}/{tag}")
                finally:
                    model.take_off()
                write_json_atomic(out, result_doc(task, tag, probe.fingerprint, script_sha256, sha, versions, probe.keys(rows), losses[rows]))
                secs = time.perf_counter() - start
                times.append(secs)
                log(f"{task}/{tag}: {len(rows)} samples in {secs:.0f} s ({why}), mean loss {losses[rows].mean():.4f} "
                    f"(v044 {v044[rows].mean():.4f}); disabled, the check batches ({shapes(check)}) gave v044's losses "
                    f"(max |diff| {worst[0]:.3g}) -> {out}")
            except Exception as e:  # noqa: BLE001 - one bad adapter must not stop the others; it is reported
                errors.append(f"{task}/{tag}: {type(e).__name__}: {e}")
                if is_oom(e):  # the shared GPU is full: the next adapters would only fail too, taking memory from its users
                    left = len(todo) - i
                    log(f"ERROR CUDA out of memory on GPU {gpu} during {task}/{tag}: stopped; {len(times) + kept} done, "
                        f"{left} left; {rerun}")
                    break
                failed += 1
                log(f"ERROR {task}/{tag}:\n{traceback.format_exc()}")
        if smoke and times:
            others = sum(1 for a in adapters if a not in todo)
            log(f"smoke: {len(times)} adapters, {sum(times) / len(times):.0f} s each; the other {others} take at most about "
                f"{math.ceil(others * sum(times) / len(times) / 60)} min")
        log(f"adapters: {len(times)} computed, {kept} kept, {failed} failed" + (f", {left} left (stopped)" if left else "")
            + f", of {len(todo)} checked")
    return report(errors, log)
