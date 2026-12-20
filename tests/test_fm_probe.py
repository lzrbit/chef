"""CPU tests of probe construction, reproducibility, pairing and validation.
Set APRPT_FM_GPU_TESTS=1 to enable the two v044 checks on CUDA.
"""

import contextlib
import dataclasses
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

from aprpt import paths
from aprpt.probes import fm_loss
from aprpt.probes.fm_loss import (
    BATCH,
    META_KEYS,
    RESULT_KEYS,
    Episode,
    RunLock,
    TimeSampling,
    build_probe_set,
    check_draws,
    current_losses,
    draw,
    frame_positions,
    is_replay,
    list_adapters,
    load_probe_set,
    match_episodes,
    refuse_sealed,
    retention_tasks,
    run_probe,
    sample_seed,
    save_npz,
    sha256_file,
    smoke_pick,
    task_languages,
    union_tasks,
    write_probe_set,
)

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # no GPU was given: keep this process off the shared GPUs

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "probes" / "retention_fm_loss.py"
V044 = paths.PRETRAINED / "pi05_libero_finetuned_v044"
DATASET = paths.DATASETS / "libero_lerobot"
SAMPLING = TimeSampling(1.5, 1.0, 0.999, 0.001)
SHA = "5" * 64  # the script sha256 the fake runs use
VERS = {"torch": "t", "lerobot": "l", "peft": "p"}
TIERS = {  # round 3's config.json
    "libero_spatial_swap_0": {"a": [["libero_spatial", 0]], "b": [["libero_spatial", 2], ["libero_spatial", 3]], "c": [["libero_goal", 8]], "d": [["libero_goal", 7]]},
    "libero_goal_swap_1": {"a": [["libero_goal", 1]], "b": [["libero_goal", 8], ["libero_goal", 4]], "c": [["libero_spatial", 0]], "d": [["libero_10", 5]]},
    "libero_object_swap_0": {"a": [["libero_object", 0]], "b": [["libero_object", 1], ["libero_object", 3]], "c": [["libero_goal", 8]], "d": [["libero_goal", 7]]},
    "libero_spatial_swap_7": {"a": [["libero_spatial", 7]], "b": [["libero_spatial", 2], ["libero_spatial", 3]], "c": [["libero_goal", 8]], "d": [["libero_goal", 7]]},
}


def load_script():
    spec = importlib.util.spec_from_file_location("retention_fm_loss", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def config(tiers=TIERS) -> dict:
    return {"replay_fraction": 0.2, "tasks": {n: {"suite": "x", "task": 0, "tiers": t} for n, t in tiers.items()}}


# ---------------------------------------------------------------- frames, draws, files


def test_frame_positions_lie_inside_the_episode():
    for length in range(1, 400):
        pos = frame_positions(length, 50)
        if length < 57:
            assert pos == []
            continue
        assert len(pos) == 8 and pos == sorted(set(pos)) and pos[0] >= 0 and pos[-1] + 50 <= length
        assert pos == [int(np.floor((k + 0.5) * (length - 50 + 1) / 8)) for k in range(8)]
    assert frame_positions(57, 50) == list(range(8))
    assert frame_positions(100, 50) == [3, 9, 15, 22, 28, 35, 41, 47]


def test_noise_and_time_are_fixed_by_the_sample():
    seed = sample_seed("libero_goal", 8, 1300, 41)
    assert seed == int(hashlib.sha256(b"fm:libero_goal:8:1300:41").hexdigest()[:16], 16)
    noise, t = draw(seed, 50, 32, SAMPLING)
    again = draw(seed, 50, 32, SAMPLING)
    assert noise.dtype == np.float32 and noise.shape == (50, 32) and isinstance(t, np.float32)
    assert np.array_equal(noise, again[0]) and t == again[1]
    rng = np.random.default_rng(seed)  # the plan's recipe, written out: noise first, then t = 0.999 Beta(1.5, 1) + 0.001
    assert np.array_equal(noise, rng.standard_normal((50, 32), dtype=np.float32))
    assert t == np.float32(0.999 * rng.beta(1.5, 1.0) + 0.001)
    other = draw(sample_seed("libero_goal", 8, 1300, 47), 50, 32, SAMPLING)
    assert not np.array_equal(noise, other[0])
    ts = np.array([draw(sample_seed("s", 0, 0, f), 1, 1, SAMPLING)[1] for f in range(4000)])
    assert ts.min() >= 0.001 and ts.max() <= 1.0 and abs(ts.mean() - (0.999 * 0.6 + 0.001)) < 0.015  # E Beta(1.5, 1) = 0.6


def test_npz_bytes_do_not_depend_on_the_clock(tmp_path, monkeypatch):
    import time

    arrays = {"b": np.arange(6, dtype=np.float32).reshape(2, 3), "a": np.array(["x", "yz"]), "c.d": np.zeros((2, 1, 2), np.uint8)}
    save_npz(tmp_path / "1.npz", arrays)
    later = time.time() + 86400 * 400
    monkeypatch.setattr(time, "time", lambda: later)
    save_npz(tmp_path / "2.npz", arrays)
    monkeypatch.undo()
    assert (tmp_path / "1.npz").read_bytes() == (tmp_path / "2.npz").read_bytes()
    with zipfile.ZipFile(tmp_path / "1.npz") as z:
        assert [i.filename for i in z.infolist()] == ["a.npy", "b.npy", "c.d.npy"]
        assert {i.date_time for i in z.infolist()} == {(1980, 1, 1, 0, 0, 0)}
    with np.load(tmp_path / "1.npz", allow_pickle=False) as z:
        assert sorted(z.files) == ["a", "b", "c.d"] and all(np.array_equal(z[k], v) and z[k].dtype == v.dtype for k, v in arrays.items())


# ---------------------------------------------------------------- tasks and demonstrations


def test_retention_tasks_are_the_union_of_the_tiers():
    ret = retention_tasks(config())
    assert ret["libero_goal_swap_1"] == [("libero_goal", 1), ("libero_goal", 8), ("libero_goal", 4), ("libero_spatial", 0), ("libero_10", 5)]
    assert all(len(v) == 5 for v in ret.values())
    assert set(union_tasks(ret)) == load_script().EXPECTED_RETENTION and len(union_tasks(ret)) == 12
    bad = {**TIERS, "x": {**TIERS["libero_goal_swap_1"], "c": [["libero_goal", 1]]}}
    with pytest.raises(ValueError, match="two tiers"):
        retention_tasks(config(bad))
    with pytest.raises(ValueError, match="tiers"):
        retention_tasks(config({"x": {"a": [["s", 0]], "b": [["s", 1]], "c": [["s", 2]]}}))


def test_round3_config_gives_the_planned_retention_tasks():
    path = ROOT / "configs" / "training" / "round3.json"  # only this file is read
    if not path.exists():
        pytest.skip(f"no {path}")
    assert set(union_tasks(retention_tasks(json.loads(path.read_text())))) == load_script().EXPECTED_RETENTION


class Suite:
    def __init__(self, langs):
        self.n_tasks = len(langs)
        self._langs = langs

    def get_task(self, k):
        return type("Task", (), {"language": self._langs[k]})


def row(i, task, length, start):
    return {"episode_index": i, "tasks": [task], "length": length, "dataset_from_index": start, "dataset_to_index": start + length}


def test_episodes_match_libero_tasks_by_exact_instruction():
    langs = task_languages(["libero_goal", "libero_10"], {"libero_goal": Suite(["open it", "close it"]), "libero_10": Suite(["both"])}.__getitem__)
    assert langs == {"open it": ("libero_goal", 0), "close it": ("libero_goal", 1), "both": ("libero_10", 0)}
    eps = match_episodes([row(0, "close it", 80, 0), row(1, "both", 70, 80)], langs)
    assert eps == [Episode(0, "libero_goal", 1, 80, 0, "close it"), Episode(1, "libero_10", 0, 70, 80, "both")]
    with pytest.raises(ValueError, match="no LIBERO task"):
        match_episodes([row(0, "Close it", 80, 0)], langs)
    with pytest.raises(ValueError, match="2 instructions"):
        match_episodes([{**row(0, "close it", 80, 0), "tasks": ["close it", "both"]}], langs)
    with pytest.raises(ValueError, match="length disagree"):
        match_episodes([{**row(0, "close it", 80, 0), "dataset_to_index": 79}], langs)
    with pytest.raises(ValueError, match="share the instruction"):
        task_languages(["a", "b"], {"a": Suite(["same"]), "b": Suite(["same"])}.__getitem__)


class FakeDataset:
    """LeRobotDataset-like items (numpy): images derived from the global index, H-step action chunks."""

    def __init__(self, episodes, horizon=6, size=4, pad=(), float_images=(), wrong=()):
        self.eps = {e.index: e for e in episodes}
        self.horizon, self.size, self.pad, self.float_images, self.wrong = horizon, size, set(pad), set(float_images), set(wrong)

    def __getitem__(self, i):
        e = next(e for e in self.eps.values() if e.start <= i < e.start + e.length)
        g = np.random.default_rng(i)
        img = lambda: g.integers(0, 256, (3, self.size, self.size), dtype=np.uint8)  # noqa: E731
        item = {
            "observation.images.image": img(), "observation.images.image2": img(),
            "observation.state": g.standard_normal(8, dtype=np.float32),
            "action": g.standard_normal((self.horizon, 7), dtype=np.float32),
            "action_is_pad": np.array([i in self.pad] * self.horizon),
            "episode_index": np.int64(e.index + (i in self.wrong)), "frame_index": np.int64(i - e.start), "index": np.int64(i),
            "task": e.instruction,
        }
        if i in self.float_images:
            item["observation.images.image"] = item["observation.images.image"].astype(np.float32) / 255
        return item


def demo_episodes(tasks, per_task=3, horizon=6, short=()):
    """per_task demos of each task, or per_task[task] (lengths 20, 25, ...; the ones in short are too short),
    consecutive indices."""
    out, start = [], 0
    for ti, (s, k) in enumerate(tasks):
        for j in range(per_task[s, k] if isinstance(per_task, dict) else per_task):
            i = len(out)
            length = horizon + 5 if (s, k, j) in short else 20 + 5 * j + ti
            out.append(Episode(1000 + i, s, k, length, start, f"do {s} {k}"))
            start += length
    return out


def build(tmp, tasks, short=(), name="probe", **kw):
    eps = demo_episodes(tasks, short=short)
    arrays, info = build_probe_set(FakeDataset(eps), eps, tasks, 6, 4, SAMPLING, log=lambda m: None, **kw)
    meta = write_probe_set(tmp / name / "probe_set", arrays, info, 6, SHA)
    return eps, arrays, meta


def test_probe_set_is_the_same_when_built_again(tmp_path):
    tasks = [("libero_goal", 8), ("libero_10", 5), ("libero_goal", 1)]
    eps, arrays, meta = build(tmp_path, tasks, short={("libero_10", 5, 1)}, name="a")
    _, _, again = build(tmp_path, tasks, short={("libero_10", 5, 1)}, name="b")
    assert meta == again and (tmp_path / "a" / "probe_set" / "probe_set.npz").read_bytes() == (tmp_path / "b" / "probe_set" / "probe_set.npz").read_bytes()
    assert list(meta) == list(META_KEYS) and meta["fingerprint"] == sha256_file(tmp_path / "a" / "probe_set" / "probe_set.npz")
    assert meta["tasks"] == [{"suite": "libero_10", "task_id": 5, "demos": 3, "samples": 16}, {"suite": "libero_goal", "task_id": 1, "demos": 3, "samples": 24},
                             {"suite": "libero_goal", "task_id": 8, "demos": 3, "samples": 24}]
    assert meta["skipped_short_demos"] == 1 and meta["chunk_size"] == 6 and meta["frames_per_demo"] == 8 and meta["script_sha256"] == SHA
    probe = load_probe_set(tmp_path / "a")
    assert probe.n == 64 and probe.tasks == [("libero_10", 5), ("libero_goal", 1), ("libero_goal", 8)]
    ds = FakeDataset(eps)
    by = {e.index: e for e in eps}
    for i, (s, k, ep, f) in enumerate(probe.keys()):
        e = by[ep]
        assert (e.suite, e.task_id) == (s, k) and f in frame_positions(e.length, 6)
        item = ds[e.start + f]
        a = probe.arrays
        assert a["instruction"][i] == e.instruction and a["index"][i] == e.start + f
        assert all(np.array_equal(a[key][i], item[key]) for key in ("observation.images.image", "observation.images.image2", "observation.state", "action"))
        noise, t = draw(sample_seed(s, k, ep, f), 6, 4, SAMPLING)
        assert np.array_equal(a["noise"][i], noise) and a["time"][i] == t and a["seed"][i] == sample_seed(s, k, ep, f)
    assert [len(b) for b in probe.batches(probe.tasks)] == [16, 24, 24]  # BATCH = 32: one batch per task here
    assert BATCH == 32


def test_probe_set_rejects_items_lerobot_train_would_not_give(tmp_path):
    tasks = [("libero_goal", 8)]
    eps = demo_episodes(tasks)
    start = eps[0].start + frame_positions(eps[0].length, 6)[2]
    for kw, match in [({"pad": [start]}, "padded"), ({"float_images": [start]}, "uint8"), ({"wrong": [start]}, "episode, frame")]:
        with pytest.raises(ValueError, match=match):
            build_probe_set(FakeDataset(eps, **kw), eps, tasks, 6, 4, SAMPLING, log=lambda m: None)
    with pytest.raises(ValueError, match="no demonstration"):
        build_probe_set(FakeDataset(eps), eps, [("libero_goal", 9)], 6, 4, SAMPLING, log=lambda m: None)


def test_a_changed_probe_set_is_refused(tmp_path):
    build(tmp_path, [("libero_goal", 8)])
    root = tmp_path / "probe" / "probe_set"
    load_probe_set(tmp_path / "probe")
    meta = json.loads((root / "meta.json").read_text())
    (root / "meta.json").write_text(json.dumps({**meta, "fingerprint": "0" * 64}))
    with pytest.raises(SystemExit, match="fingerprint"):
        load_probe_set(tmp_path / "probe")
    (root / "meta.json").write_text(json.dumps({**meta, "extra": 1}))
    with pytest.raises(SystemExit, match="keys"):
        load_probe_set(tmp_path / "probe")
    (root / "meta.json").write_text(json.dumps({**meta, "frames_per_demo": 7}))
    with pytest.raises(SystemExit, match="7 frames per demonstration"):
        load_probe_set(tmp_path / "probe")


def test_locked_test_paths_are_refused(tmp_path):  # (tmp_path is named after the test: no 'sealed' in it)
    with pytest.raises(SystemExit, match="sealed"):
        refuse_sealed(tmp_path / "round3" / "eval" / "x" / "sealed" / "results.jsonl")
    (tmp_path / "sealed_dir").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "sealed_dir")
    with pytest.raises(SystemExit, match="sealed"):
        refuse_sealed(tmp_path / "link")
    refuse_sealed(tmp_path / "round3", None)
    script = load_script()
    for argv in (["probe-set", "--round", str(tmp_path / "sealed" / "round3")], ["run", "--round", str(tmp_path / "sealed" / "round3")],
                 ["probe-set", "--round", str(tmp_path / "r3"), "--dataset", str(tmp_path / "sealed")]):
        with pytest.raises(SystemExit, match="sealed"):
            script.main(argv)
    with pytest.raises(SystemExit, match="sealed"):
        list_adapters(tmp_path / "sealed", config())


# ---------------------------------------------------------------- the run, with a fake model


DONE = ["libero_goal_swap_1_v044", "libero_goal_swap_1_guided3_s1000", "libero_goal_swap_1_guided3_rep_s1000",
        "libero_spatial_swap_0_guided3_p2.5_s1000", "libero_spatial_swap_7_retarget3_s2000", "libero_spatial_swap_7_v044"]


def make_round(tmp, done=DONE, missing=(), per_task=5):
    """A synthetic round directory (config.json, done/, train/<name>/.../adapter_model.safetensors) and its probe set;
    per_task demos of 8 samples each per task (5: 40 samples, a full batch of 32 and one of 8), or per_task[task]."""
    R = tmp / "round3"
    (R / "done").mkdir(parents=True)
    (R / "config.json").write_text(json.dumps(config()))
    for name in done:
        (R / "done" / name).touch()
        if not name.endswith("_v044") and name not in missing:
            d = R / "train" / name / "checkpoints" / "last" / "pretrained_model"
            d.mkdir(parents=True)
            (d / "adapter_model.safetensors").write_bytes(name.encode())
    union = union_tasks(retention_tasks(config()))
    eps = demo_episodes(union, per_task=per_task)
    arrays, info = build_probe_set(FakeDataset(eps), eps, union, 6, 4, SAMPLING, log=lambda m: None)
    write_probe_set(R.with_name("round3_fm") / "probe_set", arrays, info, 6, SHA)
    return R, R.with_name("round3_fm")


class OutOfMemoryError(RuntimeError):
    """What torch raises when CUDA runs out of memory (torch.OutOfMemoryError); fm_loss.is_oom knows it by its name."""


OOM_MESSAGE = "CUDA out of memory. Tried to allocate 1.02 GiB. GPU 0 has a total capacity of 39.38 GiB of which 412.00 MiB is free (simulated)"


def composition(rows):
    """What a fake loss owes to its batch: 1e-7 (batch size mod 5) + 1e-9 (its first row), as GPU kernels may depend on
    the batch: a check that computes other batches than the losses were computed in sees other values."""
    return 1e-7 * (len(rows) % 5) + 1e-9 * int(rows[0])


class FakeModel:
    """loss = 0.5 + t + composition(rows) + (adapter's offset unless disabled) + shift (another GPU's arithmetic) + 1e-9
    times the calls so far when jitter (arithmetic that does not repeat); rotated images multiply it by rot. calls:
    (adapter, disabled, rotated, batch size, rows) per batch. oom: the calls (1 = the first) that raise CUDA's
    out-of-memory error (oom_as: "type", "message" or "cause", how it shows)."""

    def __init__(self, rot=3.0, fail=(), leaky=(), sampling=SAMPLING, shift=0.0, jitter=False, oom=(), oom_as="type"):
        self.rot, self.fail, self.leaky, self.sampling, self.shift, self.jitter = rot, set(fail), set(leaky), sampling, shift, jitter
        self.oom, self.oom_as = set(oom), oom_as
        self.adapter, self.off, self.calls = None, False, []

    def check(self, probe):
        pass

    def offset(self):
        if self.adapter is None or (self.off and self.adapter.parents[2].name not in self.leaky):
            return 0.0
        return 0.1 + int(hashlib.sha256(str(self.adapter).encode()).hexdigest()[:4], 16) / 65536

    def losses(self, arrays, rows, rotate=False):
        self.calls.append((self.adapter and self.adapter.parents[2].name, self.off, rotate, len(rows), tuple(int(r) for r in rows)))
        if len(self.calls) in self.oom:
            if self.oom_as == "message":
                raise RuntimeError(f"CUDA error in the forward pass: {OOM_MESSAGE}")
            if self.oom_as == "cause":
                try:
                    raise OutOfMemoryError(OOM_MESSAGE)
                except OutOfMemoryError as e:
                    raise RuntimeError("the forward pass failed") from e
            raise OutOfMemoryError(OOM_MESSAGE)
        x = (0.5 + arrays["time"][rows].astype(np.float64) + composition(rows) + self.offset() + self.shift
             + (1e-9 * len(self.calls) if self.jitter else 0.0))
        return x * self.rot if rotate else x

    def put_on(self, adapter):
        if adapter.parents[2].name in self.fail:
            raise RuntimeError("cannot load this adapter")
        self.adapter = adapter

    def take_off(self):
        self.adapter = None

    @contextlib.contextmanager
    def disabled(self):
        self.off = True
        try:
            yield
        finally:
            self.off = False


def run(R, fmr, model, smoke=False, sha=SHA, vers=VERS, tol=0.0, fresh_ok=True, made=None, make_model=None):
    """run_probe on GPU "5" with this model; made (a list) gets an entry when the model is made."""
    logs = []

    def make():
        if made is not None:
            made.append(1)
        return make_model() if make_model else model

    code = run_probe(R, fmr, json.loads((R / "config.json").read_text()), make, sha, vers, smoke=smoke, tol=tol, log=logs.append,
                     gpu="5", fresh_ok=fresh_ok)
    return code, "\n".join(logs)


def test_adapters_come_from_the_done_markers(tmp_path):
    R, _ = make_round(tmp_path, done=[*DONE, "libero_unknown_9_x_s1000", "libero_object_swap_0_self_s1000"], missing={"libero_object_swap_0_self_s1000"})
    adapters, errors = list_adapters(R, config())
    assert [(t, g) for t, g, _ in adapters] == [("libero_goal_swap_1", "guided3_rep_s1000"), ("libero_goal_swap_1", "guided3_s1000"),
                                              ("libero_spatial_swap_0", "guided3_p2.5_s1000"), ("libero_spatial_swap_7", "retarget3_s2000")]
    assert all(a == R / "train" / f"{t}_{g}" / "checkpoints" / "last" / "pretrained_model" for t, g, a in adapters)
    assert len(errors) == 2 and any("done/libero_unknown_9_x_s1000: no task" in e for e in errors)
    assert any("done/libero_object_swap_0_self_s1000: no " in e for e in errors)
    assert [is_replay(g) for g in ("guided3_rep_s1000", "retarget3_rep_s2000", "guided3_s1000", "guided3_p2.5_s1000", "same_guided3_s1000")] == [True, True, False, False, False]
    # a step-trajectory point of a replay arm (analyze_round3.py's TRAJECTORY: _p2.5, _p10) is a replay arm too
    assert [is_replay(g) for g in ("guided3_rep_p2.5_s1000", "retarget3_rep_p10_s2000", "guided3_p10_s1000", "guided3_rep_p2.5")] == [True, True, False, True]
    assert [g for _, g, _ in smoke_pick(adapters)] == ["guided3_s1000", "guided3_rep_s1000"]
    with pytest.raises(SystemExit, match="smoke"):
        smoke_pick([a for a in adapters if not is_replay(a[1])])
    R2, _ = make_round(tmp_path / "p", done=[*DONE, "libero_goal_swap_1_guided3_rep_p2.5_s1000"])  # sorts before guided3_rep_s1000
    adapters, _ = list_adapters(R2, config())
    assert adapters[0][1] == "guided3_rep_p2.5_s1000" and [g for _, g, _ in smoke_pick(adapters)] == ["guided3_s1000", "guided3_rep_p2.5_s1000"]


def test_run_writes_the_agreed_files(tmp_path):
    R, fmr = make_round(tmp_path)
    model = FakeModel()
    code, log = run(R, fmr, model)
    assert code == 0, log
    probe = load_probe_set(fmr)
    v = json.loads((fmr / "v044.json").read_text())
    assert list(v) == list(RESULT_KEYS) and v["task"] is None and v["tag"] == "v044" and v["adapter_sha256"] is None
    assert v["probe_fingerprint"] == probe.fingerprint and v["script_sha256"] == SHA and v["versions"] == VERS
    assert [tuple(s[:4]) for s in v["samples"]] == probe.keys() and len(v["samples"]) == 12 * 40
    want = np.concatenate([0.5 + probe.arrays["time"][b].astype(np.float64) + composition(b) for b in probe.batches(probe.tasks)])
    assert [s[4] for s in v["samples"]] == list(want)  # computed batch by batch, as probe.batches cuts them
    assert all(isinstance(s[0], str) and all(type(x) is int for x in s[1:4]) for s in v["samples"])
    ret = retention_tasks(config())
    for name in DONE:
        task = next(t for t in TIERS if name.startswith(t + "_"))
        tag = name[len(task) + 1 :]
        path = fmr / task / f"{tag}.json"
        assert path.exists() == (tag != "v044")
        if tag == "v044":
            continue
        doc = json.loads(path.read_text())
        assert list(doc) == list(RESULT_KEYS) and (doc["task"], doc["tag"]) == (task, tag)
        assert doc["adapter_sha256"] == hashlib.sha256(name.encode()).hexdigest() and doc["probe_fingerprint"] == probe.fingerprint
        assert {(s[0], s[1]) for s in doc["samples"]} == set(ret[task]) and len(doc["samples"]) == 5 * 40
        assert [tuple(s[:4]) for s in doc["samples"]] == probe.keys(probe.rows(ret[task]))
        rows = probe.rows(ret[task])
        assert np.all(np.array([s[4] for s in doc["samples"]]) > 0.5 + probe.arrays["time"][rows] + 0.09)
    assert sorted(p.name for p in fmr.iterdir()) == ["libero_goal_swap_1", "libero_spatial_swap_0", "libero_spatial_swap_7", "probe_set", "v044.json"]
    assert ("v044 repeat check: 24 batches (12 x 32, 12 x 8; each task's first, and its last when not full) give v044's stored "
            "losses bit for bit: PASSED (max |diff| 0, max |batch mean diff| 0)") in log
    assert "rotated-image check on the same 24 batches: overall x3.00 (need >= 1.25 and > 1 on every task): PASSED" in log
    assert log.count("disabled, the check batches (1 x 32, 1 x 8) gave v044's losses (max |diff| 0)") == 4
    # v044: 24 batches, then its checks 12 x 2 batches, as they are and rotated; each adapter: 2 disabled batches, then its
    # 10 batches (5 tasks x 40 samples)
    assert sum(c[1] for c in model.calls) == 4 * 2 and len(model.calls) == 24 + 48 + 4 * 12


def test_run_resumes_and_recomputes_what_is_stale(tmp_path):
    R, fmr = make_round(tmp_path)
    assert run(R, fmr, FakeModel())[0] == 0
    model = FakeModel()
    code, log = run(R, fmr, model)
    assert code == 0 and log.count(": kept ") == 5  # nothing computed but v044's checks (12 tasks x 2 batches x 2)
    assert len(model.calls) == 48 and {c[0] for c in model.calls} == {None} and "v044 repeats its stored losses: True" in log
    weights = R / "train" / "libero_goal_swap_1_guided3_s1000" / "checkpoints" / "last" / "pretrained_model" / "adapter_model.safetensors"
    weights.write_bytes(b"retrained")
    path = fmr / "libero_spatial_swap_7" / "retarget3_s2000.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "probe_fingerprint": "0" * 64}))
    model = FakeModel()
    code, log = run(R, fmr, model)
    assert code == 0 and [c[0] for c in model.calls[:48]] == [None] * 48
    assert {c[0] for c in model.calls[48:]} == {"libero_goal_swap_1_guided3_s1000", "libero_spatial_swap_7_retarget3_s2000"}
    assert "made with another adapter_sha256" in log and "made with another probe_fingerprint" in log
    assert json.loads((fmr / "libero_goal_swap_1" / "guided3_s1000.json").read_text())["adapter_sha256"] == hashlib.sha256(b"retrained").hexdigest()
    # a later script: the probe set (named by its fingerprint) is used as it is, every result is made again with it
    model = FakeModel()
    code, log = run(R, fmr, model, sha="6" * 64)
    assert code == 0 and "built by script 5555555555555555 (this run: script 6666666666666666)" in log
    assert log.count("made with another script_sha256") == 5 and ": kept " not in log
    docs = [json.loads(p.read_text()) for p in [fmr / "v044.json", *fmr.glob("libero_*/*.json")]]
    assert len(docs) == 5 and {d["script_sha256"] for d in docs} == {"6" * 64}
    assert json.loads((fmr / "probe_set" / "meta.json").read_text())["script_sha256"] == SHA
    # other torch / lerobot / peft versions: made again too
    code, log = run(R, fmr, FakeModel(), sha="6" * 64, vers={**VERS, "peft": "p2"})
    assert code == 0 and log.count("made with another versions") == 5


def test_a_failing_adapter_is_reported_and_the_others_go_on(tmp_path):
    R, fmr = make_round(tmp_path)
    code, log = run(R, fmr, FakeModel(fail={"libero_goal_swap_1_guided3_s1000"}, leaky={"libero_spatial_swap_7_retarget3_s2000"}))
    assert code == 1
    assert "ERROR libero_goal_swap_1/guided3_s1000" in log and "Traceback" in log and "cannot load this adapter" in log
    assert "with the adapter disabled, the check batches (1 x 32, 1 x 8) do not give v044's losses bit for bit" in log
    assert "the adapter is not on v044 as loaded" in log and "2 errors" in log
    assert "v044 does not" not in log  # v044 itself reproduced: only that adapter is off
    assert not (fmr / "libero_goal_swap_1" / "guided3_s1000.json").exists() and not (fmr / "libero_spatial_swap_7" / "retarget3_s2000.json").exists()
    assert (fmr / "libero_goal_swap_1" / "guided3_rep_s1000.json").exists() and (fmr / "libero_spatial_swap_0" / "guided3_p2.5_s1000.json").exists()
    assert not (fmr / "run.lock").exists()
    assert run(R, fmr, FakeModel())[0] == 0  # the rerun does the two that failed
    R2, fmr2 = make_round(tmp_path / "x", done=[*DONE, "libero_unknown_9_x_s1000"])
    code, log = run(R2, fmr2, FakeModel())
    assert code == 1 and "ERROR done/libero_unknown_9_x_s1000" in log and (fmr2 / "libero_goal_swap_1" / "guided3_s1000.json").exists()
    assert "adapters: 4 computed, 0 kept, 0 failed, of 4 checked" in log


def test_smoke_runs_v044_the_rotation_check_and_two_adapters(tmp_path):
    R, fmr = make_round(tmp_path)
    code, log = run(R, fmr, FakeModel(rot=0.9), smoke=True)
    assert code == 1 and "FAILED" in log and not (fmr / "v044.json").exists() and not (fmr / "libero_goal_swap_1").exists()
    model = FakeModel()
    code, log = run(R, fmr, model, smoke=True)
    assert code == 0 and "PASSED" in log and "smoke: 2 adapters" in log and "the other 2 take at most about" in log
    assert sorted(p.name for p in (fmr / "libero_goal_swap_1").iterdir()) == ["guided3_rep_s1000.json", "guided3_s1000.json"]
    assert not (fmr / "libero_spatial_swap_0").exists()
    model = FakeModel()
    code, log = run(R, fmr, model, smoke=True)  # v044.json kept, the check runs again and compares with it
    assert code == 0 and sum(c[2] for c in model.calls) == 24 and "v044 repeats its stored losses: True" in log and "v044: kept" in log
    model = FakeModel()
    code, log = run(R, fmr, model)  # full after smoke: v044.json kept, and both checks again before the other two adapters
    assert code == 0 and "v044: kept" in log and log.count("v044 repeats its stored losses: True") == 12 and log.count(": kept ") == 3
    assert "v044 repeat check: 24 batches" in log and "give v044's stored losses bit for bit: PASSED" in log and "rotated-image check" in log
    assert len(model.calls) == 48 + 2 * 12 and [c[0] for c in model.calls[:48]] == [None] * 48


def test_v044_must_give_its_stored_losses_again(tmp_path):
    """Every run computes v044 again on each task's first batch before any adapter: when it does not give the stored
    losses bit for bit (another GPU's arithmetic, or arithmetic that does not repeat), no adapter is computed, with an
    error of its own (not the one of an adapter that is not on v044)."""
    R, fmr = make_round(tmp_path)
    assert run(R, fmr, FakeModel(), smoke=True)[0] == 0
    stored = (fmr / "v044.json").read_bytes()
    for model in (FakeModel(shift=1e-12), FakeModel(jitter=True)):  # full on "another GPU", or not deterministic
        code, log = run(R, fmr, model)
        assert code == 1 and "v044: kept" in log
        assert f"ERROR v044 does not reproduce its stored losses ({fmr / 'v044.json'}, from an earlier run) bit for bit in this process / on this GPU" in log
        assert "Another process on this GPU can cause it" in log.split("does not reproduce its stored losses")[1].split("move v044.json")[0]
        assert "give v044's stored losses bit for bit: FAILED" in log
        assert "the rotated-image check failed" not in log and "is not on v044 as loaded" not in log and "no adapter is computed" in log
        assert len(model.calls) == 48 and all(c[0] is None for c in model.calls)  # v044's checks only, no adapter put on
        assert (fmr / "v044.json").read_bytes() == stored and not (fmr / "libero_spatial_swap_0").exists() and not (fmr / "libero_spatial_swap_7").exists()
    code, log = run(R, fmr, FakeModel(rot=0.9))  # v044 repeats, the rotated images do not raise the loss
    assert code == 1 and "ERROR the rotated-image check failed" in log and "v044 does not" not in log and not (fmr / "libero_spatial_swap_0").exists()
    assert run(R, fmr, FakeModel())[0] == 0 and (fmr / "libero_spatial_swap_0" / "guided3_p2.5_s1000.json").exists()
    # computed now: the first batches must repeat within this process
    R2, fmr2 = make_round(tmp_path / "x")
    code, log = run(R2, fmr2, FakeModel(jitter=True))
    assert code == 1 and "ERROR v044 does not repeat the losses it has just computed bit for bit in this process / on this GPU" in log
    assert f"no adapter is computed; {fmr2 / 'v044.json'} not written" in log and not (fmr2 / "v044.json").exists()
    assert "v044 does not reproduce its stored losses" not in log and not (fmr2 / "libero_goal_swap_1").exists()


def test_checks_cover_the_last_batches_too(tmp_path):
    """v044's checks: each task's first batch and its last when not full; an adapter's disabled check: the first and
    the last batch of its first retention task. Here libero_goal:7 has two full batches (64 samples), libero_10:5 one
    of 24, the others 32 + 8; v044 is computed in probe.batches and every check recomputes some of those batches."""
    per = {t: 5 for t in union_tasks(retention_tasks(config()))}
    per["libero_goal", 7], per["libero_10", 5] = 8, 3
    R, fmr = make_round(tmp_path, per_task=per)
    probe = load_probe_set(fmr)
    sizes = {t: [len(b) for b in fm_loss.check_batches(probe, [t])] for t in probe.tasks}
    assert sizes.pop(("libero_goal", 7)) == [32] and sizes.pop(("libero_10", 5)) == [24] and all(s == [32, 8] for s in sizes.values())
    model = FakeModel()
    code, log = run(R, fmr, model)
    assert code == 0, log
    every = [tuple(int(r) for r in b) for b in fm_loss.check_batches(probe, probe.tasks)]
    n = len(probe.batches(probe.tasks))
    v044 = [c for c in model.calls if c[0] is None]
    assert [c[4] for c in v044[:n]] == [tuple(int(r) for r in b) for b in probe.batches(probe.tasks)]
    assert [c[4] for c in v044[n:] if not c[2]] == every == [c[4] for c in v044[n:] if c[2]] and len(v044) == n + 2 * len(every)
    assert "v044 repeat check: 22 batches (11 x 32, 1 x 24, 10 x 8; each task's first, and its last when not full) give" in log
    ret = retention_tasks(config())
    for task, tag, _ in list_adapters(R, config())[0]:
        first = probe.batches([t for t in probe.tasks if t in set(ret[task])][:1])
        disabled = [c[4] for c in model.calls if c[0] == f"{task}_{tag}" and c[1]]
        assert disabled == [tuple(int(r) for r in b) for b in [first[0], first[-1]][: min(len(first), 2)]], (task, tag)
    assert "libero_goal_swap_1/guided3_s1000: 184 samples" in log and "disabled, the check batches (1 x 24) gave v044's losses" in log  # libero_10:5 first
    assert log.count("disabled, the check batches (2 x 32) gave v044's losses") == 2  # libero_goal:7 first: its last batch is full, still checked


def test_a_check_on_other_batches_than_the_losses_fails(tmp_path, monkeypatch):
    """FakeModel's losses depend on the batch's composition, as GPU arithmetic may: a check that computes other
    batches than the losses were computed in (here half of each) does not give them again, and the run says so."""
    R, fmr = make_round(tmp_path)
    cut = fm_loss.check_batches
    monkeypatch.setattr(fm_loss, "check_batches", lambda probe, tasks: [b[:16] for b in cut(probe, tasks)])
    code, log = run(R, fmr, FakeModel())
    assert code == 1 and "ERROR v044 does not repeat the losses it has just computed bit for bit" in log and not (fmr / "v044.json").exists()


def test_a_tolerance_only_when_asked():
    a = np.array([0.1, 0.2, 0.3, 0.4])
    assert fm_loss.same(a, a.copy(), 0) and not fm_loss.same(a, a + 1e-12, 0) and not fm_loss.same(a, a[:3], 1e-3)
    assert fm_loss.same(a, a + np.array([1e-3, -1e-3, 1e-3, -1e-3]) * 0.99, 1e-3)  # every sample within, mean 0
    assert not fm_loss.same(a, a + np.array([1.01e-3, 0, 0, 0]), 1e-3)  # one sample beyond
    assert fm_loss.same(a, a + 1.9e-4, 1e-3) and not fm_loss.same(a, a + 2.1e-4, 1e-3)  # every sample within, the mean against tol / 5
    assert not fm_loss.same(a, a * np.nan, 1.0)
    assert fm_loss.diffs(a, a + np.array([3e-4, -1e-4, 0, 0])) == pytest.approx((3e-4, 5e-5))


def test_a_tolerance_is_given_to_every_check(tmp_path):
    R, fmr = make_round(tmp_path)
    assert run(R, fmr, FakeModel(), smoke=True)[0] == 0
    assert run(R, fmr, FakeModel(shift=1e-4))[0] == 1  # bit for bit by default
    code, log = run(R, fmr, FakeModel(shift=5e-4), tol=1e-3)  # every sample within 1e-3, the batch mean 5e-4 > 2e-4
    assert code == 1 and "give v044's stored losses within tol 0.001 per sample and 0.0002 for a batch's mean: FAILED (max |diff| 0.0005" in log
    model = FakeModel(shift=1e-4)  # another GPU's arithmetic, within the rule: v044's checks and every disabled check pass
    code, log = run(R, fmr, model, tol=1e-3)
    assert code == 0 and "within tol 0.001 per sample and 0.0002 for a batch's mean: PASSED (max |diff| 0.0001" in log
    assert log.count("gave v044's losses (max |diff| 0.0001)") == 2 and "adapters: 2 computed, 2 kept" in log
    script = load_script()
    for tol in ("-1", "nan", "inf"):
        with pytest.raises(SystemExit, match="--tol"):
            script.main(["run", "--round", str(tmp_path / "round3"), "--tol", tol])


def test_cuda_out_of_memory_stops_the_run(tmp_path):
    """The first CUDA out-of-memory error ends the run with one line (the GPU is shared: the next adapters would only
    fail as well, taking memory from its other users); the summary follows, the exit code is 1, a later run resumes."""
    R, fmr = make_round(tmp_path)
    # v044: 24 batches, its checks 48; each adapter 2 disabled batches and 10: the 3rd adapter's 5th batch fails
    model = FakeModel(oom={24 + 48 + 2 * 12 + 2 + 5})
    code, log = run(R, fmr, model)
    assert code == 1
    assert ("ERROR CUDA out of memory on GPU 5 during libero_spatial_swap_0/guided3_p2.5_s1000: stopped; 2 done, 2 left; "
            "once the GPU is free, start the job again with the handoff command (run_fm_gpu.sh's header) as run_fm_gpu.sh 5 full") in log
    assert "adapters: 2 computed, 0 kept, 0 failed, 2 left (stopped), of 4 checked" in log and "Traceback" not in log
    assert "1 errors\n  libero_spatial_swap_0/guided3_p2.5_s1000: OutOfMemoryError: CUDA out of memory" in log
    assert not any(c[0] == "libero_spatial_swap_7_retarget3_s2000" for c in model.calls)  # the next adapter is not tried
    assert sorted(p.name for p in (fmr / "libero_goal_swap_1").iterdir()) == ["guided3_rep_s1000.json", "guided3_s1000.json"]
    assert not (fmr / "libero_spatial_swap_0").exists() and not (fmr / "run.lock").exists()
    code, log = run(R, fmr, FakeModel())  # once the GPU is free again: the two that were left
    assert code == 0 and "adapters: 2 computed, 2 kept, 0 failed, of 4 checked" in log
    # in v044's part, shown by the message only or as the cause of another error: the same kind of line
    R2, fmr2 = make_round(tmp_path / "x")
    code, log = run(R2, fmr2, FakeModel(oom={30}, oom_as="message"))  # v044's losses are the first 24 calls, its checks next
    assert code == 1 and (f"ERROR CUDA out of memory on GPU 5 during v044's checks: stopped before any adapter; {fmr2 / 'v044.json'} "
                          "not written; once the GPU is free, start the job again with the handoff command (run_fm_gpu.sh's header) as run_fm_gpu.sh 5 full") in log
    assert "1 errors" in log and "Traceback" not in log and not (fmr2 / "v044.json").exists()
    code, log = run(R2, fmr2, FakeModel(oom={7}, oom_as="cause"))
    assert code == 1 and "ERROR CUDA out of memory on GPU 5 during v044's losses: stopped before any adapter" in log

    def no_memory():
        raise OutOfMemoryError(OOM_MESSAGE)

    code, log = run(R2, fmr2, None, make_model=no_memory)
    assert code == 1 and "ERROR CUDA out of memory on GPU 5 during loading v044: stopped before any adapter" in log
    assert run(R2, fmr2, FakeModel())[0] == 0
    code, log = run(R2, fmr2, FakeModel(oom={3}))  # v044.json kept: its checks
    assert code == 1 and "during v044's checks: stopped before any adapter; once the GPU is free, start the job again with the handoff command (run_fm_gpu.sh's header) as run_fm_gpu.sh 5 full\n" in log
    code, log = run(R2, fmr2, FakeModel(oom={3}), tol=1e-3)  # a run with a tolerance is started again with it
    assert code == 1 and "during v044's checks: stopped before any adapter; once the GPU is free, start the job again with the handoff command (run_fm_gpu.sh's header) as run_fm_gpu.sh 5 full 0.001\n" in log
    assert not fm_loss.is_oom(RuntimeError("cuDNN error: CUDNN_STATUS_EXECUTION_FAILED")) and fm_loss.is_oom(RuntimeError(OOM_MESSAGE))
    with pytest.raises(ValueError, match="not memory"):  # any other error stays what it was
        run(R2, fmr2, None, make_model=lambda: (_ for _ in ()).throw(ValueError("not memory")))


def test_v044_afresh_never_next_to_kept_results(tmp_path):
    """v044 is computed afresh only after the job's GPU tests passed (fresh_ok) and only when FMR holds no adapter
    result a run would keep: those were made against another v044 (moved away alone, say to compute it again on
    another GPU), and a new v044 is never mixed with them. Both stops come before the model is loaded."""
    R, fmr = make_round(tmp_path)
    assert run(R, fmr, FakeModel())[0] == 0
    (fmr / "v044.json").rename(tmp_path / "v044.json")
    before = {p: p.read_bytes() for p in fmr.rglob("*.json")}
    made = []
    with pytest.raises(SystemExit) as stop:
        run(R, fmr, FakeModel(shift=1e-12), made=made)
    assert (f"v044 is to be computed afresh ({fmr / 'v044.json'}: no result yet), but FMR holds 4 adapter results a run would keep "
            "(libero_goal_swap_1/guided3_rep_s1000, libero_goal_swap_1/guided3_s1000, libero_spatial_swap_0/guided3_p2.5_s1000, ...)") in str(stop.value)
    assert "first move v044.json (if any) and every <task>/<tag>.json to a directory outside FMR, keeping their relative paths" in str(stop.value)
    assert made == [] and {p: p.read_bytes() for p in fmr.rglob("*.json")} == before and not (fmr / "run.lock").exists()
    for p in fmr.glob("libero_*/*.json"):  # moved away too: v044 and every adapter again, all in one run
        p.unlink()
    code, log = run(R, fmr, FakeModel(shift=1e-12))
    assert code == 0 and "adapters: 4 computed, 0 kept" in log
    R2, fmr2 = make_round(tmp_path / "x")
    for tol, args in ((0.0, "full"), (1e-3, "full 0.001")):
        with pytest.raises(SystemExit) as stop:
            run(R2, fmr2, FakeModel(), fresh_ok=False, made=made, tol=tol)
        assert (f"{fmr2 / 'v044.json'}: no result yet; v044 would be computed afresh, which a job does only after its GPU tests "
                "passed: move v044.json (if any) to a directory outside FMR, then start the job again with the handoff command "
                f"(run_fm_gpu.sh's header) as run_fm_gpu.sh 5 {args}: it runs them first then") == str(stop.value)
    assert made == [] and not (fmr2 / "v044.json").exists()
    assert run(R2, fmr2, FakeModel())[0] == 0
    assert run(R2, fmr2, FakeModel(), fresh_ok=False)[0] == 0  # v044.json current: nothing afresh, no GPU tests needed


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux /proc lock semantics")
def test_leftovers_of_runs_that_are_gone_are_removed(tmp_path):
    """Under the lock, a run removes what killed runs left: those exact names of the writer's, when /proc/<pid> is
    gone; files of a writer that still runs, other names, directories and probe_set/ stay."""
    R, fmr = make_round(tmp_path)
    assert run(R, fmr, FakeModel(), smoke=True)[0] == 0
    gone, alive, task = "999999999", str(os.getppid()), fmr / "libero_goal_swap_1"
    files = {
        fmr / f".v044.json.tmp.{gone}": True, fmr / f".run.lock.{gone}": True, task / f".guided3_s1000.json.tmp.{gone}": True,
        task / f".retarget3_rep_p2.5_s1000.json.tmp.{gone}": True,
        fmr / f".v044.json.tmp.{alive}": False, task / f".guided3_s1000.json.tmp.{alive}": False,  # their writer still runs
        fmr / f".guided3_s1000.json.tmp.{gone}": False, task / f".run.lock.{gone}": False, task / ".v044.json.tmp.x": False,
        fmr / f".other.tmp.{gone}": False, task / "notes.txt": False, fmr / f"v044.json.tmp.{gone}": False,
        fmr / "probe_set" / f".probe_set.npz.tmp.{gone}": False, fmr / "probe_set" / f".meta.json.tmp.{gone}": False,
        fmr / "probe_set" / f".verify.{gone}.npz": False,
    }
    for p in files:
        p.write_text("x")
    (task / f".dir.json.tmp.{gone}").mkdir()
    code, log = run(R, fmr, FakeModel(), smoke=True)
    assert code == 0 and (task / f".dir.json.tmp.{gone}").is_dir()
    assert {p: p.exists() for p in files} == {p: not removed for p, removed in files.items()}
    names = [str(p.relative_to(fmr)) for p in sorted(p for p, removed in files.items() if removed)]
    assert f"removed 4 files that runs which are gone left behind: {', '.join(names)}" in log
    code, log = run(R, fmr, FakeModel(), smoke=True)
    assert code == 0 and "left behind" not in log
    with RunLock(fmr) as lock:
        assert lock.removed == []


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux /proc lock semantics")
def test_sweep_passes_over_files_gone_by_the_time_it_looks(tmp_path, monkeypatch):
    """What sweep lists can be gone when it looks at it (a run stopped while it waits for the guard removes its own
    .run.lock.<pid>; a task directory moved away by hand): it passes over it, and the run that has the lock goes on."""
    fmr, gone = tmp_path / "fmr", "999999999"
    (fmr / "libero_goal_swap_1").mkdir(parents=True)
    (fmr / "libero_object_swap_0").mkdir()
    vanishing, stays, in_task = fmr / f".run.lock.{gone}", fmr / f".v044.json.tmp.{gone}", fmr / "libero_goal_swap_1" / f".x_s1.json.tmp.{gone}"
    for p in (vanishing, stays, in_task):
        p.write_text("x")
    lstat, iterdir = Path.lstat, Path.iterdir

    def lstat_(self, *a, **k):
        if self == vanishing and self.exists():
            self.unlink()  # its owner removes it right after sweep listed it
        return lstat(self, *a, **k)

    def iterdir_(self):
        if self.name == "libero_object_swap_0":
            raise FileNotFoundError(self)  # moved away after FMR was listed
        return iterdir(self)

    monkeypatch.setattr(Path, "lstat", lstat_)
    monkeypatch.setattr(Path, "iterdir", iterdir_)
    with RunLock(fmr) as lock:
        assert lock.removed == [stays, in_task] and (fmr / "run.lock").read_text() == str(os.getpid())
    assert not any(p.exists() for p in (vanishing, stays, in_task, fmr / "run.lock"))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux /proc lock semantics")
def test_one_run_at_a_time(tmp_path):
    R, fmr = make_round(tmp_path)
    (fmr / "run.lock").write_text(str(os.getpid()))
    with pytest.raises(SystemExit, match="another run"):
        run(R, fmr, FakeModel())
    (fmr / "run.lock").write_text("999999999")  # no such process: taken over
    assert run(R, fmr, FakeModel())[0] == 0 and not (fmr / "run.lock").exists()
    (fmr / "run.lock").write_text("")  # no pid in it: a run that is going, never taken over
    with pytest.raises(SystemExit, match="not a pid"):
        run(R, fmr, FakeModel())
    assert (fmr / "run.lock").read_text() == ""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux /proc lock semantics")
def test_run_lock_appears_with_its_pid_and_never_takes_a_lock_without_one(tmp_path, monkeypatch):
    lock = tmp_path / "run.lock"
    pid = str(os.getpid())
    linked, link = [], os.link

    def spy(src, dst, **kw):  # run.lock is made by hard-linking a file that already holds the pid
        linked.append((Path(src).name, Path(dst).name, Path(src).read_text()))
        return link(src, dst, **kw)

    monkeypatch.setattr(os, "link", spy)
    with RunLock(tmp_path):
        assert lock.read_text() == pid and linked == [(f".run.lock.{pid}", "run.lock", pid)]
        assert sorted(p.name for p in tmp_path.iterdir()) == ["run.lock"]  # the file it was linked from is gone
    assert list(tmp_path.iterdir()) == []
    monkeypatch.undo()
    for content in ("", "\n", "12x", "pid 3", "-5"):  # no pid (an empty file is what a half-made lock looked like)
        lock.write_text(content)
        with pytest.raises(SystemExit, match="not a pid: taken as a run that is going"):
            RunLock(tmp_path).__enter__()
        assert lock.read_text() == content and sorted(p.name for p in tmp_path.iterdir()) == ["run.lock"]
    lock.write_text(str(os.getppid()))  # a process that is running
    with pytest.raises(SystemExit, match=f"another run \\(pid {os.getppid()}\\) is going"):
        RunLock(tmp_path).__enter__()
    assert lock.read_text() == str(os.getppid())
    lock.write_text("999999999")  # above any pid_max: its run is gone, taken over
    with RunLock(tmp_path):
        assert lock.read_text() == pid and sorted(p.name for p in tmp_path.iterdir()) == ["run.lock"]
    assert list(tmp_path.iterdir()) == []
    lock.write_text(str(os.getppid()))  # leaving removes only its own lock
    RunLock(tmp_path).__exit__(None, None, None)
    assert lock.read_text() == str(os.getppid())


LOCKER = """
import sys, time
from pathlib import Path
from aprpt.probes.fm_loss import RunLock
fmr, start, release = Path(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3])
time.sleep(max(0.0, start - time.time()))
try:
    with RunLock(fmr):
        print("got", flush=True)
        while not release.exists():  # hold it until every other run has tried
            time.sleep(0.05)
except SystemExit as e:
    print("refused", e, flush=True)
"""


@pytest.mark.parametrize("stale", [False, True])
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux /proc lock semantics")
def test_runs_that_start_together_get_the_lock_once(tmp_path, stale):
    """Eight processes take FMR/run.lock at the same moment (with no lock, or with one whose run is gone): one gets it."""
    fmr, release = tmp_path / "fmr", tmp_path / "release"
    fmr.mkdir()
    if stale:
        (fmr / "run.lock").write_text("999999999")
    src = str(Path(fm_loss.__file__).resolve().parents[2])  # this checkout's src, as the test imports it
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (src, os.environ.get("PYTHONPATH")) if p)}
    start = time.time() + 3
    procs = [subprocess.Popen([sys.executable, "-c", LOCKER, str(fmr), str(start), str(release)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
             for _ in range(8)]
    deadline = time.time() + 60
    while sum(p.poll() is not None for p in procs) < len(procs) - 1 and time.time() < deadline:
        time.sleep(0.05)
    release.touch()
    outs = [p.communicate(timeout=60) for p in procs]
    assert all(p.returncode == 0 for p in procs), [e for _, e in outs]
    assert sorted(o.split()[0] for o, _ in outs) == ["got"] + ["refused"] * 7, outs
    assert all("another run (pid " in o for o, _ in outs if o.startswith("refused")) and list(fmr.iterdir()) == []


def test_current_losses_wants_the_same_samples(tmp_path):
    R, fmr = make_round(tmp_path)
    run(R, fmr, FakeModel())
    probe = load_probe_set(fmr)
    path = fmr / "v044.json"
    losses, why = current_losses(path, probe, None, "v044", SHA, None, VERS, np.arange(probe.n))
    assert why == "" and len(losses) == probe.n
    assert current_losses(path, probe, None, "v044", SHA, None, {**VERS, "torch": "t2"}, np.arange(probe.n)) == (None, "made with another versions")
    doc = json.loads(path.read_text())
    path.write_text(json.dumps({**doc, "samples": doc["samples"][:-1]}))
    assert current_losses(path, probe, None, "v044", SHA, None, VERS, np.arange(probe.n)) == (None, "other samples")
    path.write_text("{")
    assert current_losses(path, probe, None, "v044", SHA, None, VERS, np.arange(probe.n))[1].startswith("unreadable")


def test_stored_draws_must_be_the_definitions(tmp_path):
    R, fmr = make_round(tmp_path)
    probe = load_probe_set(fmr)
    check_draws(probe.arrays, SAMPLING)
    with pytest.raises(ValueError, match="noise or time"):  # another time sampling than the one the set was drawn with
        check_draws(probe.arrays, TimeSampling(1.5, 1.0, 0.999, 0.002))
    for key, change in (("noise", lambda a: a.__setitem__((7, 0, 0), a[7, 0, 0] + 1)), ("time", lambda a: a.__setitem__(7, a[7] / 2)),
                        ("seed", lambda a: a.__setitem__(7, a[7] + 1))):
        arrays = {k: v.copy() for k, v in probe.arrays.items()}
        change(arrays[key])
        with pytest.raises(ValueError, match=f"sample 7 .*{'stored seed' if key == 'seed' else 'noise or time'}"):
            check_draws(arrays, SAMPLING)
    # the run checks them with the model's time sampling before computing anything, even with a fingerprint that fits
    arrays = {k: v.copy() for k, v in probe.arrays.items()}
    arrays["noise"][7, 0, 0] += 1
    write_probe_set(fmr / "probe_set", arrays, {"tasks": probe.meta["tasks"], "skipped_short_demos": 0}, 6, SHA)
    model = FakeModel()
    with pytest.raises(SystemExit, match="sample 7 .*noise or time"):
        run(R, fmr, model)
    assert model.calls == [] and not (fmr / "v044.json").exists() and not (fmr / "run.lock").exists()
    write_probe_set(fmr / "probe_set", probe.arrays, {"tasks": probe.meta["tasks"], "skipped_short_demos": 0}, 6, SHA)
    with pytest.raises(SystemExit, match="noise or time"):
        run(R, fmr, FakeModel(sampling=TimeSampling(1.5, 1.0, 0.999, 0.002)))
    assert run(R, fmr, FakeModel())[0] == 0


def test_run_wants_one_gpu_given_explicitly(tmp_path, monkeypatch):
    script = load_script()
    for gpu, egl in [(None, None), ("0,1", "0"), ("3", None), ("3", "4"), ("", "")]:
        for k, v in (("CUDA_VISIBLE_DEVICES", gpu), ("MUJOCO_EGL_DEVICE_ID", egl)):
            monkeypatch.delenv(k, raising=False) if v is None else monkeypatch.setenv(k, v)
        with pytest.raises(SystemExit, match="give one idle GPU explicitly"):
            script.main(["run", "--round", str(tmp_path / "round3")])


def test_the_script_pins_the_loss_code(monkeypatch):
    pytest.importorskip("torch")
    from aprpt.learners import pi05_flow

    script = load_script()
    assert script.MODULE_SHA256 == {"aprpt.probes.fm_loss": sha256_file(fm_loss.__file__), "aprpt.learners.pi05_flow": sha256_file(pi05_flow.__file__)}
    script.check_module()
    monkeypatch.setitem(script.MODULE_SHA256, "aprpt.learners.pi05_flow", "0" * 64)
    with pytest.raises(SystemExit, match="pi05_flow"):
        script.check_module()


def lerobot_files():
    pytest.importorskip("lerobot")
    pytest.importorskip("torch")
    if not (V044 / "policy_preprocessor.json").exists() or not (DATASET / "meta" / "info.json").exists():
        pytest.skip("v044's processor or the libero_lerobot dataset is not on this machine")


@pytest.fixture(scope="module")
def preprocessor():
    """v044's preprocessor on the CPU, as Pi05Policy builds it."""
    lerobot_files()
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(V044)
    pre, _ = make_pre_post_processors(cfg, pretrained_path=str(V044), preprocessor_overrides={"device_processor": {"device": "cpu"}})
    return pre


def test_the_script_opens_the_dataset_as_lerobot_train_does():
    """In a fresh interpreter (nothing imported before): the pi05 config type must be registered by the script."""
    lerobot_files()
    code = ("import importlib.util, sys; s = importlib.util.spec_from_file_location('m', sys.argv[1]); m = importlib.util.module_from_spec(s); "
            "s.loader.exec_module(m); meta, ds = m.training_dataset(m.DATASET, m.V044); it = ds[0]; "
            "print(meta.fps, len(ds.delta_timestamps['action']), it['action'].shape[0], it['observation.images.image'].dtype, bool(it['action_is_pad'].any()))")
    out = subprocess.run([sys.executable, "-c", code, str(SCRIPT)], capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split()[-5:] == ["10", "50", "50", "torch.uint8", "False"]


@pytest.fixture(scope="module")
def real_samples():
    """The probe arrays of two real demos (episodes 0 and 900), and the LeRobotDataset that gave them (the script's)."""
    lerobot_files()
    meta, ds = load_script().training_dataset(DATASET, V044)
    eps = []
    for i, label in ((0, ("libero_spatial", 99)), (900, ("libero_goal", 99))):
        e = meta.episodes[i]
        eps.append(Episode(e["episode_index"], *label, e["length"], e["dataset_from_index"], e["tasks"][0]))
    sampling = TimeSampling.of(json.loads((V044 / "config.json").read_text()))
    arrays, _ = build_probe_set(ds, eps, [("libero_spatial", 99), ("libero_goal", 99)], 50, 32, sampling, log=lambda m: None)
    return arrays, ds


def test_probe_batch_is_lerobot_trains_batch(preprocessor, real_samples):
    """lerobot-train: LeRobotDataset items -> default_collate -> uint8 cameras to float32 / 255 -> preprocessor."""
    import torch
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    arrays, ds = real_samples
    rows = np.arange(4, 12)  # frames of both demos in one batch
    items = [ds[int(i)] for i in arrays["index"][rows]]
    batch = torch.utils.data.default_collate(items)
    for key in ds.meta.camera_keys:
        if key in batch and batch[key].dtype == torch.uint8:
            batch[key] = batch[key].to(dtype=torch.float32) / 255.0
    ref = preprocessor(batch)
    got = preprocessor(fm_loss.raw_batch(arrays, rows))
    for key in (*fm_loss.IMAGE_KEYS, fm_loss.STATE_KEY, fm_loss.ACTION_KEY, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK):
        assert got[key].dtype == ref[key].dtype and torch.equal(got[key], ref[key]), key
    assert not bool(ref["action_is_pad"].any())
    rot = fm_loss.raw_batch(arrays, rows, rotate=True)["observation.images.image"]
    assert torch.equal(rot, torch.rot90(got["observation.images.image"], 2, dims=(-2, -1)))


@pytest.fixture(scope="module")
def shallow():
    """A depth-2 random pi0.5 with v044's features (float32, CPU, eval), as tests/test_learners_hook.py builds one."""
    lerobot_files()
    import lerobot.policies.pi05.modeling_pi05 as M
    import torch
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from transformers import PaliGemmaConfig
    from transformers.models.auto import CONFIG_MAPPING

    gemma_config, paligemma_config = M.get_gemma_config, CONFIG_MAPPING["paligemma"]

    def shallow_gemma(variant):
        c = gemma_config(variant)
        c.depth = 2
        return c

    class ShallowPaliGemma(PaliGemmaConfig):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.vision_config.num_hidden_layers = 2

    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 16))
    M.get_gemma_config = shallow_gemma
    CONFIG_MAPPING.register("paligemma", ShallowPaliGemma, exist_ok=True)
    try:
        torch.manual_seed(0)
        cfg = PI05Config(
            input_features={
                "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
                "observation.images.image2": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
                "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
            },
            output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
            dtype="float32", empty_cameras=1, device="cpu",
        )
        policy = M.PI05Policy(cfg)
    finally:
        M.get_gemma_config = gemma_config
        CONFIG_MAPPING.register("paligemma", paligemma_config, exist_ok=True)
    policy.eval()
    yield policy
    torch.set_num_threads(threads)


@contextlib.contextmanager
def stored_draws(policy, arrays, rows):
    """PI05Policy.forward draws the probe's stored noise and time."""
    import torch

    noise = torch.from_numpy(arrays["noise"][rows])
    t = torch.from_numpy(arrays["time"][rows])
    inner = policy.model
    inner.sample_noise = lambda shape, device: noise.to(device)
    inner.sample_time = lambda bsize, device: t.to(device)
    try:
        yield
    finally:
        del inner.sample_noise, inner.sample_time  # back to the class methods


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_probe_loss_is_policy_forward(shallow, preprocessor, real_samples, dtype):
    import torch

    arrays, _ = real_samples
    rows = np.arange(6, 10)
    autocast = lambda: fm_loss.training_autocast(dtype, "cpu")  # noqa: E731
    got = fm_loss.per_sample_losses(shallow, preprocessor, arrays, rows, autocast)
    batch = preprocessor(fm_loss.raw_batch(arrays, rows))
    with stored_draws(shallow, arrays, rows), torch.no_grad(), autocast():
        ref, _ = shallow.forward(batch, reduction="none")
    assert ref.dtype == torch.float32 and np.array_equal(got, ref.double().numpy())
    assert "sample_noise" not in vars(shallow.model)
    rotated = fm_loss.per_sample_losses(shallow, preprocessor, arrays, rows, autocast, rotate=True)
    assert not np.array_equal(rotated, got)


def test_training_autocast_is_accelerates(tmp_path):
    """What lerobot-train's Accelerator(mixed_precision=...) uses, read in a fresh process (accelerate keeps one state)."""
    pytest.importorskip("accelerate")
    import torch

    code = ("import sys; from accelerate import Accelerator; from accelerate.utils import get_mixed_precision_context_manager as cm; "
            "a = Accelerator(cpu=True, mixed_precision=sys.argv[1]); c = cm(a.native_amp, a.autocast_handler); "  # what a.autocast() enters
            "print(type(c).__name__, getattr(c, 'fast_dtype', None), getattr(c, 'device', None))")
    for dtype, mixed in (("bfloat16", "bf16"), ("float32", "no")):
        out = subprocess.run([sys.executable, "-c", code, mixed], capture_output=True, text=True, check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}).stdout.split()
        mine = fm_loss.training_autocast(dtype, "cpu")
        assert out == [type(mine).__name__, str(getattr(mine, "fast_dtype", None)), str(getattr(mine, "device", None))]
    assert fm_loss.training_autocast("bfloat16", "cpu").fast_dtype == torch.bfloat16


def lora_overrides():
    from lerobot.configs.default import PeftConfig

    targets = re.search(r"TARGETS='([^']+)'", (ROOT / "scripts" / "agent" / "train_cfg.sh").read_text()).group(1)
    return dataclasses.asdict(PeftConfig(target_modules=targets, method_type="LORA", r=32, lora_alpha=32))  # = train_lora.sh's


def save_random_adapters(policy, out: Path, seeds=(3, 4)) -> tuple[list[Path], object]:
    """LoRA adapters of round 3's shape with random lora_B, saved as lerobot-train saves them; returns (dirs, base)."""
    import torch

    dirs = []
    for seed in seeds:
        policy.config.pretrained_path = policy.config.pretrained_path or "random-weights"
        pm = policy.wrap_with_peft(peft_cli_overrides=lora_overrides())
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for n, p in pm.named_parameters():
                if "lora_B" in n:
                    p.copy_((torch.randn(p.shape, generator=g) * 0.02).to(p.dtype))
        pm.save_pretrained(str(out / f"adapter{seed}"))
        dirs.append(out / f"adapter{seed}")
        policy = pm.unload()
    return dirs, policy


def probe_around(policy, preprocessor, v044=None):
    model = fm_loss.Pi05Probe.__new__(fm_loss.Pi05Probe)
    model.v044, model.base, model.preprocessor, model.config, model.device, model.peft = v044, policy, preprocessor, policy.config, next(policy.parameters()).device, None
    return model


def test_adapters_go_on_and_off_without_changing_the_base(shallow, preprocessor, real_samples, tmp_path):
    import torch

    arrays, _ = real_samples
    rows = np.arange(0, 3)
    before = {k: v.clone() for k, v in shallow.state_dict().items()}
    (a, b), base = save_random_adapters(shallow, tmp_path)
    model = probe_around(base, preprocessor)
    l0 = model.losses(arrays, rows)
    out = {}
    for name, d in (("a", a), ("b", b), ("a2", a)):
        model.put_on(d, check=False)
        out[name] = model.losses(arrays, rows)
        with model.disabled():
            assert np.array_equal(model.losses(arrays, rows), l0)
        model.take_off()
    assert np.array_equal(out["a"], out["a2"]) and not np.array_equal(out["a"], l0) and not np.array_equal(out["a"], out["b"])
    assert np.array_equal(model.losses(arrays, rows), l0)
    after = model.base.state_dict()
    assert sorted(after) == sorted(before) and all(torch.equal(after[k], before[k]) for k in before)


def test_losses_are_computed_with_no_parameter_requiring_grad(shallow, preprocessor, real_samples, tmp_path):
    """On the real v044 under bf16 autocast, requires_grad alone changed the losses (CPU, by up to 1e-4; the depth-2
    model does not show it): Pi05Probe.losses turns it off for every batch, also after disable_adapter() has turned it
    back on for the LoRA weights."""
    arrays, _ = real_samples
    rows = np.arange(0, 2)
    (a,), base = save_random_adapters(shallow, tmp_path, seeds=(5,))
    model = probe_around(base, preprocessor)
    base.requires_grad_(True)
    l0 = model.losses(arrays, rows)
    assert not any(p.requires_grad for p in base.parameters())
    model.put_on(a, check=False)
    with model.disabled():
        assert np.array_equal(model.losses(arrays, rows), l0)
    assert any(p.requires_grad for n, p in model.peft.named_parameters() if "lora_" in n)  # PEFT's set_adapter
    la = model.losses(arrays, rows)
    assert not any(p.requires_grad for p in model.peft.parameters()) and not np.array_equal(la, l0)
    model.take_off()
    assert np.array_equal(model.losses(arrays, rows), l0)


def test_check_adapter_wants_v044s_processor_and_base(tmp_path):
    lerobot_files()
    import shutil

    from safetensors.numpy import load_file, save_file

    d = tmp_path / "adapter"
    d.mkdir()
    for f in V044.glob("policy_preprocessor*"):
        shutil.copy(f, d)
    (d / "config.json").write_text(json.dumps({**json.loads((V044 / "config.json").read_text()), "use_peft": True, "use_relative_actions": False}))
    (d / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "base_model_name_or_path": str(V044), "r": 32, "lora_alpha": 32, "target_modules": "x"}))
    fm_loss.check_adapter(d, V044)
    assert fm_loss.normalized_features(json.loads((V044 / "config.json").read_text())) == {"observation.state", "action"}
    (stats,) = d.glob("policy_preprocessor_step_*_normalizer_processor.safetensors")
    x = load_file(str(stats))
    # lerobot-train's layout of a camera's count (round 3's adapters): (1, 1, 1) where v044 has (1,); the same value
    cams = [k for k in x if k.startswith("observation.images.") and k.endswith(".count")]
    assert cams and all(x[k].shape == (1,) for k in cams)
    save_file({**x, **{k: x[k].reshape(1, 1, 1) for k in cams}}, str(stats))
    fm_loss.check_adapter(d, V044)
    for changed, why in (({cams[0]: x[cams[0]] + 1}, "a camera's count"), ({"action.std": x["action.std"] * 2}, "a statistic in use"),
                         ({"observation.state.mean": x["observation.state.mean"].reshape(1, -1)}, "the shape of one in use"),
                         ({"action.extra": x["action.std"]}, "one key more")):
        save_file({**x, **changed}, str(stats))
        with pytest.raises(ValueError, match="normalization statistics"):
            fm_loss.check_adapter(d, V044)
    rest = dict(x)
    del rest["action.q99"]
    save_file(rest, str(stats))
    with pytest.raises(ValueError, match="normalization statistics.*action.q99"):
        fm_loss.check_adapter(d, V044)
    for f in V044.glob("policy_preprocessor_step_*_normalizer_processor.safetensors"):
        shutil.copy(f, d)
    (d / "config.json").write_text(json.dumps({**json.loads((V044 / "config.json").read_text()), "chunk_size": 10}))
    with pytest.raises(ValueError, match="chunk_size"):
        fm_loss.check_adapter(d, V044)
    (d / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "base_model_name_or_path": str(tmp_path), "r": 32}))
    with pytest.raises(ValueError, match="trained on"):
        fm_loss.check_adapter(d, V044)


def test_cuda_report_names_the_setup(monkeypatch):
    """The line each GPU process logs once v044 is loaded; here with a stand-in device (no GPU is touched)."""
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    line = fm_loss.cuda_report()
    assert line.startswith(f"CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}, cuBLAS ") and "; no CUDA device; " in line
    for flag in ("cudnn.deterministic", "cudnn.benchmark", "cudnn.allow_tf32", "cuda.matmul.allow_tf32", "float32_matmul_precision"):
        assert f"{flag} " in line, flag
    props = type("Props", (), {"name": "NVIDIA A100-PCIE-40GB", "uuid": "c0ffee", "pci_bus_id": 59, "major": 8, "minor": 0,
                               "multi_processor_count": 108, "total_memory": 40 * 2**30})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: props)
    assert "; device 0 NVIDIA A100-PCIE-40GB, UUID c0ffee, PCI 59, sm_80, 108 SMs, 40.0 GiB; " in fm_loss.cuda_report()
    assert fm_loss.cuda_memory() == "CUDA memory: CUDA was not used"  # nothing initialized CUDA in this process
    assert fm_loss.cublas_version() == "?" or re.fullmatch(r"\d+\.\d+\.\d+", fm_loss.cublas_version())


def test_fm_gpu_tests_run_only_in_the_gpu_job():
    """`CUDA_VISIBLE_DEVICES 1 && pytest tests/` does not load v044 twice more for the probe: its two GPU tests run only with
    APRPT_FM_GPU_TESTS=1, which run_fm_gpu.sh sets for them (its gate wants them to pass, not to be skipped)."""
    for test in (test_gpu_probe_loss_is_policy_forward_on_v044, test_gpu_adapter_swapped_in_process_is_a_fresh_load):
        marks = {m.name: m for m in test.pytestmark}
        assert "gpu" in marks and marks["skipif"].args == (os.environ.get("APRPT_FM_GPU_TESTS") != "1",), test.__name__
        assert "APRPT_FM_GPU_TESTS=1" in marks["skipif"].kwargs["reason"]


# ---------------------------------------------------------------- GPU: v044 itself (run_fm_gpu.sh only)

FM_GPU = pytest.mark.skipif(os.environ.get("APRPT_FM_GPU_TESTS") != "1", reason=(
    "the FM probe's GPU tests load v044 twice (about 5 min, 22-30 GB at once): only scripts/probes/run_fm_gpu.sh runs them "
    "(APRPT_FM_GPU_TESTS=1)"))
TOL = float(os.environ.get("APRPT_FM_TOL", "0"))  # run_fm_gpu.sh's TOL, for the written fallback rule (2) only; 0: bit for bit


def agree(a, b, what):
    d = fm_loss.diffs(a, b)
    assert fm_loss.same(a, b, TOL), f"{what}: not {fm_loss.exactly(TOL)} (max |diff| {d[0]:.3g}, |mean diff| {d[1]:.3g})"


@pytest.fixture(scope="module")
def v044_probe():
    lerobot_files()
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    probe = fm_loss.Pi05Probe(V044)
    print(fm_loss.cuda_report(), flush=True)  # into the job's log (run_fm_gpu.sh runs these tests with -s)
    yield probe
    print(fm_loss.cuda_memory(), flush=True)


@pytest.mark.gpu
@FM_GPU
def test_gpu_probe_loss_is_policy_forward_on_v044(v044_probe, real_samples):
    import torch

    arrays, _ = real_samples
    rows = np.arange(0, 16)
    got = v044_probe.losses(arrays, rows)
    agree(v044_probe.losses(arrays, rows), got, "the probe loss computed again in this process (fallback rule 2 when only this differs)")
    batch = v044_probe.preprocessor(fm_loss.raw_batch(arrays, rows))
    with stored_draws(v044_probe.base, arrays, rows), torch.no_grad(), v044_probe.autocast():
        ref, _ = v044_probe.base.forward(batch, reduction="none")
    agree(got, ref.double().cpu().numpy(), "the probe loss against PI05Policy.forward (rule 3 when the repeat agrees: another code path)")
    assert v044_probe.losses(arrays, rows, rotate=True).mean() > got.mean()  # the run's own check uses 22 batches


FRESH = """
import sys, numpy as np
from pathlib import Path
from aprpt.probes import fm_loss
arrays = dict(np.load(sys.argv[1], allow_pickle=False))
model = fm_loss.Pi05Probe(Path(sys.argv[2]))
print("fresh process:", fm_loss.cuda_report(), flush=True)
out = {"v044": model.losses(arrays, np.arange(len(arrays["time"])))}
model.put_on(Path(sys.argv[3]), check=False)
out["adapter"] = model.losses(arrays, np.arange(len(arrays["time"])))
np.savez(sys.argv[4], **out)
print("fresh process:", fm_loss.cuda_memory(), flush=True)
"""


@pytest.mark.gpu
@FM_GPU
def test_gpu_adapter_swapped_in_process_is_a_fresh_load(v044_probe, real_samples, tmp_path):
    arrays, _ = real_samples
    rows = np.arange(len(arrays["time"]))  # both demos, one batch of 16
    l0 = v044_probe.losses(arrays, rows)
    (a, b), v044_probe.base = save_random_adapters(v044_probe.base, tmp_path)
    got = {}
    for name, d in (("a", a), ("b", b)):
        v044_probe.put_on(d, check=False)
        got[name] = v044_probe.losses(arrays, rows)
        with v044_probe.disabled():
            agree(v044_probe.losses(arrays, rows), l0, f"adapter {name} disabled against v044, in this process")
        v044_probe.take_off()
    assert not np.array_equal(got["b"], l0)
    sub = {k: v[rows] for k, v in arrays.items()}
    np.savez(tmp_path / "rows.npz", **sub)
    subprocess.run([sys.executable, "-c", FRESH, str(tmp_path / "rows.npz"), str(V044), str(b), str(tmp_path / "fresh.npz")], check=True)
    fresh = np.load(tmp_path / "fresh.npz")
    agree(fresh["v044"], l0, "v044 in a fresh process against this one (across processes)")
    agree(fresh["adapter"], got["b"], "adapter b loaded in a fresh process against put on here after another (across processes)")
