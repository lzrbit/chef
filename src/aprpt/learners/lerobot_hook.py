"""lerobot-train with a learner's hooks: replaces lerobot.scripts.lerobot_train.update_policy, then calls its main().

    APRPT_LEARNER='{"learner": "cl.consft", "cfg": {"tau0": 1.0}}' python -m aprpt.learners.lerobot_hook <lerobot-train flags>

scripts/agent/train_cfg.sh runs this with train_lora.sh's flags. APRPT_LEARNER is JSON, because draccus
rejects flags it does not know: {"learner": <name registered in learners/hooks.py>, "cfg": {...}, "sidecar":
<parquet with an "index" column>, "program": <the repair program whose data the dataset holds>}, all but "learner"
optional; a program must be the dataset's pilot_summary.json arm. Three module globals of lerobot_train are replaced
before main() runs (train() looks them up when it calls them):
- update_policy: the learner's step (below);
- make_optimizer_and_scheduler: unchanged, but keeps the parsed config (total steps for schedules like ConSFT's,
  the output dir for the step log) and describes the dataset before the first step;
- save_checkpoint: unchanged, then writes aprpt_adapter.json (the adapter manifest of core.interfaces.PlanEvaluator)
  into the saved pretrained_model dir: learner and its resolved config, program, inference setting, data root and
  fingerprint (data.pilot_io.dataset_ref's), steps, seed, measured step cost.
Dataset, sampler, processors (v044's statistics), PEFT wrap, AdamW, cosine schedule and checkpoint format stay
lerobot-train's, so screen.py and CkptRef load these adapters as they load train_lora.sh's.

The step is LeRobot 0.6.1's update_policy (copied; its source hash is checked first) with the loss replaced:
    noise, then time (PI05Policy.forward's draws) -> [reference pass: no_grad, adapter disabled, same draws]
    -> training forward (v captured, hook removed) -> learner.loss -> backward, clip, AdamW, scheduler (as LeRobot)
Learner "sft" gives lerobot-train's loss bit for bit; "lerobot" keeps LeRobot's own update_policy. On the A100 (bf16,
2026-11-02) 20 steps of either gave train_lora.sh's adapter bit for bit, with the same loss and grad norm at every
step (train_lora.sh is itself bitwise reproducible there). Every step appends a line to <output_dir>/aprpt_steps.jsonl
(step, loss, grad_norm, lr, update_s, gpu_mem_gb and the learner's scalars); lerobot-train's own log shows the same
scalars, averaged, every log_freq steps. Single process only.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from aprpt.data.pilot_io import dataset_ref
from aprpt.learners.hooks import HookLearner, Sidecar, StepContext, build_learner, scalars
from aprpt.learners.pi05_flow import PI05_SOURCES, check_sources, flow_batch, flow_forward

TRAIN_SOURCES = {("lerobot.scripts.lerobot_train", "update_policy"): "12f89f45ea0d0c1f"}  # LeRobot 0.6.1
MANIFEST = "aprpt_adapter.json"  # the adapter manifest every evaluator reads (core.interfaces.PlanEvaluator)
STEP_LOG = "aprpt_steps.jsonl"
SCHEMA = "aprpt.adapter/1"
SPEC_KEYS = {"learner", "cfg", "sidecar", "program"}


@dataclass
class RunState:
    """What the replaced functions share during one lerobot-train run."""

    learner: HookLearner
    sidecar: Sidecar | None = None
    program: str | None = None  # the repair program whose data the run trains on (APRPT_LEARNER's "program")
    cfg: Any = None  # lerobot-train's TrainPipelineConfig
    data: dict[str, Any] | None = None  # dataset_info of cfg.dataset, taken before the first step
    step: int = 0  # updates done
    rows: list[dict[str, float]] = field(default_factory=list)  # the step log, for the manifest's summary
    _log: Any = None

    @property
    def total_steps(self) -> int:
        if self.cfg is None:
            raise RuntimeError("lerobot-train's config was not captured (make_optimizer_and_scheduler not patched?)")
        return int(self.cfg.steps)

    def log(self, row: dict[str, float]) -> None:
        if self._log is None:
            out = Path(self.cfg.output_dir)
            out.mkdir(parents=True, exist_ok=True)
            self._log = open(out / STEP_LOG, "a")
        self._log.write(json.dumps(row) + "\n")
        self._log.flush()
        self.rows.append(row)

    def summary(self) -> dict[str, Any]:
        """Cost and first / last values of the step log (step 1 includes cuDNN autotuning, so the median skips it)."""
        if not self.rows:
            return {}
        times = [r["update_s"] for r in self.rows[1:]] or [self.rows[0]["update_s"]]
        mem = [r["gpu_mem_gb"] for r in self.rows if "gpu_mem_gb" in r]
        return {
            "steps_logged": len(self.rows),
            "update_s_median": statistics.median(times),
            "gpu_mem_gb_max": max(mem) if mem else None,
            "first": self.rows[0],
            "last": self.rows[-1],
        }


def learner_from_env(environ: dict[str, str] | None = None) -> tuple[HookLearner, Sidecar | None, str | None]:
    """(learner, sidecar, program) from APRPT_LEARNER."""
    raw = (os.environ if environ is None else environ).get("APRPT_LEARNER")
    if not raw:
        raise SystemExit('APRPT_LEARNER is not set, e.g. APRPT_LEARNER=\'{"learner": "sft"}\'')
    spec = json.loads(raw)
    if not isinstance(spec, dict) or "learner" not in spec or set(spec) - SPEC_KEYS:
        raise SystemExit(f"APRPT_LEARNER must be a JSON object with keys {sorted(SPEC_KEYS)} ('learner' required): {raw}")
    program = spec.get("program")
    if program is not None and (not isinstance(program, str) or not program):
        raise SystemExit(f"APRPT_LEARNER's program must be a program name, e.g. \"guided3\": {raw}")
    learner = build_learner(spec["learner"], spec.get("cfg") or {})
    sidecar = Sidecar(spec["sidecar"]) if spec.get("sidecar") else None
    return learner, sidecar, program


def make_update_policy(state: RunState, original: Callable[..., Any]) -> Callable[..., Any]:
    """lerobot_train.update_policy for state.learner (same signature and return value)."""
    from lerobot.utils.utils import has_method
    from peft import PeftModel

    learner = state.learner

    def update_policy(train_metrics, policy, batch, optimizer, grad_clip_norm, accelerator, lr_scheduler=None, lock=None, sample_weighter=None):
        if accelerator.num_processes != 1:
            raise RuntimeError("aprpt.learners.lerobot_hook supports single-process training only")
        if learner.native:
            result = original(train_metrics, policy, batch, optimizer, grad_clip_norm, accelerator, lr_scheduler=lr_scheduler, lock=lock, sample_weighter=sample_weighter)
            _log_step(state, train_metrics, {})
            return result
        if sample_weighter is not None:
            raise ValueError("--sample_weighting with a hook learner: use a sidecar weighter (hooks.ColumnWeight), or learner 'lerobot'")

        # from here to the end: LeRobot 0.6.1's update_policy, with policy.forward(batch) replaced by the learner's loss
        start_time = time.perf_counter()
        policy.train()

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        peft = accelerator.unwrap_model(policy, keep_fp32_wrapper=True)
        pol = peft.base_model.model if isinstance(peft, PeftModel) else peft
        with accelerator.autocast():
            fb = flow_batch(pol, batch)  # noise, then time: PI05Policy.forward's draws
            ref = None
            if learner.needs_reference:
                if not isinstance(peft, PeftModel):
                    raise ValueError(f"learner {learner.name} needs a reference pass with the LoRA adapter disabled (train with --peft)")
                with torch.no_grad(), peft.disable_adapter():  # before the training forward: its backward recomputes checkpointed layers with the adapter on
                    ref = flow_forward(pol, fb)
            out = flow_forward(pol, fb)
            meta = state.sidecar.gather(batch["index"]) if state.sidecar is not None else {}
            ctx = StepContext(state.step, state.total_steps, batch, out, meta, pol, peft if isinstance(peft, PeftModel) else None)
            loss, stats = learner.loss(ctx, ref)

        accelerator.backward(loss)

        if grad_clip_norm > 0:
            grad_norm = accelerator.clip_grad_norm_(policy.parameters(), grad_clip_norm)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), float("inf"), error_if_nonfinite=False)

        with lock if lock is not None else nullcontext():
            optimizer.step()

        optimizer.zero_grad()

        if lr_scheduler is not None:
            lr_scheduler.step()

        if has_method(accelerator.unwrap_model(policy, keep_fp32_wrapper=True), "update"):
            accelerator.unwrap_model(policy, keep_fp32_wrapper=True).update()

        train_metrics.loss = loss.item()
        train_metrics.grad_norm = grad_norm.item()
        train_metrics.lr = optimizer.param_groups[0]["lr"]
        train_metrics.update_s = time.perf_counter() - start_time
        if torch.cuda.is_available():
            train_metrics.gpu_mem_gb = torch.cuda.max_memory_allocated() / (1024**3)
        values = scalars(stats)
        if values:
            train_metrics.update_metrics(values)
        _log_step(state, train_metrics, values)
        return train_metrics, values

    return update_policy


def _log_step(state: RunState, train_metrics: Any, values: dict[str, float]) -> None:
    state.step += 1
    row = {"step": state.step}
    for name in ("loss", "grad_norm", "lr", "update_s", "gpu_mem_gb"):
        if name in train_metrics.metrics:
            row[name] = float(train_metrics.metrics[name].val)
    state.log({**row, **values})


def make_save_checkpoint(state: RunState, original: Callable[..., Any]) -> Callable[..., Any]:
    def save_checkpoint(checkpoint_dir, step, cfg, *args, **kwargs):
        from lerobot.utils.constants import PRETRAINED_MODEL_DIR

        original(checkpoint_dir, step, cfg, *args, **kwargs)
        write_manifest(Path(checkpoint_dir) / PRETRAINED_MODEL_DIR, state, cfg, step)

    return save_checkpoint


def make_capture_config(state: RunState, original: Callable[..., Any]) -> Callable[..., Any]:
    def make_optimizer_and_scheduler(cfg, policy):
        if getattr(cfg, "resume", False):
            raise NotImplementedError("resuming a hook learner would restart its step counter")
        state.cfg = cfg
        state.data = dataset_info(cfg.dataset.root, cfg.dataset.repo_id)  # before the first step, not after the run
        arm = (state.data.get("summary") or {}).get("arm")
        if state.program is not None and arm is not None and arm != state.program:
            raise ValueError(f"APRPT_LEARNER names the program {state.program}, the dataset {cfg.dataset.root} holds arm {arm}")
        return original(cfg, policy)

    return make_optimizer_and_scheduler


def install(lerobot_train: Any, state: RunState) -> dict[str, Callable[..., Any]]:
    """Patch lerobot_train's module globals for this run; returns the originals (see uninstall)."""
    check_sources({**PI05_SOURCES, **TRAIN_SOURCES})  # before patching: update_policy must be LeRobot's own
    originals = {name: getattr(lerobot_train, name) for name in ("update_policy", "make_optimizer_and_scheduler", "save_checkpoint")}
    lerobot_train.update_policy = make_update_policy(state, originals["update_policy"])
    lerobot_train.make_optimizer_and_scheduler = make_capture_config(state, originals["make_optimizer_and_scheduler"])
    lerobot_train.save_checkpoint = make_save_checkpoint(state, originals["save_checkpoint"])
    return originals


def uninstall(lerobot_train: Any, originals: dict[str, Callable[..., Any]]) -> None:
    for name, fn in originals.items():
        setattr(lerobot_train, name, fn)


def dataset_info(root: str | Path | None, repo_id: str | None) -> dict[str, Any]:
    """Where the training data came from: root, data.pilot_io.dataset_ref's fingerprint and counts (the one dataset
    fingerprint of the code base: DatasetRef.fingerprint), and the pilot summary's provenance fields when
    build_dataset.py made it."""
    info: dict[str, Any] = {"root": str(root) if root else None, "repo_id": repo_id}
    if not root or not Path(root).is_dir():
        return info
    ref = dataset_ref(root)
    info.update(fingerprint=ref.fingerprint, frames=ref.frames, episodes=ref.episodes, pool_frames=ref.pool_frames, columns=list(ref.columns))
    if (Path(root) / "pilot_summary.json").exists():
        s = json.loads((Path(root) / "pilot_summary.json").read_text())
        info["summary"] = {k: s[k] for k in ("arm", "instruction", "frames", "replay_frames", "episodes", "layouts", "stats_from") if k in s}
    return info


def write_manifest(pretrained_dir: Path, state: RunState, cfg: Any, step: int) -> Path:
    """<adapter>/aprpt_adapter.json; an evaluator applies "inference" ({}: plain pi05)."""
    import lerobot
    import peft

    from aprpt.core.ledger import code_version

    manifest = {
        "schema": SCHEMA,
        "learner": state.learner.name,
        "learner_cfg": dict(state.learner.cfg),
        "program": state.program,
        "inference": state.learner.inference(),
        "step": int(step),
        "steps": int(cfg.steps),
        "seed": cfg.seed,
        "batch_size": cfg.batch_size,
        "base": str(cfg.policy.pretrained_path) if cfg.policy is not None else None,
        "data": state.data if state.data is not None else dataset_info(cfg.dataset.root, cfg.dataset.repo_id),
        "sidecar": {"path": state.sidecar.path, "sha256": state.sidecar.sha256()} if state.sidecar is not None else None,
        "train": state.summary(),
        "code_version": code_version(),
        "versions": {"lerobot": lerobot.__version__, "peft": peft.__version__, "torch": torch.__version__},
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    path = Path(pretrained_dir) / MANIFEST
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=1, default=str) + "\n")
    tmp.replace(path)
    return path


def main() -> None:
    learner, sidecar, program = learner_from_env()  # fails before lerobot-train loads 7.5 GB of weights
    from lerobot.scripts import lerobot_train

    install(lerobot_train, RunState(learner, sidecar, program))
    lerobot_train.main()


if __name__ == "__main__":
    main()
