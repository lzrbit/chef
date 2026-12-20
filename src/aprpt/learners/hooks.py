"""Hook protocols shared by every learner that is not plain LoRA SFT, and the registry that builds learners by name.

A learner is a HookLearner: per-sample weighters, extra loss terms and an optional text conditioner, all applied in
one training step (learners/lerobot_hook.py replaces lerobot-train's update_policy with it). The step runs the
forward with pi05_flow, hands the hooks a StepContext and assembles

    loss = sft_coef * sum_b w_b l_b / Z + sum_j T_j,   Z = B ("batch") or sum_b w_b + 1e-6 ("sum_w", lerobot-train's rule)

with w_b the product of the weighters (detached), l_b the per-sample flow-matching loss on the 7 real action dims,
and T_j the extra terms, coefficients included. Without weighters the first part is computed exactly as
PI05Policy.forward computes its loss, so learner "sft" is lerobot-train's loss bit for bit.

- SampleWeighter: (B,) weights >= 0 from the step's context: the current per-sample losses (ConSFT), or per-frame
  columns of a sidecar parquet keyed by the dataset's global frame index, e.g. advantage weights written by
  rewards/ (ColumnWeight). "batch" keeps ConSFT's down-scaling; "sum_w" divides by the weight sum, as lerobot-train
  does for RA-BC, so all-ones weights give the plain loss (to within the 1e-6).
- LossTerm: a scalar added to the loss. needs_reference asks for a reference pass of the same model with the LoRA
  adapter disabled (PEFT disable_adapter: v044 itself, since dropout is 0 and nothing is merged) on the same
  observation, noise and time, run under no_grad before the training forward.
- Conditioner: for learners that train on changed instructions (RECAP's "Advantage: positive"). The training text
  is the dataset's per-frame task string, exported with the data, because lerobot-train tokenises the batch before
  update_policy runs. The conditioner states how the evaluator must prompt the adapter; lerobot_hook writes that
  into the adapter's manifest aprpt_adapter.json under "inference" ({} means plain pi05).

Registry: kind "learner_hook" of aprpt.core.registry, with its module convention, so "cl.consft" is defined in
aprpt.learners.cl.consft and imported on first use (offline-RL learners go in aprpt.learners.offline_rl.<name>):

    @register_learner("cl.consft")
    def consft(**cfg) -> HookLearner: ...
    learner = build_learner("cl.consft", {"tau0": 1.0})

Defined here: "sft" (no hooks) and "lerobot" (LeRobot's own update_policy left in place, only the step log and the
manifest added: the parity reference for "sft").
"""

from __future__ import annotations

import hashlib
import importlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import torch
from torch import Tensor

from aprpt.core.registry import available, build, register
from aprpt.learners.pi05_flow import FlowOutputs

KIND = "learner_hook"
SUM_W_EPS = 1e-6  # lerobot_train.update_policy's epsilon in sum(w * l) / (sum(w) + eps)
Stats = dict[str, "Tensor | float"]


@dataclass
class StepContext:
    step: int  # updates done before this one (0 at the first)
    total_steps: int  # the run's --steps
    batch: dict[str, Any]  # after the policy preprocessor: tokenised, normalized; "index" is the global frame index
    out: FlowOutputs  # the training forward, with grad
    meta: dict[str, Tensor] = field(default_factory=dict)  # sidecar columns at batch["index"]
    policy: Any = None  # the PI05Policy
    peft: Any = None  # the PeftModel around it (None without PEFT)


@runtime_checkable
class SampleWeighter(Protocol):
    name: str
    normalize: Literal["batch", "sum_w"]

    def __call__(self, ctx: StepContext) -> tuple[Tensor, Stats]: ...  # (B,) weights >= 0, and scalars to log


@runtime_checkable
class LossTerm(Protocol):
    name: str
    needs_reference: bool

    def __call__(self, ctx: StepContext, ref: FlowOutputs | None) -> tuple[Tensor, Stats]: ...  # scalar, scalars to log


@runtime_checkable
class Conditioner(Protocol):
    name: str

    def inference(self) -> dict[str, Any]: ...  # e.g. {"policy": "pi05_cond", "prompt_suffix": "\nAdvantage: positive", "cfg_beta": 1.0}


@dataclass(frozen=True)
class HookLearner:
    name: str
    cfg: Mapping[str, Any] = field(default_factory=dict)  # resolved config (defaults filled in), for the manifest
    weighters: tuple[SampleWeighter, ...] = ()
    terms: tuple[LossTerm, ...] = ()
    conditioner: Conditioner | None = None
    sft_coef: float = 1.0
    native: bool = False  # keep LeRobot's own update_policy ("lerobot")

    def __post_init__(self) -> None:
        if self.native and (self.weighters or self.terms or self.sft_coef != 1.0):
            raise ValueError(f"learner {self.name}: a native learner has no hooks")
        if len({w.normalize for w in self.weighters}) > 1:
            raise ValueError(f"learner {self.name}: weighters must share one normalize, got {[w.normalize for w in self.weighters]}")
        if any(w.normalize not in ("batch", "sum_w") for w in self.weighters):
            raise ValueError(f"learner {self.name}: normalize is 'batch' or 'sum_w'")

    @property
    def needs_reference(self) -> bool:
        return any(t.needs_reference for t in self.terms)

    @property
    def plain(self) -> bool:
        return not (self.weighters or self.terms) and self.sft_coef == 1.0

    def loss(self, ctx: StepContext, ref: FlowOutputs | None = None) -> tuple[Tensor, Stats]:
        out, stats = ctx.out, {}
        if not self.weighters:
            sft = out.loss  # PI05Policy.forward's loss, bit for bit
        else:
            w = None
            for weighter in self.weighters:
                wi, s = weighter(ctx)
                stats.update(s)
                w = wi if w is None else w * wi
            w = w.detach().to(out.per_elem.device, torch.float32)
            if w.shape != out.per_sample.shape:
                raise ValueError(f"learner {self.name}: weights of shape {tuple(w.shape)} for a batch of {len(out.per_sample)}")
            if self.weighters[0].normalize == "batch":
                sft = (w[:, None, None] * out.per_elem).mean()  # (1/B) sum_b w_b l_b; == out.loss when w == 1
            else:
                sft = (out.per_sample * w).sum() / (w.sum() + SUM_W_EPS)
        loss = sft if self.sft_coef == 1.0 else self.sft_coef * sft
        for term in self.terms:
            value, s = term(ctx, ref)
            stats.update(s)
            loss = loss + value
        if not self.plain:
            stats["loss_sft"] = out.loss.detach()  # the unweighted loss, comparable with SFT runs
        return loss, stats

    def inference(self) -> dict[str, Any]:
        return dict(self.conditioner.inference()) if self.conditioner is not None else {}


@dataclass(frozen=True)
class FixedInference:
    """A Conditioner whose inference setting is fixed, e.g. FixedInference("recap", {"policy": "pi05_cond",
    "prompt_suffix": "\\nAdvantage: positive", "cfg_beta": 1.0}) for a dataset exported with tagged positives."""

    name: str
    setting: Mapping[str, Any]

    def inference(self) -> dict[str, Any]:
        return dict(self.setting)


@dataclass(frozen=True)
class ColumnWeight:
    """Weights from one sidecar column (e.g. AWR's exp(A / beta) or 1 - V-hat from rewards/), normalized as
    lerobot-train normalizes RA-BC weights ("sum_w") unless normalize="batch"."""

    column: str
    normalize: Literal["batch", "sum_w"] = "sum_w"
    name: str = "column"

    def __call__(self, ctx: StepContext) -> tuple[Tensor, Stats]:
        if self.column not in ctx.meta:
            raise KeyError(f"sidecar column '{self.column}' missing (have {sorted(ctx.meta)}); set APRPT_LEARNER's sidecar")
        w = ctx.meta[self.column].to(ctx.out.per_elem.device, torch.float32)
        if not bool(torch.isfinite(w).all()) or bool((w < 0).any()):
            raise ValueError(f"sidecar column '{self.column}': weights must be finite and >= 0")
        return w, {f"w_{self.column}_mean": w.mean()}


class Sidecar:
    """Per-frame columns keyed by the dataset's global frame index (an "index" column, as in LeRobot's RA-BC parquet
    and the data contract's meta/aprpt_frames.parquet), looked up for each batch by batch["index"]. Numeric and
    boolean columns only."""

    def __init__(self, path: str | Path):
        import pyarrow as pa
        import pyarrow.parquet as pq

        self.path = str(path)
        table = pq.read_table(self.path)
        if "index" not in table.column_names:
            raise ValueError(f"{self.path}: no 'index' column")
        index = np.asarray(table.column("index").to_numpy(), dtype=np.int64)
        order = np.argsort(index, kind="stable")
        self._index = index[order]
        if len(np.unique(self._index)) != len(self._index):
            raise ValueError(f"{self.path}: duplicate frame indices")
        self.columns: dict[str, Tensor] = {}
        for name in table.column_names:
            kind = table.schema.field(name).type
            if name != "index" and (pa.types.is_integer(kind) or pa.types.is_floating(kind) or pa.types.is_boolean(kind)):
                self.columns[name] = torch.from_numpy(np.ascontiguousarray(table.column(name).to_numpy(zero_copy_only=False)[order]))

    def gather(self, index: Tensor) -> dict[str, Tensor]:
        idx = index.detach().cpu().numpy().astype(np.int64).reshape(-1)
        pos = np.searchsorted(self._index, idx)
        found = (pos < len(self._index)) & (self._index[np.minimum(pos, len(self._index) - 1)] == idx)
        if not found.all():
            raise KeyError(f"{self.path}: no row for frame indices {idx[~found][:5].tolist()}")
        rows = torch.from_numpy(pos)
        return {name: col[rows].to(index.device) for name, col in self.columns.items()}

    def sha256(self) -> str:
        return hashlib.sha256(Path(self.path).read_bytes()).hexdigest()


def scalars(stats: Stats) -> dict[str, float]:
    """Logged values as Python floats, with one device sync for all tensors."""
    out = {k: float(v) for k, v in stats.items() if not isinstance(v, Tensor)}
    tensors = {k: v for k, v in stats.items() if isinstance(v, Tensor)}
    if tensors:
        first = next(iter(tensors.values()))
        values = torch.stack([t.detach().float().reshape(()).to(first.device) for t in tensors.values()]).tolist()
        out.update(zip(tensors, values, strict=True))
    return out


def register_learner(name: str):
    return register(KIND, name)


def build_learner(name: str, cfg: Mapping[str, Any] | None = None) -> HookLearner:
    """The learner registered as `name`, built with cfg (unknown keys raise TypeError)."""
    if name not in available(KIND):
        module = f"aprpt.learners.{name}"
        try:
            importlib.import_module(module)
        except ModuleNotFoundError as e:
            if e.name != module and not module.startswith(f"{e.name}."):  # a dependency of the module is missing
                raise
    learner = build(KIND, name, **dict(cfg or {}))
    if not isinstance(learner, HookLearner):
        raise TypeError(f"learner_hook '{name}' built {type(learner).__name__}, not a HookLearner")
    return learner


@register_learner("sft")
def sft() -> HookLearner:
    """Plain LoRA SFT through the hook: lerobot-train's loss, bit for bit."""
    return HookLearner("sft")


@register_learner("lerobot")
def lerobot() -> HookLearner:
    """LeRobot's own update_policy, unchanged (the reference that "sft" is tested against)."""
    return HookLearner("lerobot", native=True)
