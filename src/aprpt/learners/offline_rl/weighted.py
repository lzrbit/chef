"""offline_rl.weighted: masked flow matching weighted by the PRODUCT of sidecar columns (implement-stage/agent/AGENT_DESIGN.md 4).

    L = mean_b( prod_c w_{c,b} * l_b ),   l_b = masked.MaskedFlow's per-sample loss over the unpadded steps

The columns are whatever the agent's tools wrote into the dataset's sidecar(s): an advantage weight (iql_weight, already
normalized by its training-set mean), RA-BC's rabc_weight, a 0/1 clean_weight from a filter rule (data cleaning without
re-exporting: a frame with weight 0 contributes nothing, the step count stays the same), or any product of them.
Every column must be finite and >= 0 (NaN is an error unless nan_weight says what to use, as offline_rl.awfm does).
No per-batch normalization: the overall scale is whatever the columns carry (an all-ones product is plain masked SFT).
Logged per step: w_mean, w_max, w_ess (Kish share), w_zero (share of samples with weight 0).

offline_rl.iql is this learner with columns=["iql_weight"] (kept as its own name for the IQL arm's manifests).

    APRPT_LEARNER='{"learner": "offline_rl.weighted", "cfg": {"columns": ["iql_weight", "clean_weight"]},
                    "sidecar": ".../meta/aprpt_frames.agent_r1.parquet"}' bash scripts/agent/train_cfg.sh ...
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
from torch import Tensor

from aprpt.learners.hooks import HookLearner, Stats, StepContext, register_learner
from aprpt.learners.offline_rl.masked import check_column, check_program, kish_share, masked_per_sample


@dataclass(frozen=True)
class WeightedConfig:
    columns: tuple[str, ...] = ("iql_weight",)
    nan_weight: float | None = None  # None: a NaN in any column is an error
    program: str | None = None  # recorded in the manifest's learner_cfg only

    def __post_init__(self) -> None:
        cols = tuple(self.columns) if not isinstance(self.columns, str) else (self.columns,)
        object.__setattr__(self, "columns", cols)
        if not cols or len(set(cols)) != len(cols):
            raise ValueError(f"columns must be a non-empty list of distinct sidecar columns: {cols}")
        for c in cols:
            check_column(c)
        if self.nan_weight is not None and not (math.isfinite(self.nan_weight) and self.nan_weight >= 0):
            raise ValueError(f"nan_weight must be finite and >= 0: {self.nan_weight}")
        check_program(self.program)


@dataclass(frozen=True)
class ProductWeightedFlow:
    cfg: WeightedConfig
    name: str = "weighted_flow"
    needs_reference: bool = False

    def __call__(self, ctx: StepContext, ref=None) -> tuple[Tensor, Stats]:
        l, valid = masked_per_sample(ctx)
        w = torch.ones_like(l)
        n_nan = 0
        for c in self.cfg.columns:
            if c not in ctx.meta:
                raise KeyError(f"sidecar column '{c}' missing (have {sorted(ctx.meta)}); set APRPT_LEARNER's sidecar")
            col = ctx.meta[c].to(l.device, torch.float32)
            if col.shape != l.shape:
                raise ValueError(f"column '{c}' has shape {tuple(col.shape)} for a batch of {len(l)}")
            nan = torch.isnan(col)
            if bool(nan.any()):
                if self.cfg.nan_weight is None:
                    raise ValueError(f"sidecar column '{c}': {int(nan.sum())} NaN weights; set nan_weight")
                n_nan += int(nan.sum())
                col = torch.where(nan, torch.full_like(col, self.cfg.nan_weight), col)
            if not bool(torch.isfinite(col).all()) or bool((col < 0).any()):
                raise ValueError(f"sidecar column '{c}': weights must be finite and >= 0")
            w = w * col
        w = w.detach()
        stats: Stats = {"masked_loss": l.detach().mean(), "pad_share": 1.0 - float(valid.detach().mean()),
                        "w_mean": w.mean(), "w_max": w.max(), "w_ess": kish_share(w), "w_zero": float((w == 0).float().mean()),
                        "w_nan_filled": float(n_nan)}  # fmt: skip
        return (w * l).mean(), stats


@register_learner("offline_rl.weighted")
def weighted(**cfg) -> HookLearner:
    c = WeightedConfig(**cfg)
    return HookLearner("offline_rl.weighted", {**asdict(c), "columns": list(c.columns)}, terms=(ProductWeightedFlow(c),), sft_coef=0.0)
