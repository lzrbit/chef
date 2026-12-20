"""cl.combo: the merged learner (11-19 integration, CHEF): data-side weights and
anti-forgetting terms in one step, all on the masked flow loss.

    J = [ mean_b( w_col,b * w_consft,b * l_b ) + lam * A ] / (1 + lam)

- l_b: offline_rl.masked's per-sample flow loss over the unpadded action steps (pi0.5's own loss averages the padded
  steps too; every arm of the merged experiment uses the masked loss, so arms differ only in what they choose).
- w_col: the product of sidecar columns (offline_rl.weighted's rule: finite, >= 0; NaN only with nan_weight), e.g. a
  0/1 filter column or an advantage weight; columns=() means 1. No per-batch renormalization.
- w_consft: ConSFT's exp(-kappa l_b / tau(s)) (cl.consft's schedule), computed on the detached masked l_b; tau0=None
  turns it off.
- A: the KL-anchor velocity proxy of cl.kl_anchor, (v_theta - v_0)^2 over the 7 action dims, averaged over the
  unpadded steps only (the same mask as l_b); lam=0 turns it off and skips the reference pass.
- RETAIN (lora_B x alpha) stays a post-hoc step (cl.retain / scale_adapter.py); it does not enter training.

With columns=(), tau0=None, lam=0 this is offline_rl.masked_sft (plain masked SFT).

    APRPT_LEARNER='{"learner": "cl.combo", "cfg": {"lam": 0.3, "tau0": 1.0, "columns": ["clean_weight"]},
                    "sidecar": ".../aprpt_frames.parquet"}' LR=3e-4 bash scripts/agent/train_cfg.sh DATA OUT STEPS SEED
Logged: masked_loss, pad_share, w_mean, w_ess, w_zero, consft_tau / consft_w_mean (when on), kl_anchor (when on).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import Tensor

from aprpt.learners.cl.consft import ConSFTConfig, temperature, weights
from aprpt.learners.hooks import HookLearner, Stats, StepContext, register_learner
from aprpt.learners.offline_rl.masked import check_column, check_program, kish_share, masked_per_sample
from aprpt.learners.pi05_flow import FlowOutputs


@dataclass(frozen=True)
class ComboConfig:
    lam: float = 0.0  # KL anchor's lambda; 0 = off
    tau0: float | None = None  # ConSFT's temperature_start; None = off
    kappa: float = 3.0  # ConSFT's scale (cl.consft's default)
    columns: tuple[str, ...] = ()  # sidecar weight columns, multiplied
    nan_weight: float | None = None
    program: str | None = None  # manifest only
    masked: bool = True  # False: pi0.5's own flow loss over every action step, padded ones too (jl2 ablation, 11-27)

    def __post_init__(self) -> None:
        cols = (self.columns,) if isinstance(self.columns, str) else tuple(self.columns)
        object.__setattr__(self, "columns", cols)
        if not (math.isfinite(self.lam) and self.lam >= 0):
            raise ValueError(f"lam must be finite and >= 0: {self.lam}")
        if self.tau0 is not None and not (math.isfinite(self.tau0) and self.tau0 > 0):
            raise ValueError(f"tau0 must be > 0 or None: {self.tau0}")
        if not (math.isfinite(self.kappa) and self.kappa >= 0):
            raise ValueError(f"kappa must be finite and >= 0: {self.kappa}")
        if len(set(cols)) != len(cols):
            raise ValueError(f"columns must be distinct: {cols}")
        for c in cols:
            check_column(c)
        if self.nan_weight is not None and not (math.isfinite(self.nan_weight) and self.nan_weight >= 0):
            raise ValueError(f"nan_weight must be finite and >= 0: {self.nan_weight}")
        check_program(self.program)
        if not isinstance(self.masked, bool):
            raise ValueError(f"masked must be true or false: {self.masked!r}")


def column_product(ctx: StepContext, cfg: ComboConfig, like: Tensor) -> tuple[Tensor, int]:
    w, n_nan = torch.ones_like(like), 0
    for c in cfg.columns:
        if c not in ctx.meta:
            raise KeyError(f"sidecar column '{c}' missing (have {sorted(ctx.meta)}); set APRPT_LEARNER's sidecar")
        col = ctx.meta[c].to(like.device, torch.float32)
        if col.shape != like.shape:
            raise ValueError(f"column '{c}' has shape {tuple(col.shape)} for a batch of {len(like)}")
        nan = torch.isnan(col)
        if bool(nan.any()):
            if cfg.nan_weight is None:
                raise ValueError(f"sidecar column '{c}': {int(nan.sum())} NaN weights; set nan_weight")
            n_nan += int(nan.sum())
            col = torch.where(nan, torch.full_like(col, cfg.nan_weight), col)
        if not bool(torch.isfinite(col).all()) or bool((col < 0).any()):
            raise ValueError(f"sidecar column '{c}': weights must be finite and >= 0")
        w = w * col
    return w.detach(), n_nan


@dataclass(frozen=True)
class ComboFlow:
    cfg: ComboConfig
    name: str = "combo_flow"
    needs_reference: bool = False

    def __call__(self, ctx: StepContext, ref=None) -> tuple[Tensor, Stats]:
        l, valid = masked_per_sample(ctx)
        if not self.cfg.masked:  # the unmasked per-sample loss: every step of the action chunk, padding included
            l = ctx.out.per_elem.mean(dim=(1, 2))
        w, n_nan = column_product(ctx, self.cfg, l)
        stats: Stats = {"masked_loss": l.detach().mean(), "pad_share": 1.0 - float(valid.detach().mean()),
                        "w_nan_filled": float(n_nan)}  # fmt: skip
        if self.cfg.tau0 is not None:
            c = ConSFTConfig(tau0=self.cfg.tau0, kappa=self.cfg.kappa)
            tau = temperature(ctx.step, ctx.total_steps, c)
            wc = weights(l, tau, c).to(w.dtype)
            stats.update({"consft_tau": tau, "consft_w_mean": wc.mean()})
            w = w * wc
        w = w.detach()
        stats.update({"w_mean": w.mean(), "w_ess": kish_share(w), "w_zero": float((w == 0).float().mean())})
        return (w * l).mean() / (1 + self.cfg.lam), stats


@dataclass(frozen=True)
class MaskedAnchor:
    cfg: ComboConfig
    name: str = "kl_anchor"

    @property
    def needs_reference(self) -> bool:
        return self.cfg.lam != 0

    def __call__(self, ctx: StepContext, ref: FlowOutputs | None) -> tuple[Tensor, Stats]:
        if ref is None:
            raise ValueError("cl.combo with lam > 0 needs the adapter-disabled reference pass")
        _, valid = masked_per_sample(ctx)
        dims = ctx.out.batch.dims
        sq = ((ctx.out.v.float() - ref.v.detach().float()) ** 2)[..., :dims]  # (B, H, 7)
        anchor = (sq * valid[..., None]).sum() / (valid.sum() * dims)
        return self.cfg.lam / (1 + self.cfg.lam) * anchor, {"kl_anchor": anchor.detach()}


@register_learner("cl.combo")
def combo(**cfg) -> HookLearner:
    c = ComboConfig(**cfg)
    terms = (ComboFlow(c),) + ((MaskedAnchor(c),) if c.lam > 0 else ())
    manifest = {**asdict(c), "columns": list(c.columns)}
    if c.masked:  # the default stays out of the manifest, as before the switch existed
        manifest.pop("masked")
    return HookLearner("cl.combo", manifest, terms=terms, sft_coef=0.0)
