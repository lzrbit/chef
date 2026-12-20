"""ConSFT (Zhang et al., arXiv 2605.08879) as a per-sample weighter: J = (1/B) sum_b sg[w_b] l_b, w_b = exp(-kappa l_b / tau(s)).

Follows the authors' released code (github.com/tyzhang2907/ConservativeSFT, src/consft.py), not the paper's appendix
values (kappa 25, tau_start 0.003, floor 1e-3), which at our loss scale put every sample of the repair data on the
floor, i.e. plain SFT under AdamW:
    p = clamp(s / T, 0, 1),  rho = (exp(-decay * p^max(curve, 1)) - e^-decay) / max(1 - e^-decay, eps),
    tau = max(min(tau0 / max(rho, eps), tau_end), eps),  eps = 1e-8,
with kappa (the code's "scale") 3, decay 3, curve 1.5, no tau_end and no floor. w is computed under no_grad on the
detached per-sample loss l_b (the mean over 50 x 7) and is not renormalized by sum(w) (normalize "batch"). Two
choices for our runs: T is the run's total steps (the code's 2000 exceeds our ceil(5F/16)-step arms), so the
schedule ends in plain SFT; and tau0 defaults to 1, the pre-registered round-3 point (the code's 0.2 leaves about
one effective sample per batch of 16 on repair data). tau0 -> inf is plain SFT.

    APRPT_LEARNER='{"learner": "cl.consft", "cfg": {"tau0": 1.0}}' bash scripts/agent/train_cfg.sh DATA OUT STEPS SEED

Logged every step (aprpt_steps.jsonl; averaged every log_freq steps in lerobot-train's log): consft_tau, consft_w_mean,
consft_w_min, consft_ess (effective sample size (sum w)^2 / sum w^2 as a fraction of the batch), consft_w_t0..t3
(mean w of the samples whose flow time t lies in each quarter of [0, 1], when there are any) and loss_sft (the
unweighted loss, comparable with SFT runs). Without these a ConSFT result cannot be told from "trained on fewer,
easier samples". Cost on the A100 (batch 16): 2.16 s/step against 2.14 for SFT, the same peak memory.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import Tensor

from aprpt.learners.hooks import HookLearner, Stats, StepContext, register_learner

EPS = 1e-8  # the authors' code


@dataclass(frozen=True)
class ConSFTConfig:
    tau0: float = 1.0  # temperature_start (authors' code: 0.2)
    kappa: float = 3.0  # scale
    decay: float = 3.0  # temperature_decay
    curve: float = 1.5  # temperature_curve
    tau_end: float | None = None  # temperature_end; None lets tau grow to tau0 / eps (plain SFT at the end)
    w_min: float = 0.0  # weight floor (none in the code; the paper's appendix uses 1e-3)
    decay_steps: int | None = None  # T; None: the run's total steps

    def __post_init__(self) -> None:
        if not self.tau0 > 0 or self.kappa < 0 or self.decay <= 0 or not 0 <= self.w_min <= 1:
            raise ValueError(f"ConSFT needs tau0 > 0, kappa >= 0, decay > 0, 0 <= w_min <= 1: {self}")
        if self.decay_steps is not None and self.decay_steps < 1:
            raise ValueError(f"decay_steps must be >= 1: {self.decay_steps}")


def temperature(step: int, total_steps: int, cfg: ConSFTConfig) -> float:
    """tau(s) of the authors' _get_temperature, with T = cfg.decay_steps or the run's total steps."""
    horizon = cfg.decay_steps or total_steps
    progress = min(max(step / max(horizon, 1), 0.0), 1.0)
    shaped = progress ** max(cfg.curve, 1.0)
    decay = max(cfg.decay, EPS)
    rho = (math.exp(-decay * shaped) - math.exp(-decay)) / max(1 - math.exp(-decay), EPS)
    tau = cfg.tau0 / max(rho, EPS)
    if cfg.tau_end is not None:
        tau = min(tau, cfg.tau_end)
    return max(tau, EPS)


def weights(per_sample: Tensor, tau: float, cfg: ConSFTConfig) -> Tensor:
    """w = max(w_min, exp(-kappa * l / tau)) on the detached per-sample loss."""
    with torch.no_grad():
        w = torch.exp(-(per_sample.detach().float() * cfg.kappa) / tau)
        return w.clamp_min(cfg.w_min) if cfg.w_min > 0 else w


@dataclass(frozen=True)
class ConSFTWeight:
    cfg: ConSFTConfig
    name: str = "consft"
    normalize: str = "batch"

    def __call__(self, ctx: StepContext) -> tuple[Tensor, Stats]:
        tau = temperature(ctx.step, ctx.total_steps, self.cfg)
        w = weights(ctx.out.per_sample, tau, self.cfg)
        wc, t = w.double().cpu(), ctx.out.batch.time.detach().double().cpu()  # B values: one sync, no float32 underflow in w^2
        sq = float((wc * wc).sum())
        stats: Stats = {
            "consft_tau": tau,
            "consft_w_mean": float(wc.mean()),
            "consft_w_min": float(wc.min()),
            "consft_ess": float(wc.sum() ** 2 / (sq * len(wc))) if sq > 0 else 0.0,
        }
        quarter = (t * 4).clamp(max=3).long()
        for q in range(4):
            mask = quarter == q
            if bool(mask.any()):
                stats[f"consft_w_t{q}"] = float(wc[mask].mean())
        return w, stats


@register_learner("cl.consft")
def consft(**cfg) -> HookLearner:
    c = ConSFTConfig(**cfg)
    return HookLearner("cl.consft", asdict(c), weighters=(ConSFTWeight(c),))
