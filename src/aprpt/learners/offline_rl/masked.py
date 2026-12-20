"""MaskedFlow: pi0.5's flow-matching loss with the padded action steps left out (implement-stage/iql/IQL_DESIGN.md 5).

LeRobot 0.6.1's PI05Policy.forward averages (u - v)^2 over every step of the 50-step chunk, including the steps a
dataset pads past an episode's end (repeated last action, flagged in batch["action_is_pad"]); ACT, Diffusion, EO1 and
Evo1 mask them, pi0.5 does not. This loss term (used with sft_coef = 0) takes, per sample,

    l_b = sum_{t,d} e_{b,t,d} v_{b,t} / (7 sum_t v_{b,t}),   v = not action_is_pad,  e = ctx.out.per_elem (B, 50, 7)

and returns mean_b(w_b l_b), w_b = 1 or a sidecar column already normalized by its training-set mean (iql_weight =
w / mu): the weighted empirical objective with a fixed overall scale, not a per-batch sum-of-weights ratio.

It only keeps the padded errors out of the loss. It does not isolate the forward pass: the padded actions still enter
pi0.5 as noisy action tokens that the real ones attend to, so they can still change the predictions at real steps.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from aprpt.learners.hooks import Stats, StepContext

PAD_KEY = "action_is_pad"


def valid_steps(ctx: StepContext) -> Tensor:
    """(B, H) float mask of the real (unpadded) action steps; refuses a missing or malformed flag."""
    e = ctx.out.per_elem
    if PAD_KEY not in ctx.batch:
        raise KeyError(f"batch has no '{PAD_KEY}' (have {sorted(ctx.batch)}): the masked loss needs LeRobot's padding flags")
    pad = ctx.batch[PAD_KEY]
    if not isinstance(pad, Tensor) or pad.dtype != torch.bool:
        raise TypeError(f"'{PAD_KEY}' must be a bool tensor, got {type(pad).__name__} {getattr(pad, 'dtype', '')}")
    if tuple(pad.shape) != tuple(e.shape[:2]):
        raise ValueError(f"'{PAD_KEY}' has shape {tuple(pad.shape)}, the loss {tuple(e.shape[:2])}")
    valid = (~pad).to(e.device, e.dtype)
    if bool((valid.sum(1) == 0).any()):
        raise ValueError("a sample has every action step padded")
    return valid


def masked_per_sample(ctx: StepContext) -> tuple[Tensor, Tensor]:
    """(l_b (B,), valid (B, H)) as in the module docstring."""
    e = ctx.out.per_elem
    valid = valid_steps(ctx)
    return (e * valid[..., None]).sum(dim=(1, 2)) / (valid.sum(1) * e.shape[2]), valid


def kish_share(w: Tensor) -> float:
    w = w.detach().double().cpu()
    sq = float((w * w).sum())
    return float(w.sum() ** 2 / (sq * len(w))) if sq > 0 else 0.0


@dataclass(frozen=True)
class MaskedFlow:
    weight_column: str | None = None  # None: unweighted; else a sidecar column of w / mu (finite, >= 0, no NaN)
    name: str = "masked_flow"
    needs_reference: bool = False

    def __call__(self, ctx: StepContext, ref=None) -> tuple[Tensor, Stats]:
        l, valid = masked_per_sample(ctx)
        stats: Stats = {"masked_loss": l.detach().mean(), "pad_share": 1.0 - float(valid.detach().mean()),
                        "valid_elems": float(valid.detach().sum()) * ctx.out.per_elem.shape[2]}
        if self.weight_column is None:
            return l.mean(), stats
        if self.weight_column not in ctx.meta:
            raise KeyError(f"sidecar column '{self.weight_column}' missing (have {sorted(ctx.meta)}); set APRPT_LEARNER's sidecar")
        w = ctx.meta[self.weight_column].to(l.device, torch.float32)
        if w.shape != l.shape:
            raise ValueError(f"weights of shape {tuple(w.shape)} for a batch of {len(l)}")
        if not bool(torch.isfinite(w).all()) or bool((w < 0).any()):
            raise ValueError(f"sidecar column '{self.weight_column}': weights must be finite and >= 0 (no NaN)")
        stats.update({"w_mean": w.mean(), "w_max": w.max(), "w_ess": kish_share(w)})
        return (w * l).mean(), stats


def check_program(program: str | None) -> None:
    if program is not None and (not isinstance(program, str) or not program):
        raise ValueError(f"program must be a repair program name: {program!r}")


def check_column(column: str) -> None:
    if not isinstance(column, str) or not column:
        raise ValueError(f"column must be a sidecar column name: {column!r}")
