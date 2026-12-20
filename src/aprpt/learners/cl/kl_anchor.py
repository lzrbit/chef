"""KL anchor to the base policy (LwF form) as a velocity proxy: J = [L_sft + lam * L_anchor] / (1 + lam).

L_anchor is the mean over (B, 50, 7) of (v_theta - v_0)^2, where v_0 is the same model's velocity with the LoRA
adapter disabled (PEFT disable_adapter, i.e. v044: dropout 0, nothing merged) on the same observation, noise and
time. It is exactly SFT toward a mixed target:
    (v - u)^2 + lam (v - v_0)^2 = (1 + lam)(v - u*)^2 + lam / (1 + lam) (u - v_0)^2,   u* = (u + lam v_0) / (1 + lam),
so the regression target moves a fraction lam / (1 + lam) toward v044's own velocity (lam = 1: halfway; ConSFT's own
LwF baseline used 0.01, a 1 % shift). Dividing by 1 + lam keeps SFT's gradient scale, so clip 1.0 acts alike for
every lam. It is a proxy: for a deterministic flow, a velocity MSE on the data path does not bound the KL, and it
constrains behaviour on new-task inputs only. Cost: one extra forward without grad per step, run before the
training forward (whose checkpointed backward must see the adapter enabled again); on the A100 (batch 16) 2.78 s/step
against 2.14 for SFT (+30 %), the same peak memory (14.26 GB allocated).

    APRPT_LEARNER='{"learner": "cl.kl_anchor", "cfg": {"lam": 1.0}}' bash scripts/agent/train_cfg.sh DATA OUT STEPS SEED

Logged: kl_anchor (L_anchor: exactly 0 at step 0, where every lora_B is 0; its final value is RL's Razor's drift on
the training data) and loss_sft. lam = 0 is plain SFT without the reference pass. dims "all" anchors all 32 padded
dims, which the sampler integrates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor

from aprpt.learners.hooks import HookLearner, Stats, StepContext, register_learner
from aprpt.learners.pi05_flow import FlowOutputs


@dataclass(frozen=True)
class KLAnchorConfig:
    lam: float = 1.0  # lambda
    dims: str = "action"  # "action": the 7 real dims; "all": all 32
    normalize: bool = True  # divide by 1 + lam

    def __post_init__(self) -> None:
        if self.lam < 0 or self.dims not in ("action", "all"):
            raise ValueError(f"kl_anchor needs lam >= 0 and dims 'action' or 'all': {self}")


@dataclass(frozen=True)
class VelocityAnchor:
    cfg: KLAnchorConfig
    name: str = "kl_anchor"

    @property
    def needs_reference(self) -> bool:
        return self.cfg.lam != 0

    def __call__(self, ctx: StepContext, ref: FlowOutputs | None) -> tuple[Tensor, Stats]:
        if not self.needs_reference:
            return torch.zeros((), device=ctx.out.per_elem.device), {}
        if ref is None:
            raise ValueError("kl_anchor needs the adapter-disabled reference pass")
        dims = ctx.out.batch.dims if self.cfg.dims == "action" else ctx.out.v.shape[-1]
        anchor = ((ctx.out.v.float() - ref.v.detach().float()) ** 2)[..., :dims].mean()
        coef = self.cfg.lam / (1 + self.cfg.lam) if self.cfg.normalize else self.cfg.lam
        return coef * anchor, {"kl_anchor": anchor.detach()}


@register_learner("cl.kl_anchor")
def kl_anchor(**cfg) -> HookLearner:
    c = KLAnchorConfig(**cfg)
    return HookLearner("cl.kl_anchor", asdict(c), terms=(VelocityAnchor(c),), sft_coef=1 / (1 + c.lam) if c.normalize else 1.0)
