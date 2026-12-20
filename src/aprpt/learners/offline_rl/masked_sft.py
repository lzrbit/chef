"""offline_rl.masked_sft: plain flow-matching SFT with the padded action steps left out (masked.MaskedFlow, unweighted).

The control arms of the IQL comparison (implement-stage/iql/IQL_DESIGN.md 6): "mixed BC" (the RECAP frames, positives
and negatives, plain text, no weights) and "SFT" (positive frames only) both use this learner; they differ only in the
dataset. Inference is plain pi05.

    APRPT_LEARNER='{"learner": "offline_rl.masked_sft"}' bash scripts/agent/train_cfg.sh DATASET OUT STEPS SEED
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from aprpt.learners.hooks import HookLearner, register_learner
from aprpt.learners.offline_rl.masked import MaskedFlow, check_program


@dataclass(frozen=True)
class MaskedSFTConfig:
    program: str | None = None  # recorded in the manifest's learner_cfg only (the hook's top-level program check is unchanged)

    def __post_init__(self) -> None:
        check_program(self.program)


@register_learner("offline_rl.masked_sft")
def masked_sft(**cfg) -> HookLearner:
    c = MaskedSFTConfig(**cfg)
    return HookLearner("offline_rl.masked_sft", asdict(c), terms=(MaskedFlow(),), sft_coef=0.0)
