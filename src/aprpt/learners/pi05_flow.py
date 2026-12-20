"""Flow-matching quantities of LeRobot 0.6.1's pi0.5 on its own tensors, shared by the learners (and later probes).

PI05Policy.forward draws the noise and then the time on the global RNG, builds x_t = t*eps + (1 - t)*a, runs the
model and returns the mean over the 7 real action dims of the unreduced MSE between the target u = eps - a and the
action expert's velocity v (PI05Pytorch.forward, all 32 padded dims). flow_batch() and flow_forward() make the same
calls in the same order, so with neutral hooks a learner reproduces lerobot-train's loss draw for draw, and they
return what PI05Policy.forward keeps to itself: the noise and the time (to run the model again on the same draws,
e.g. with the LoRA adapter disabled), u, and v itself. v is captured from action_out_proj by a forward hook that is
removed as soon as the forward returns: that layer runs inside a gradient checkpoint (modeling_pi05.py:609), so a
hook left in place would fire again when backward recomputes it.

    fb = flow_batch(pol, batch)          # pol: the PI05Policy (under lerobot-train's PEFT wrap: peft.base_model.model)
    out = flow_forward(pol, fb)          # out.loss == PI05Policy.forward(batch)[0] for the same RNG state
    with torch.no_grad(), peft.disable_adapter():
        ref = flow_forward(pol, fb)      # the base policy (v044) on the same observation, noise and time
    probe = flow_batch(pol, batch, noise=..., time=...)   # explicit draws: common random numbers across adapters

The helpers mirror or call LeRobot internals, so flow_batch() first checks (once per process) that the installed
PI05Policy.forward and PI05Pytorch.forward are the 0.6.1 sources they were checked against
(tests/test_learners_hook.py); after a LeRobot upgrade, re-run those tests and the GPU parity check
(scripts/learners/train_learner.sh with learner "sft" against scripts/pilot/train_lora.sh), then update the hashes.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from torch import Tensor

# (module, qualified name) -> sha256[:16] of inspect.getsource, LeRobot 0.6.1 on the A100 (2026-11-02)
PI05_SOURCES = {
    ("lerobot.policies.pi05.modeling_pi05", "PI05Policy.forward"): "56b579ebf7ff66dd",  # the draws and the reduction
    ("lerobot.policies.pi05.modeling_pi05", "PI05Pytorch.forward"): "6793c1e46287a735",  # (u - v)^2, one action_out_proj
}
_checked: set[tuple[str, str]] = set()


def source_hash(obj: Any) -> str:
    return hashlib.sha256(inspect.getsource(obj).encode()).hexdigest()[:16]


def check_sources(expected: dict[tuple[str, str], str]) -> None:
    """Raise unless every installed LeRobot function has the source hash it was checked with (cached on success)."""
    bad = []
    for key, digest in expected.items():
        if key in _checked:
            continue
        module, qualname = key
        obj: Any = importlib.import_module(module)
        for part in qualname.split("."):
            obj = getattr(obj, part)
        if source_hash(obj) != digest:
            bad.append(f"{module}.{qualname}")
        else:
            _checked.add(key)
    if bad:
        raise RuntimeError(
            f"LeRobot changed since aprpt.learners was checked against 0.6.1: {bad}. Re-run tests/test_learners_hook.py "
            "and the GPU parity check (train_learner.sh 'sft' against train_lora.sh), then update the hashes"
        )


@dataclass
class FlowBatch:
    """PI05Policy.forward's model inputs and random draws for one batch."""

    images: list[Tensor]
    img_masks: list[Tensor]
    tokens: Tensor
    masks: Tensor
    actions: Tensor  # (B, H, 32): the normalized action chunk, zero-padded to max_action_dim
    noise: Tensor  # (B, H, 32): eps ~ N(0, I)
    time: Tensor  # (B,): t = 0.999 * Beta(1.5, 1) + 0.001; t = 1 is pure noise
    dims: int  # real action dims (7 for LIBERO); the loss ignores the padding

    @property
    def u(self) -> Tensor:
        """Target velocity eps - a over all 32 dims (PI05Pytorch.forward's u_t)."""
        return self.noise - self.actions

    @property
    def x_t(self) -> Tensor:
        t = self.time[:, None, None]
        return t * self.noise + (1 - t) * self.actions


@dataclass
class FlowOutputs:
    """One forward of the model on a FlowBatch."""

    batch: FlowBatch
    per_elem: Tensor  # (B, H, dims): (u - v)^2 on the real dims, PI05Policy.forward's `losses`
    v: Tensor  # (B, H, 32): predicted velocity (bf16 under autocast); carries grad unless run under no_grad

    @cached_property
    def per_sample(self) -> Tensor:
        """(B,): PI05Policy.forward(batch, reduction="none")[0]."""
        return self.per_elem.mean(dim=(1, 2))

    @cached_property
    def loss(self) -> Tensor:
        """PI05Policy.forward(batch)[0]: the plain SFT loss, the mean over (B, H, dims)."""
        return self.per_elem.mean()

    @property
    def u(self) -> Tensor:
        return self.batch.u


def flow_batch(policy: Any, batch: dict[str, Any], noise: Tensor | None = None, time: Tensor | None = None) -> FlowBatch:
    """PI05Policy.forward's preamble on a preprocessed batch: images, tokens and the padded actions, then the noise
    and the time, drawn with the same calls in the same order unless given."""
    from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    check_sources(PI05_SOURCES)
    images, img_masks = policy._preprocess_images(batch)
    tokens, masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
    actions = policy.prepare_action(batch)
    if noise is None:
        noise = policy.model.sample_noise(actions.shape, actions.device)
    if time is None:
        time = policy.model.sample_time(actions.shape[0], actions.device)
    return FlowBatch(images, img_masks, tokens, masks, actions, noise, time, policy.config.output_features[ACTION].shape[0])


def flow_forward(policy: Any, fb: FlowBatch) -> FlowOutputs:
    """PI05Pytorch.forward on fb, called as PI05Policy.forward calls it, with v captured from action_out_proj (the
    LoRA-wrapped layer when there is an adapter). The hook exists only while this forward runs."""
    inner = policy.model
    captured: list[Tensor] = []
    handle = inner.action_out_proj.register_forward_hook(lambda module, args, output: captured.append(output))
    try:
        losses = inner.forward(fb.images, fb.img_masks, fb.tokens, fb.masks, fb.actions, fb.noise, fb.time)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError(f"action_out_proj ran {len(captured)} times in one forward, expected once")
    return FlowOutputs(fb, losses[:, :, : fb.dims], captured[0])


def velocity(policy: Any, fb: FlowBatch) -> Tensor:
    """(B, H, 32) predicted velocity on fb (no_grad and disable_adapter are the caller's)."""
    return flow_forward(policy, fb).v


def no_hooks_left(policy: Any) -> bool:
    """True when action_out_proj carries no forward hook (none of ours survived a forward)."""
    return not policy.model.action_out_proj._forward_hooks
