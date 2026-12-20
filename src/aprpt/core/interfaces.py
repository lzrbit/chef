"""Protocols used by the rollout runtime."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np

from aprpt.core.types import ActionChunk, Obs, SimState, StepOut, TaskSpec


@runtime_checkable
class Env(Protocol):
    """A simulator task suite. One low-level action per step; policies return chunks of them."""

    def reset(self, task: TaskSpec, seed: int) -> Obs: ...

    def step(self, action: np.ndarray) -> StepOut: ...

    def snapshot(self) -> SimState: ...  # exact on MuJoCo (LIBERO); approximate on GPU physics

    def restore(self, state: SimState) -> Obs: ...

    def privileged(self) -> dict[str, Any]: ...  # object poses etc. for repair programs, never for the student

    def close(self) -> None: ...


@runtime_checkable
class Policy(Protocol):
    """The student VLA. The instruction travels in obs["task"]."""

    # Clear queued actions and history between episodes. With a seed, the episode's sampling noise depends only on
    # it (and the policy's own seed), so one episode is reproducible and paired across checkpoints.
    def reset(self, seed: int | None = None) -> None: ...

    def act(self, obs: Obs) -> ActionChunk: ...


@runtime_checkable
class RepairProgram(Protocol):
    """Written by the agent: trigger -> repair actions -> hand control back to the student."""

    name: str

    def trigger(self, obs: Obs, env: Env) -> bool: ...

    def act(self, obs: Obs, env: Env) -> np.ndarray | None: ...  # next action, or None to hand back
