"""Plain data types shared by all modules.

Arrays are numpy; nothing here imports torch or a simulator, so every module (and the agent) can use
these types without pulling heavy dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Observation dict in LeRobot naming, e.g. {"observation.images.image": HxWx3 uint8,
# "observation.images.image2": ..., "observation.state": (8,), "task": "put the bowl on the plate"}.
Obs = dict[str, Any]
# (horizon, action_dim) float array. LIBERO: action_dim = 7 (6D end-effector delta + gripper).
ActionChunk = np.ndarray


@dataclass(frozen=True)
class TaskSpec:
    suite: str  # "libero_spatial", or a LIBERO-PRO perturbation suite such as "libero_object_swap"
    task_id: int
    instruction: str = ""


@dataclass
class StepOut:
    obs: Obs
    reward: float
    done: bool
    success: bool
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class SimState:
    """Opaque simulator snapshot; only the env that produced it can restore it."""

    payload: Any
    step: int


@dataclass(frozen=True)
class CkptRef:
    """A policy checkpoint: a local directory, optionally with a LoRA adapter on top."""

    path: str
    adapter: str | None = None


@dataclass(frozen=True)
class DatasetRef:
    """A training dataset as learners get it: a LeRobot v3 image
    dataset whose meta/stats.json carries the normalization statistics of the checkpoint it was built for (v044's),
    plus optional per-frame sidecar columns in meta/aprpt_frames.parquet, keyed by the frame index. Labels such as
    rewards or advantages change the sidecar and the fingerprint, never the images. data.pilot_io.dataset_ref()
    makes one for a dataset build_dataset.py wrote."""

    root: str
    fingerprint: str  # sha256 of the dataset's metadata: selection, statistics, episode lengths, sidecar
    frames: int  # every frame, replay-pool frames included (round 3's step rule counts them)
    episodes: int
    pool_frames: int = 0  # how many of the frames come from a replay pool
    columns: tuple[str, ...] = ()  # sidecar columns; () without a sidecar
