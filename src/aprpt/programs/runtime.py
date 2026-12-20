"""Run the student with repair programs: a program takes over when its trigger fires and hands control back.

Every step records who acted, so one rollout yields both the corrective data learners train on and the
share of actions the student executed itself (the skill-reuse metric, research_plan.md §6.2).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from aprpt.core.interfaces import Env, Policy, RepairProgram
from aprpt.core.types import Obs, TaskSpec

STUDENT = "student"


@dataclass
class Transition:
    obs: Obs
    action: np.ndarray
    actor: str  # STUDENT or the repair program's name
    reward: float
    done: bool


@dataclass
class Rollout:
    task: TaskSpec
    seed: int
    transitions: list[Transition] = field(default_factory=list)
    success: bool = False

    @property
    def student_share(self) -> float:
        if not self.transitions:
            return float("nan")
        return sum(t.actor == STUDENT for t in self.transitions) / len(self.transitions)


def run_episode(
    env: Env,
    policy: Policy,
    task: TaskSpec,
    seed: int,
    programs: Sequence[RepairProgram] = (),
    max_steps: int | None = None,
) -> Rollout:
    """Roll out one episode. The student acts from its action chunk; when a program's trigger fires the
    program acts until it returns None, after which the student replans from the current observation."""
    obs = env.reset(task, seed)
    max_steps = max_steps or getattr(env, "max_steps", 500)  # after reset: the limit can depend on the task
    policy.reset(seed)
    rollout = Rollout(task, seed)
    queue: list[np.ndarray] = []
    active: RepairProgram | None = None
    for _ in range(max_steps):
        if active is None:
            active = next((p for p in programs if p.trigger(obs, env)), None)
        action = active.act(obs, env) if active is not None else None
        if action is not None:
            actor = active.name
            queue.clear()  # the student's chunk is stale once a program has moved the robot
        else:
            active = None
            if not queue:
                queue = list(policy.act(obs))
            action, actor = queue.pop(0), STUDENT
        out = env.step(action)
        rollout.transitions.append(Transition(obs, np.asarray(action), actor, out.reward, out.done))
        obs = out.obs
        rollout.success |= out.success
        if out.done:
            break
    return rollout
