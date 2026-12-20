"""LIBERO adapter: observation format, seeding, exact snapshots, privileged state. Renders with EGL (needs CUDA_VISIBLE_DEVICES)."""

import numpy as np
import pytest

from aprpt.core.registry import build
from aprpt.core.types import TaskSpec
from aprpt.programs.runtime import run_episode

pytest.importorskip("libero")
pytestmark = pytest.mark.gpu

TASK = TaskSpec("libero_spatial", 0)
IMAGES = ("observation.images.image", "observation.images.image2")


@pytest.fixture(scope="module")
def env():
    e = build("env", "libero")
    yield e
    e.close()


def actions(n, seed=0, close_at=None):
    """Random end-effector deltas; the gripper opens, then closes from step close_at."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n, 7), np.float32)
    out[:, :6] = rng.uniform(-0.5, 0.5, (n, 6))
    out[:, 6] = -1.0
    if close_at is not None:
        out[close_at:, 6] = 1.0
    return out


def image_close(a, b):
    """EGL rendering of the same state flips a few pixel values by 1, so images are compared with that tolerance."""
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return d.max() <= 1 and (d > 0).mean() < 1e-3


def test_observation_format(env):
    obs = env.reset(TASK, seed=0)
    for k in IMAGES:
        assert obs[k].shape == (256, 256, 3) and obs[k].dtype == np.uint8
    assert obs["observation.state"].shape == (8,) and obs["observation.state"].dtype == np.float32
    assert np.isfinite(obs["observation.state"]).all()
    assert obs["task"] == env.task.instruction and "bowl" in obs["task"]
    assert env.max_steps > 0


def test_seed_selects_initial_state(env):
    a = env.reset(TASK, seed=3)
    q3 = env._inner.sim.data.qpos.copy()
    b = env.reset(TASK, seed=3)
    assert np.array_equal(q3, env._inner.sim.data.qpos)
    assert np.array_equal(a["observation.state"], b["observation.state"]) and all(image_close(a[k], b[k]) for k in IMAGES)
    env.reset(TASK, seed=4)
    assert not np.array_equal(q3, env._inner.sim.data.qpos)


def test_reset_is_history_independent(env):
    """libero_spatial/4 has a drawer: unpatched LIBERO moves the cabinet a little more with every reset."""
    placements = []
    for _ in range(3):
        env.reset(TaskSpec("libero_spatial", 4), seed=7)
        m = env._inner.sim.model._model
        placements.append(np.concatenate([m.body_pos.ravel(), m.body_quat.ravel()]))
    assert all(np.array_equal(p, placements[0]) for p in placements[1:])


def test_snapshot_restore_is_exact(env):
    env.reset(TASK, seed=0)
    acts = actions(63, close_at=30)
    for a in acts[:33]:  # the snapshot lands while the gripper is closing
        env.step(a)
    snap = env.snapshot()
    obs_at_snap = env._obs
    qs, ref = [], []
    for a in acts[33:]:
        ref.append(env.step(a).obs)
        qs.append(np.concatenate([env._inner.sim.data.qpos, env._inner.sim.data.qvel]))

    restored = env.restore(snap)
    assert env.t == snap.step == 33
    assert all(np.array_equal(restored[k], obs_at_snap[k]) for k in (*IMAGES, "observation.state"))
    # the simulator's own observables (sampled values, timers, controller cache) are back too, not just the copy
    reread = env._convert(env._env._format_raw_obs(env._inner._get_observations()))
    assert all(np.array_equal(reread[k], obs_at_snap[k]) for k in (*IMAGES, "observation.state"))
    for i, a in enumerate(acts[33:]):
        obs = env.step(a).obs
        assert np.array_equal(qs[i], np.concatenate([env._inner.sim.data.qpos, env._inner.sim.data.qvel])), f"state differs at step {i}"
        assert np.array_equal(obs["observation.state"], ref[i]["observation.state"]), f"proprio differs at step {i}"
        assert all(image_close(obs[k], ref[i][k]) for k in IMAGES), f"images differ at step {i}"


def test_restore_across_reset(env):
    """LIBERO rebuilds the model on every reset and re-samples fixture placements into it."""
    env.reset(TASK, seed=0)
    acts = actions(20, seed=1, close_at=5)
    for a in acts[:10]:
        env.step(a)
    snap = env.snapshot()
    ref = [env.step(a).obs["observation.state"] for a in acts[10:]]
    q_ref = np.concatenate([env._inner.sim.data.qpos, env._inner.sim.data.qvel])
    env.reset(TASK, seed=5)
    env.restore(snap)
    for a, r in zip(acts[10:], ref):
        assert np.array_equal(env.step(a).obs["observation.state"], r)
    assert np.array_equal(q_ref, np.concatenate([env._inner.sim.data.qpos, env._inner.sim.data.qvel]))


def test_restore_rejects_other_task(env):
    env.reset(TASK, seed=0)
    snap = env.snapshot()
    env.reset(TaskSpec("libero_spatial", 1), seed=0)
    with pytest.raises(ValueError):
        env.restore(snap)


def test_privileged_state(env):
    env.reset(TASK, seed=0)
    p = env.privileged()
    assert p["objects"] and all(v["pos"].shape == (3,) and v["quat"].shape == (4,) for v in p["objects"].values())
    assert p["goal"] and len(p["goal_satisfied"]) == len(p["goal"])
    assert p["success"] is False and p["gripper_qpos"].shape == (2,)


def test_runtime_rollout(env):
    class Still:
        def reset(self, seed=None):
            pass

        def act(self, obs):
            return np.zeros((10, 7), np.float32)

    rollout = run_episode(env, Still(), TASK, seed=0, max_steps=20)
    assert len(rollout.transitions) == 20 and not rollout.success and rollout.student_share == 1.0
