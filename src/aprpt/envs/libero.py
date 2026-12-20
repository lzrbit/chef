"""LIBERO on MuJoCo through LeRobot's LiberoEnv, with exact snapshots for counterfactual repairs.

Observations are what lerobot-eval feeds a LIBERO policy, converted to numpy: LeRobot's own
preprocess_observation + LiberoProcessorStep turn the raw render into both camera images rotated by 180 degrees
and the 8-D state (end-effector position, axis-angle, gripper qpos). That is also the convention of the training
data (scripts/data/convert_libero_rlds.py), so rollouts can be appended to it as they are:

    {"observation.images.image": HxWx3 uint8 (agent view), "observation.images.image2": HxWx3 uint8 (wrist),
     "observation.state": (8,) float32, "task": instruction}

Suites are LIBERO's (libero_spatial, ...) or LIBERO-PRO perturbation suites (libero_spatial_swap, ...) built from
the perturbation files in THIRD_PARTY/LIBERO-PRO-data; those keep the task order and step limit of their base suite.

reset(task, seed) starts from LIBERO's fixed initial state number seed % 50, as lerobot-eval does per episode, and
seeds the global numpy RNG with seed (LIBERO samples fixture placements from it while rebuilding the model on
every reset). lerobot-eval renders at 360x360 by default; 256 here is the resolution of the training data.

snapshot()/restore() cover everything that changes the future: MuJoCo's full integration state (with the solver
warm start, which LIBERO's own get_sim_state drops), the model arrays LIBERO edits (fixture placements sampled at
reset, stove burner transparency set every step), and the Python state robosuite keeps outside MuJoCo (the Panda
gripper accumulates its
command over substeps; observations are sampled on a timer early in each control step; controllers cache
kinematics, which LeRobot reports as eef.mat). After restore() the same actions reproduce qpos/qvel bit for bit.
Images can still differ by 1 in a few pixel values, because EGL rendering of an unchanged state is not
bit-reproducible (MSAA); tests/test_libero_env.py checks both.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import numpy as np

from aprpt import paths
from aprpt.core.registry import register
from aprpt.core.types import Obs, SimState, StepOut, TaskSpec

IMAGE_KEYS = ("observation.images.image", "observation.images.image2")
STATE_KEY = "observation.state"
N_INIT_STATES = 50  # fixed initial states per LIBERO task
PRO_DATA = paths.THIRD_PARTY / "LIBERO-PRO-data"
PRO_FARM = paths.DATA_ROOT / "cache" / "libero" / "pro"  # per suite: <task>.bddl and <task>.pruned_init symlinks
PRO_PERTURBATIONS = ("swap", "object", "lan", "task")


def base_suite(name: str) -> str:
    """libero_spatial_swap (or libero_spatial_swap_wide, libero_spatial_swap_wide_test0) -> libero_spatial;
    LIBERO suites map to themselves."""
    name = re.sub(r"_wide(_[a-z0-9]+)?$", "", name)
    head, _, tail = name.rpartition("_")
    return head if tail in PRO_PERTURBATIONS and head.startswith("libero_") else name


def get_suite(name: str) -> Any:
    """A LIBERO benchmark suite, or a LIBERO-PRO perturbation suite with the task order of its base suite."""
    from libero.libero import benchmark

    if name in benchmark.get_benchmark_dict():
        from lerobot.envs.libero import _get_suite

        return _get_suite(name)
    return _ProSuite(name)


class _ProSuite:
    """What LeRobot's LiberoEnv needs from a suite (tasks, get_task), for LIBERO-PRO's bddl / init files.

    LeRobot joins task.problem_folder onto the LIBERO bddl and init roots; an absolute folder holding both kinds of
    file (symlinked once into PRO_FARM) makes both joins land there.
    """

    def __init__(self, name: str):
        from libero.libero.benchmark import Task, grab_language_from_filename

        bddl_dir, init_dir = PRO_DATA / "bddl_files" / name, PRO_DATA / "init_files" / name
        farm = PRO_FARM / name
        if bddl_dir.is_dir():
            farm.mkdir(parents=True, exist_ok=True)
            for src in [*bddl_dir.glob("*.bddl"), *init_dir.glob("*.pruned_init")]:
                if not (farm / src.name).is_symlink():
                    (farm / src.name).symlink_to(src)
        elif farm.is_dir():  # a suite assembled in the farm itself, e.g. by scripts/pilot/make_wide_states.py
            bddl_dir = farm
        else:
            raise ValueError(f"unknown LIBERO suite {name!r} (no LIBERO-PRO files in {bddl_dir}, no {farm})")
        stems = sorted(p.stem for p in bddl_dir.glob("*.bddl"))
        base = base_suite(name)
        if base != name:
            order = [t.name for t in get_suite(base).tasks]
            stems = [s for s in order if s in stems] + [s for s in stems if s not in order]
        self.name = name
        self.tasks = [
            Task(
                name=s,
                # as LIBERO derives it (drops the "KITCHEN_SCENE3_" prefix); lan suites paraphrase it in the BDDL
                language=_language(bddl_dir / f"{s}.bddl") if name.endswith("_lan") else grab_language_from_filename(f"{s}.bddl"),
                problem="Libero",
                problem_folder=str(farm),
                bddl_file=f"{s}.bddl",
                init_states_file=f"{s}.pruned_init",
            )
            for s in stems
        ]
        self.n_tasks = len(self.tasks)

    def get_task(self, i: int) -> Any:
        return self.tasks[i]


def _language(bddl: Path) -> str:
    """The (:language ...) line of a BDDL file: LIBERO-PRO's paraphrased instruction."""
    match = re.search(r"\(:language\s+([^)]*)\)", bddl.read_text())
    if not match:
        raise ValueError(f"{bddl} has no (:language ...)")
    return match.group(1).strip().lower()


def _plain_vars(obj: Any) -> dict[str, Any]:
    """Copies of an object's array and scalar attributes: the mutable state of robosuite controllers and observables."""
    return {
        k: copy.deepcopy(v) for k, v in vars(obj).items() if v is None or isinstance(v, np.ndarray | np.generic | bool | int | float)
    }


def _set_vars(obj: Any, values: dict[str, Any]) -> None:
    for k, v in values.items():
        setattr(obj, k, copy.deepcopy(v))


@register("env", "libero")
class LiberoSuiteEnv:
    """One LIBERO task at a time; the LeRobot env is rebuilt only when reset() switches task.

    resolution: render size; 256 matches the training data (the policy resizes to 224 itself).
    max_steps: episode limit; default the one lerobot-eval uses, LeRobot's TASK_SUITE_MAX_STEPS for the suite
        (libero_spatial 280, ...; a LIBERO-PRO suite gets its base suite's) and 500 for suites it does not list.
    """

    def __init__(self, resolution: int = 256, num_steps_wait: int = 10, control_mode: str = "relative", max_steps: int | None = None):
        self.resolution, self.num_steps_wait, self.control_mode = resolution, num_steps_wait, control_mode
        self._max_steps = max_steps
        self.max_steps = max_steps or 500
        self._env: Any = None  # lerobot.envs.libero.LiberoEnv of the current task
        self._key: tuple[str, int] | None = None
        self._n_initializers = 0
        self._instruction = ""
        self._obs: Obs | None = None
        self._privileged: dict[str, Any] | None = None  # what privileged() said at a restored snapshot
        self._object_geoms: dict[str, np.ndarray] | None = None  # geom ids of each object's bodies, per model
        self.t = 0
        from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig

        self._env_pre, _ = LiberoEnvConfig().get_env_processors()

    # ---- Env protocol -------------------------------------------------------------------------------------------

    def reset(self, task: TaskSpec, seed: int) -> Obs:
        if self._key != (task.suite, task.task_id):
            self.close()
            from lerobot.envs.libero import TASK_SUITE_MAX_STEPS, LiberoEnv

            self._env = LiberoEnv(
                get_suite(task.suite),
                task.task_id,
                task.suite,
                obs_type="pixels_agent_pos",
                observation_height=self.resolution,
                observation_width=self.resolution,
                num_steps_wait=self.num_steps_wait,
                control_mode=self.control_mode,
            )
            try:
                self._env._ensure_env()
                self._n_initializers = len(self._env._env.env.object_property_initializers)
            except BaseException:
                self.close()  # never keep a half-built env under the new task's key
                raise
            self._key = (task.suite, task.task_id)
            self._instruction = self._env.task_description
            self.max_steps = self._max_steps or TASK_SUITE_MAX_STEPS.get(base_suite(task.suite), self._env._max_episode_steps)
        # LIBERO appends to object_property_initializers on every hard reset and never clears it, so in tasks with
        # articulated fixtures the same seed places them 1-2 cm differently depending on how many resets came
        # before (libero_spatial/4, libero_10/3, 8, 9; measured 2026-11-01). Trim the list so every reset matches
        # the first one after construction.
        del self._inner.object_property_initializers[self._n_initializers :]
        self._env.init_state_id = seed  # LeRobot's reset uses initial state init_state_id % 50
        raw, _ = self._env.reset(seed=seed)
        self.t = 0
        self._obs, self._privileged, self._object_geoms = self._convert(raw), None, None  # the reset rebuilt the model
        return copy.deepcopy(self._obs)

    def step(self, action: np.ndarray) -> StepOut:
        raw, reward, terminated, truncated, info = self._env.step(np.asarray(action, dtype=np.float32))
        self.t += 1
        self._privileged = None
        self._obs = self._convert(raw)
        success = bool(info.get("is_success", False))
        done = bool(terminated or truncated) or self.t >= self.max_steps
        return StepOut(copy.deepcopy(self._obs), float(reward), done, success, {"t": self.t})

    def snapshot(self) -> SimState:
        import mujoco

        inner = self._inner
        m, d = inner.sim.model._model, inner.sim.data._data
        mj = np.empty(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(m, d, mj, mujoco.mjtState.mjSTATE_INTEGRATION)
        payload = {
            "key": self._key,
            "mujoco": mj,
            "model": (m.body_pos.copy(), m.body_quat.copy(), m.site_rgba.copy()),
            "env": {k: copy.deepcopy(getattr(inner, k)) for k in ("timestep", "cur_time", "done")},
            "obs_cache": copy.deepcopy(inner._obs_cache),
            "observables": {name: _plain_vars(o) for name, o in inner._observables.items()},
            "grippers": [copy.deepcopy(r.gripper.current_action) for r in inner.robots],
            "controllers": [_plain_vars(r.controller) for r in inner.robots],
            "obs": copy.deepcopy(self._obs),
            # MuJoCo's derived quantities (poses, contacts) lag the state by a substep after a step; a full MjData
            # copy would keep them but reserves ~1.5 GB here (njmax = nconmax = 5000), so keep their readout instead
            "privileged": self.privileged(),
        }
        return SimState(payload, self.t)

    def restore(self, state: SimState) -> Obs:
        import mujoco

        p = state.payload
        if p["key"] != self._key:
            raise ValueError(f"snapshot of task {p['key']} but the env holds {self._key}; reset() to that task first")
        inner = self._inner
        m, d = inner.sim.model._model, inner.sim.data._data
        m.body_pos[:], m.body_quat[:], m.site_rgba[:] = p["model"]
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        mujoco.mj_setState(m, d, p["mujoco"], spec)
        mujoco.mj_forward(m, d)  # derived quantities of the restored state (not of where the sim was before)
        mujoco.mj_setState(m, d, p["mujoco"], spec)  # undo anything forward wrote into the state (warm start)
        _set_vars(inner, p["env"])
        inner._obs_cache = copy.deepcopy(p["obs_cache"])
        for name, values in p["observables"].items():
            _set_vars(inner._observables[name], values)
        for robot, g in zip(inner.robots, p["grippers"], strict=True):
            robot.gripper.current_action = copy.deepcopy(g)
        for robot, values in zip(inner.robots, p["controllers"], strict=True):
            _set_vars(robot.controller, values)
        self.t = state.step
        self._obs, self._privileged = copy.deepcopy(p["obs"]), copy.deepcopy(p["privileged"])
        return copy.deepcopy(self._obs)

    def privileged(self) -> dict[str, Any]:
        """Simulator ground truth for repair programs, never for the student: object and robot poses, BDDL goal.

        Read as LIBERO's success check reads it, without a fresh forward pass (kinematics lag the state by one
        substep after a step). Until the next step after restore(), it repeats what it returned at the snapshot.
        """
        if self._privileged is not None:
            return copy.deepcopy(self._privileged)
        inner = self._inner
        data = inner.sim.data
        robot = inner.robots[0]
        goal = inner.parsed_problem["goal_state"]
        boxes = self._object_boxes()
        return {
            # MuJoCo body frames of movable objects and fixtures; quaternions are (w, x, y, z). boxes: world
            # axis-aligned boxes (k, 2, 3: min corner, max corner) of the object's collision geoms, drawers and doors
            # included; box: the one around all of them
            "objects": {
                name: {"pos": data.body_xpos[bid].copy(), "quat": data.body_xquat[bid].copy(), "boxes": boxes[name], "box": _union(boxes[name])}
                for name, bid in inner.obj_body_id.items()
            },
            # BDDL regions and sites, e.g. "main_table_plate_region"
            "sites": {name: {"pos": data.get_site_xpos(name).copy(), "rotmat": data.get_site_xmat(name).copy()} for name in inner.object_sites_dict},
            # the grip-site frame the OSC controller moves (LeRobot's eef.mat); eef quat in obs is the hand body
            "eef_pos": np.array(robot.controller.ee_pos),
            "eef_rotmat": np.array(robot.controller.ee_ori_mat),
            "gripper_qpos": np.array(data.qpos[robot._ref_gripper_joint_pos_indexes]),
            "joint_pos": np.array(data.qpos[robot._ref_joint_pos_indexes]),
            "goal": [list(g) for g in goal],
            "goal_satisfied": [bool(inner._eval_predicate(g)) for g in goal],
            "success": bool(inner._check_success()),
        }

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
        self._env, self._key, self._obs, self._privileged = None, None, None, None

    # ---- helpers ------------------------------------------------------------------------------------------------

    @property
    def task(self) -> TaskSpec | None:
        return TaskSpec(*self._key, self._instruction) if self._key else None

    def _object_boxes(self) -> dict[str, np.ndarray]:
        inner = self._inner
        m, d = inner.sim.model._model, inner.sim.data._data
        if self._object_geoms is None:  # visual meshes can be much larger than what collides (the bowl's: 16 vs 11 cm)
            owner = {bid: name for name, bid in inner.obj_body_id.items()}
            geoms: dict[str, list[int]] = {name: [] for name in owner.values()}
            for g in range(m.ngeom):
                b = int(m.geom_bodyid[g])
                while b != 0 and b not in owner:
                    b = int(m.body_parentid[b])
                if b in owner and (m.geom_contype[g] or m.geom_conaffinity[g]):
                    geoms[owner[b]].append(g)
            self._object_geoms = {name: np.array(ids, dtype=int) for name, ids in geoms.items()}
        boxes = {}
        for name, ids in self._object_geoms.items():
            rot = d.geom_xmat[ids].reshape(-1, 3, 3)
            centre = d.geom_xpos[ids] + np.einsum("gij,gj->gi", rot, m.geom_aabb[ids, :3])
            half = np.einsum("gij,gj->gi", np.abs(rot), m.geom_aabb[ids, 3:])
            boxes[name] = np.stack([centre - half, centre + half], axis=1)
        return boxes

    @property
    def _inner(self) -> Any:
        """The robosuite environment under LeRobot's LiberoEnv and LIBERO's OffScreenRenderEnv."""
        if self._env is None:
            raise RuntimeError("call reset() first")
        return self._env._env.env

    def _convert(self, raw: dict[str, Any]) -> Obs:
        """Raw LeRobot LIBERO observation -> what lerobot-eval hands the policy preprocessor, as numpy."""
        from lerobot.envs.utils import preprocess_observation

        batch = self._env_pre(preprocess_observation(_batched(raw)))
        obs: Obs = {k: _to_uint8_hwc(batch[k][0]) for k in IMAGE_KEYS}
        obs[STATE_KEY] = batch[STATE_KEY][0].numpy().astype(np.float32)
        obs["task"] = self._instruction
        return obs


def _union(boxes: np.ndarray) -> np.ndarray | None:
    return np.stack([boxes[:, 0].min(0), boxes[:, 1].max(0)]) if len(boxes) else None


def _batched(raw: Any) -> Any:
    """Add the leading env dimension a gym vector env (what lerobot-eval steps) puts on every observation leaf."""
    if isinstance(raw, dict):
        return {k: _batched(v) for k, v in raw.items()}
    return np.asarray(raw)[None]


def _to_uint8_hwc(img: Any) -> np.ndarray:
    """CxHxW float in [0, 1] (exact multiples of 1/255) -> HxWx3 uint8, losslessly."""
    return np.ascontiguousarray((img.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
