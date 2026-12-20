"""Version 3 repair programs used for the swap experiments.

Both use privileged geometry to intervene after an off-target approach or a misplaced carry.
Retarget3 waits for an attempted placement. Guided3 starts the carry earlier. A triggered
grasp correction closes and lifts, and a placement correction lowers and releases.
Instantiate each program once per branch.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from aprpt.programs.primitives import CLOSE, OPEN, eef, gripper_closed, move_toward, near, pick_place_goal, position

MAX_CORRECTIONS = 4
Z_MAX = 1.28  # highest the hand travels (the student itself goes up to about 1.29 m)
CLEAR = 0.03  # clearance kept above obstacles
# The student's own grasps, measured from its successful rollouts (round-1 collection, screening archives): grip site
# offsets from the centre of the object's box, depth below its top, hand yaw (degrees from the start pose; None:
# keep). "walled": the object stands on a raised surface between walls (a bowl in a drawer), where the student
# turns its hand by about 35 degrees and takes the near rim, so the fingers go down into the corners of the drawer.
GRASPS = {
    "akita_black_bowl": {"open": ([(-0.007, 0.034), (-0.007, -0.034)], 0.029, None), "walled": ([(-0.033, 0.011)], 0.020, 34.5)},
}
DEFAULT_GRASP = ([(0.0, 0.0)], 0.03, None)
HAND_HALF = np.array([0.045, 0.045])  # footprint of the empty hand
RELEASE_GAP = 0.015  # height of the object's bottom above the surface when the fingers open
STAGE_STEPS = 40  # a stage that takes longer gives way to the next
CORRECTION_STEPS = 150
SHIFTS = sorted(((dx, dy) for dx in np.linspace(-0.075, 0.075, 11) for dy in np.linspace(-0.075, 0.075, 11)), key=lambda d: np.hypot(*d))


def _obstacles(p: dict, skip: set[str]) -> np.ndarray:
    """Collision boxes (n, 2, 3) of all objects except the named ones and the objects named sites belong to."""
    boxes = [o["boxes"] for name, o in p["objects"].items() if not any(s == name or s.startswith(name + "_") for s in skip)]
    return np.concatenate(boxes) if boxes else np.zeros((0, 2, 3))


def _hits(boxes: np.ndarray, centre: np.ndarray, half: np.ndarray, above: float) -> np.ndarray:
    """Boxes reaching higher than `above` whose xy overlaps the rectangle centre +- half."""
    lo, hi = centre - half, centre + half
    return boxes[(boxes[:, 1, 2] > above) & np.all(boxes[:, 0, :2] < hi, axis=1) & np.all(boxes[:, 1, :2] > lo, axis=1)]


def _sweep_top(boxes: np.ndarray, path: list[np.ndarray], half: np.ndarray, floor: float) -> float:
    """Highest obstacle under a footprint of half-size `half` moved along the xy polyline `path`."""
    top = floor
    for a, b in zip(path[:-1], path[1:]):
        for t in np.linspace(0.0, 1.0, 12):
            h = _hits(boxes, a + t * (b - a), half, top)
            if len(h):
                top = float(h[:, 1, 2].max())
    return top


def _route(boxes: np.ndarray, a: np.ndarray, b: np.ndarray, half: np.ndarray, floor: float) -> tuple[list[np.ndarray], float]:
    """The straight or an L-shaped xy route from a to b, whichever passes over the lowest obstacles."""
    routes = [[a, b], [a, np.array([b[0], a[1]]), b], [a, np.array([a[0], b[1]]), b]]
    tops = [_sweep_top(boxes, r, half, floor) for r in routes]
    i = int(np.argmin(tops))  # ties keep the straight route
    return routes[i], tops[i]


def _gap(p: dict) -> float:
    q = np.asarray(p["gripper_qpos"], dtype=float)
    return float(q[0] - q[1])


def _yaw(p: dict) -> float:
    """Hand yaw in degrees, 0 in LIBERO's start pose (the grip site frame is turned 90 degrees from the hand's)."""
    r = np.asarray(p["eef_rotmat"], dtype=float)
    return float(np.degrees(np.arctan2(r[1, 0], r[0, 0]))) - 90.0


class Retarget3:
    name = "retarget3"
    early_carry = False

    def __init__(self):
        self.mode: str | None = None
        self.fired = 0
        self.rest: float | None = None  # bottom of the object where it started
        self.zmax = -np.inf  # highest bottom since the object was last picked up

    # ---- watching ----

    def _read(self, env: Any) -> tuple[dict, str, str, dict] | None:
        p = env.privileged()
        goal = pick_place_goal(p)
        if goal is None or p["objects"][goal[0]]["box"] is None:
            return None
        return p, goal[0], goal[1], p["objects"][goal[0]]

    def _support(self, p: dict, obj_n: str, box: np.ndarray) -> float:
        """Top of what is under the object (the table if nothing)."""
        under = _hits(_obstacles(p, {obj_n}), box.mean(0)[:2], (box[1, :2] - box[0, :2]) / 2, -np.inf)
        under = under[under[:, 1, 2] <= box[0, 2] + 0.01]
        return max([self.floor, *under[:, 1, 2]])

    def _held(self, p: dict, obj_n: str, box: np.ndarray) -> bool:
        off_support = box[0, 2] > self._support(p, obj_n, box) + 0.02
        return bool(off_support and near(eef(p), box.mean(0), 0.08, xy_only=True) and _gap(p) < 0.07)

    def trigger(self, obs: Any, env: Any) -> bool:
        r = self._read(env)
        if r is None or self.mode is not None or self.fired >= MAX_CORRECTIONS:
            return False
        p, obj_n, dest_n, o = r
        box, e = o["box"], eef(p)
        if self.rest is None:
            self.rest = float(box[0, 2])
            # table height: most objects stand on it (a few fixtures reach below it, others start in drawers)
            self.floor = float(np.median([ob["box"][0, 2] for ob in p["objects"].values() if ob["box"] is not None]))
            self.place_xy, self.surface = self._placement(p, obj_n, dest_n)
        centre, bottom = box.mean(0), float(box[0, 2])
        if self._held(p, obj_n, box):
            self.zmax = max(self.zmax, bottom)
            over_dest = near(centre, self.place_xy, 0.06, xy_only=True) or near(centre, position(p, dest_n), 0.06, xy_only=True)
            if not over_dest:
                if self.early_carry:
                    return self._start("place")
                setting_down = bottom < self.zmax - 0.015 and bottom - self._support(p, obj_n, box) < 0.05
                if setting_down:
                    return self._start("place")
            return False
        self.zmax = -np.inf
        going_down = e[2] < box[1, 2] + 0.04 or gripper_closed(p)
        if bottom < self.rest + 0.03 and going_down and not near(e, o["pos"], 0.05, xy_only=True):
            return self._start("grasp")
        return False

    def _placement(self, p: dict, obj_n: str, dest_n: str) -> tuple[np.ndarray, float]:
        """Where the object's centre goes, and the surface it lands on: the destination's centre, moved by up to
        7.5 cm if the object would overlap something standing up there (the wine rack beside the stove)."""
        box = p["objects"][obj_n]["box"]
        half = (box[1, :2] - box[0, :2]) / 2 + 0.01
        if dest_n in p["objects"]:
            d = p["objects"][dest_n]["box"]
            centre, surface = d.mean(0)[:2], float(d[1, 2])
        else:  # a region: lands on the parts of its object that lie flat around it (a stove's plate, not basket walls)
            site = position(p, dest_n)
            centre, surface = site[:2], float(site[2])
            parent = [b for n, ob in p["objects"].items() if dest_n.startswith(n + "_") for b in ob["boxes"]]
            flat = [b for b in parent if b[1, 2] < surface + 0.05 and len(_hits(b[None], centre, half, -np.inf))]
            surface = max([surface, *(float(b[1, 2]) for b in flat)])
        boxes = _obstacles(p, {obj_n, dest_n})
        for d in SHIFTS:
            if not len(_hits(boxes, centre + np.array(d), half, surface + 0.005)):
                return centre + np.array(d), surface
        return centre, surface

    def _start(self, mode: str) -> bool:
        self.mode, self.stage, self.waypoints, self.stage_steps, self.steps, self.yaw = mode, "plan", [], 0, 0, None
        self.fired += 1
        return True

    # ---- correcting ----

    def act(self, obs: Any, env: Any) -> np.ndarray | None:
        r = self._read(env)
        if r is None or self.mode is None:
            return None
        p, obj_n, dest_n, o = r
        self.steps += 1
        if self.steps > CORRECTION_STEPS:
            return self._hand_back()
        if self.stage == "plan":
            (self._plan_grasp if self.mode == "grasp" else self._plan_place)(p, obj_n, dest_n, o)
        return (self._grasp if self.mode == "grasp" else self._place)(p, obj_n, o)

    def _next(self, stage: str) -> None:
        self.stage, self.stage_steps, self.last = stage, 0, None

    def _go(self, p: dict, target: np.ndarray, grip: float, tol: float) -> np.ndarray | None:
        """Step toward target; None once there, or when the stage has run out of steps or stopped moving."""
        self.stage_steps += 1
        e = eef(p)
        stalled = self.last is not None and np.linalg.norm(e - self.last) < 0.0005 and self.stage_steps > 5
        self.last = e
        if near(e, target, tol) or self.stage_steps > STAGE_STEPS or stalled:
            return None
        return self._turning(p, move_toward(p, target, grip, speed=0.5))

    def _turning(self, p: dict, action: np.ndarray) -> np.ndarray:
        """Add the rotation toward the grasp's yaw, if it has one (about 3 degrees per step at 0.5)."""
        if self.mode == "grasp" and self.yaw is not None:
            action[5] = np.clip(((self.yaw - _yaw(p) + 180.0) % 360.0 - 180.0) / 10.0, -0.8, 0.8)
        return action

    def _plan_grasp(self, p: dict, obj_n: str, dest_n: str, o: dict) -> None:
        e, box = eef(p), o["box"]
        centre, top = box.mean(0)[:2], float(box[1, 2])
        walls = _hits(_obstacles(p, {obj_n}), centre, (box[1, :2] - box[0, :2]) / 2 + 0.02, top - 0.01)
        context = "walled" if self._support(p, obj_n, box) > self.floor + 0.03 and len(walls) else "open"
        options, depth, self.yaw = GRASPS.get(obj_n.rsplit("_", 1)[0], {}).get(context, DEFAULT_GRASP)
        self.target_xy = min((centre + np.array(d) for d in options), key=lambda g: np.linalg.norm(g - e[:2]))
        self.grasp_offset = self.target_xy - centre
        self.grasp_z = top - depth
        route, path_top = _route(_obstacles(p, {obj_n}), e[:2], self.target_xy, HAND_HALF, self.floor)
        self.z_travel = min(max(path_top + CLEAR, top + 0.05, float(e[2])), Z_MAX)
        self.waypoints = list(route[1:-1])
        self._next("rise")

    def _grasp(self, p: dict, obj_n: str, o: dict) -> np.ndarray | None:
        e = eef(p)
        target_xy = o["box"].mean(0)[:2] + self.grasp_offset  # follow the object if it moves
        if self.stage == "rise":
            a = self._go(p, np.array([e[0], e[1], self.z_travel]), OPEN, 0.015)
            if a is not None:
                return a
            self._next("move")
        if self.stage == "move":
            wp = self.waypoints[0] if self.waypoints else target_xy
            a = self._go(p, np.array([wp[0], wp[1], self.z_travel]), OPEN, 0.015)
            if a is not None:
                return a
            if self.waypoints:
                self.waypoints.pop(0)
                self._next("move")
                return self._grasp(p, obj_n, o)
            self._next("turn")
        if self.stage == "turn":
            self.stage_steps += 1
            if self.yaw is not None and abs((self.yaw - _yaw(p) + 180.0) % 360.0 - 180.0) > 3.0 and self.stage_steps <= 20:
                return self._turning(p, move_toward(p, np.array([target_xy[0], target_xy[1], self.z_travel]), OPEN, speed=0.5))
            self._next("descend")
        if self.stage == "descend":
            a = self._go(p, np.array([target_xy[0], target_xy[1], self.grasp_z]), OPEN, 0.006)
            if a is not None:
                return a
            self._next("close")
            self.gaps = []
        if self.stage == "close":
            self.gaps.append(_gap(p))
            if len(self.gaps) < 18 and not (len(self.gaps) > 5 and abs(self.gaps[-1] - self.gaps[-3]) < 0.0005):
                return np.array([0, 0, 0, 0, 0, 0, CLOSE], dtype=np.float32)
            box = o["box"]
            hang = float(e[2] - box[0, 2])
            local = _sweep_top(_obstacles(p, {obj_n}), [box.mean(0)[:2]] * 2, (box[1, :2] - box[0, :2]) / 2, self.floor)
            self.z_lift = min(max(self.grasp_z + 0.08, local + hang + CLEAR), Z_MAX)
            self._next("lift")
        a = self._go(p, np.array([e[0], e[1], self.z_lift]), CLOSE, 0.015)
        return a if a is not None else self._hand_back()

    def _plan_place(self, p: dict, obj_n: str, dest_n: str, o: dict) -> None:
        e, box = eef(p), o["box"]
        centre = box.mean(0)[:2]
        self.hang = float(e[2] - box[0, 2])
        self.offset = e[:2] - centre  # hand relative to the object's centre, kept while carrying
        half = (box[1, :2] - box[0, :2]) / 2 + 0.01
        route, top = _route(_obstacles(p, {obj_n}), centre, self.place_xy, half, self.floor)  # over basket walls too
        self.release_z = self.surface + self.hang + RELEASE_GAP
        self.z_travel = min(max(top + self.hang + CLEAR, self.release_z, float(e[2])), Z_MAX)
        self.waypoints = [w + self.offset for w in route[1:]]
        self._next("rise")

    def _place(self, p: dict, obj_n: str, o: dict) -> np.ndarray | None:
        e, box = eef(p), o["box"]
        # dropped it: the hand moves on without it (a bowl held by the rim can hang 12 cm down and swing)
        if self.stage in ("rise", "move") and (e[2] - box[0, 2] > self.hang + 0.04 or not near(e, box.mean(0), 0.15, xy_only=True)):
            return self._hand_back()
        if self.stage == "rise":
            a = self._go(p, np.array([e[0], e[1], self.z_travel]), CLOSE, 0.015)
            if a is not None:
                return a
            self._next("move")
        if self.stage == "move":
            wp = self.waypoints[0]
            a = self._go(p, np.array([wp[0], wp[1], self.z_travel]), CLOSE, 0.015)
            if a is not None:
                return a
            if len(self.waypoints) > 1:
                self.waypoints.pop(0)
                self._next("move")
                return self._place(p, obj_n, o)
            self._next("lower")
        if self.stage == "lower":
            wp = self.waypoints[0]
            a = self._go(p, np.array([wp[0], wp[1], self.release_z]), CLOSE, 0.008)
            if a is not None:
                return a
            self._next("open")
        if self.stage == "open":
            self.stage_steps += 1
            if self.stage_steps <= 8:
                return np.array([0, 0, 0, 0, 0, 0, OPEN], dtype=np.float32)
            self._next("retreat")
            self.retreat_z = float(e[2]) + 0.06
        a = self._go(p, np.array([e[0], e[1], self.retreat_z]), OPEN, 0.01)
        return a if a is not None else self._hand_back()

    def _hand_back(self) -> None:
        self.mode = None
        return None


class Guided3(Retarget3):
    name = "guided3"
    early_carry = True


PROGRAMS = {"retarget3": Retarget3, "guided3": Guided3}
