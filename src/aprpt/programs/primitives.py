"""Primitive API that repair programs are written against: privileged state in, LIBERO actions out.

Functions take `p`, one reading of LiberoSuiteEnv.privileged() (read it once per step). LIBERO's arm runs an OSC
controller in delta mode: action[:3] in [-1, 1] moves the grip site by up to 5 cm per control step, action[3:6]
rotates by up to 0.5 rad (all zeros keeps the current goal orientation), action[6] is -1 open / +1 close.
Positions are world-frame metres.
"""

from __future__ import annotations

from typing import Any

import numpy as np

POS_SCALE = 0.05  # metres per unit of action[:3] (OSC output_max)
OPEN, CLOSE = -1.0, 1.0


def eef(p: dict[str, Any]) -> np.ndarray:
    return np.asarray(p["eef_pos"], dtype=float)


def position(p: dict[str, Any], name: str) -> np.ndarray:
    """World position of an object, fixture or BDDL region / site by name."""
    if name in p["objects"]:
        return np.asarray(p["objects"][name]["pos"], dtype=float)
    if name in p["sites"]:
        return np.asarray(p["sites"][name]["pos"], dtype=float)
    raise KeyError(f"{name!r} is neither an object nor a site; objects: {sorted(p['objects'])}")


def gripper_closed(p: dict[str, Any]) -> bool:
    """Fingers nearly shut (Panda finger qpos about +-0.04 open, 0 closed)."""
    q = np.asarray(p["gripper_qpos"], dtype=float)
    return float(q[0] - q[1]) < 0.01


def move_toward(p: dict[str, Any], target: np.ndarray, gripper: float, speed: float = 0.6) -> np.ndarray:
    """One action moving the grip site toward target: proportional, each axis capped at speed."""
    action = np.zeros(7, dtype=np.float32)
    action[:3] = np.clip((np.asarray(target, dtype=float) - eef(p)) / POS_SCALE, -speed, speed)
    action[6] = gripper
    return action


def near(a: np.ndarray, b: np.ndarray, tol: float, xy_only: bool = False) -> bool:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if xy_only:
        a, b = a[:2], b[:2]
    return bool(np.linalg.norm(a - b) < tol)


def pick_place_goal(p: dict[str, Any]) -> tuple[str, str] | None:
    """(object, destination) of a single on/in goal, e.g. ("akita_black_bowl_1", "plate_1"); None otherwise."""
    goal = p["goal"]
    if len(goal) != 1 or goal[0][0] not in ("on", "in") or len(goal[0]) != 3:
        return None
    return goal[0][1], goal[0][2]
