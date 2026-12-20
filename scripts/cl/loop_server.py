"""Resolve the original training sets and full-budget step counts."""
import json
import math
import shlex
from round3 import R as R3
from pathlib import Path

X = R3.with_name("round3x")
KEPT = ("libero_spatial_swap_0", "libero_goal_swap_1", "libero_object_swap_0")


def jobs_of(path: Path):
    for line in path.read_text().splitlines():
        if line.strip():
            yield shlex.split(line)


def dataset(n: str, p: str, data: str) -> Path:
    return {"p": R3 / "datasets" / n / p, "rep20": R3 / "datasets" / n / f"{p}_rep", "mixF": X / "mix" / "datasets" / n / "mixF"}[data]


def full_steps(full: dict, n: str, p: str, data: str, seed: int) -> int:
    return full[(n, {"p": p, "rep20": f"{p}_rep", "mixF": "mixF"}[data], seed)]



def setup() -> tuple[dict, dict, dict]:
    """Derive the original 5-pass budgets from data summaries, without cluster job files."""
    cfg = json.loads((R3 / "config.json").read_text())
    primary = {n: cfg["tasks"][n]["primaries"][0] for n in KEPT}
    full = {}
    for n, p in primary.items():
        frames = cfg["tasks"][n]["frames"]
        for key, name in (("p", p), ("rep20", f"{p}_rep"), ("mixF", "mixF")):
            summary = json.loads((dataset(n, p, key) / "pilot_summary.json").read_text())
            steps = max(200, math.ceil(5 * (frames + summary.get("replay_frames", 0)) / 16))
            for seed in (1000, 2000, 3000, 4000):
                full[(n, name, seed)] = steps
    return cfg, primary, full
