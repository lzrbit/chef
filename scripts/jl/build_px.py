#!/usr/bin/env python3
"""jl2's "+ takeover data" ablation dataset (the main protocol amendment 2): half the frames from the dataset the
chosen config trains on (repair data p, or p plus replay, or mixF) and half from the pseudo-expert takeover data,
as one LeRobot training dataset with as many frames as the first one (frame-matched, like round 3's mixF).

    python scripts/jl/build_px.py --base DATASET --ext TAKEOVER_DATASET --out OUT

Episodes are taken whole, alternating base / takeover, each side until it has F/2
frames (its last episode may pass that); if one side runs out, the other fills the rest of F. Each side's episodes
are visited even positions first, then odd ones (stored order), so a half spreads over the whole dataset: rep20's
replay episodes and every layout are drawn in about their share, wherever the writer put them. Frames are copied as
stored (PNG bytes decoded to the same uint8 images, state and action unchanged); meta/stats.json takes v044's
normalization statistics, as build_dataset.py does; pilot_summary.json names the arm "mix:<base arm>+<ext arm>".
"""
import argparse
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pilot"))
import build_dataset as bd  # noqa: E402

IMAGES = ("observation.images.image", "observation.images.image2")


def episodes(root: Path) -> list[list[dict]]:
    """The dataset's episodes in episode_index order, each a list of rows in frame order."""
    eps = defaultdict(list)
    for f in sorted((root / "data").glob("*/*.parquet")):
        for r in pq.read_table(f).to_pylist():
            eps[r["episode_index"]].append(r)
    return [sorted(eps[k], key=lambda r: r["frame_index"]) for k in sorted(eps)]


def pick(a: list, b: list, frames: int) -> list[tuple[str, list]]:
    half, out, got = frames / 2, [], {"base": 0, "ext": 0}
    left = {"base": list(a[0::2]) + list(a[1::2]), "ext": list(b[0::2]) + list(b[1::2])}
    for wants in (lambda s: got[s] < half, lambda s: got["base"] + got["ext"] < frames):
        while any(wants(s) and left[s] for s in left):
            for s in ("base", "ext"):
                if wants(s) and left[s]:
                    ep = left[s].pop(0)
                    out.append((s, ep))
                    got[s] += len(ep)
    return out


def image(cell: dict, root: Path, key: str) -> np.ndarray:
    raw = cell["bytes"] if cell.get("bytes") is not None else (root / "images" / key / cell["path"]).read_bytes()
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--ext", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stats-from", type=Path, default=bd.V044)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    sb, se = (json.loads((d / "pilot_summary.json").read_text()) for d in (a.base, a.ext))
    if sb.get("instruction") != se.get("instruction"):
        raise SystemExit(f"instructions differ: {sb.get('instruction')!r} vs {se.get('instruction')!r}")
    eb, ee = episodes(a.base), episodes(a.ext)
    frames = sum(map(len, eb))
    picked = pick(eb, ee, frames)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    bd.skip_image_stats()
    ds = LeRobotDataset.create(repo_id=f"local/{a.out.name}", root=a.out, fps=10, features=bd.FEATURES, robot_type="panda",
                               use_videos=False, image_writer_threads=8)
    share = {"base": [0, 0], "ext": [0, 0]}
    for side, ep in picked:
        root = a.base if side == "base" else a.ext
        for r in ep:
            ds.add_frame({**{k: image(r[k], root, k) for k in IMAGES},
                          "observation.state": np.asarray(r["observation.state"], np.float32),
                          "action": np.asarray(r["action"], np.float32), "task": sb["instruction"]})
        ds.save_episode()
        share[side][0] += 1
        share[side][1] += len(ep)
    ds.finalize()
    stats_path = a.out / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text())
    for feature, values in bd.checkpoint_stats(a.stats_from).items():
        if feature in stats:
            stats[feature].update(values)
    stats_path.write_text(json.dumps(stats, indent=2))
    total = share["base"][1] + share["ext"][1]
    summary = {"arm": f"mix:{sb.get('arm')}+{se.get('arm')}", "episodes": share["base"][0] + share["ext"][0], "frames": total,
               "target_frames": frames, "repair_frames": total, "instruction": sb["instruction"], "stats_from": str(a.stats_from),
               "obtainable": True, "replay": None, "replay_frames": 0, "replay_episodes": 0,
               "mix": {"base": {"dataset": str(a.base), "episodes": share["base"][0], "frames": share["base"][1]},
                       "ext": {"dataset": str(a.ext), "episodes": share["ext"][0], "frames": share["ext"][1]},
                       "balanced": min(share["base"][1], share["ext"][1]) >= frames / 2}}
    bd.write_json(a.out / "pilot_summary.json", summary)
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
