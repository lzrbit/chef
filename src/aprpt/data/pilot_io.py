"""Fingerprint training datasets for the adapter manifest."""

import hashlib
import json
import os
from pathlib import Path

from aprpt.core.types import DatasetRef


def dataset_ref(root: str | os.PathLike[str]) -> DatasetRef:
    """A LeRobot dataset written by build_dataset.py (rounds 1-3) as core.types.DatasetRef. The fingerprint hashes
    the dataset's metadata (meta/**, pilot_summary.json): it changes with the selection, the normalization statistics,
    every episode's length and statistics, and the sidecar. An arm build_dataset.py found not obtainable has no
    dataset: an error."""
    root = Path(root)
    summary_path = root / "pilot_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if summary.get("obtainable") is False:
        raise ValueError(f"{root}: not obtainable ({summary.get('frames')} frames < {summary.get('min_frames')}), no dataset")
    info = json.loads((root / "meta" / "info.json").read_text())
    h = hashlib.sha256()
    for p in sorted(p for p in (root / "meta").rglob("*") if p.is_file()) + ([summary_path] if summary else []):
        data = p.read_bytes()
        h.update(f"{p.relative_to(root).as_posix()}\n{len(data)}\n".encode())
        h.update(data)
    columns: tuple[str, ...] = ()
    if (root / "meta" / "aprpt_frames.parquet").exists():
        import pyarrow.parquet as pq

        columns = tuple(pq.read_schema(root / "meta" / "aprpt_frames.parquet").names)
    return DatasetRef(
        root=str(root),
        fingerprint=h.hexdigest(),
        frames=int(info["total_frames"]),
        episodes=int(info["total_episodes"]),
        pool_frames=int(summary.get("replay_frames") or 0),
        columns=columns,
    )
