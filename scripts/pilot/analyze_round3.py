"""Validate FM results and compute paired adapter-minus-base changes on a retention tier."""

import collections
import json
from pathlib import Path

import numpy as np

from stats3 import rng_for


def fm_file(f: Path, fingerprint: str, task: str | None, tag: str, ref: dict | None = None) -> tuple[dict | None, str, dict]:
    """({(suite, task_id, episode, frame): loss}, "", head) of one FM result file, or (None, why, head) when it is not
    used: not readable, another probe set's fingerprint, task / tag fields other than its path's, a script or versions
    other than ref's (v044.json's: every result of one setup; the adapter's own sha256 is not checked), or malformed
    samples. head: the file's script_sha256 and versions ({} when it is not a readable JSON object)."""
    try:
        r = json.loads(f.read_text())
    except (OSError, ValueError):
        return None, "unreadable", {}
    if not isinstance(r, dict):
        return None, "not a JSON object", {}
    head = {"script_sha256": r.get("script_sha256"), "versions": r.get("versions")}
    if r.get("probe_fingerprint") != fingerprint:
        return None, "probe fingerprint mismatch", head
    if r.get("task") != task or r.get("tag") != tag:
        return None, f"task / tag is {r.get('task')!r} / {r.get('tag')!r}, inconsistent with path", head
    other = [what for k, what in (("script_sha256", "script"), ("versions", "versions")) if ref is not None and head[k] != ref[k]]
    if other:
        return None, " and ".join(other) + " differ from v044.json", head
    out: dict = {}
    try:
        for suite, task_id, episode, frame, loss in r["samples"]:
            key = (suite, task_id, episode, frame)
            if key in out or not np.isfinite(loss):
                return None, f"sample {list(key)} {'duplicated' if key in out else 'loss is not finite'}", head
            out[key] = float(loss)
    except (KeyError, TypeError, ValueError):
        return None, "malformed samples", head
    return out, "", head


def fm_delta(la: dict, lv: dict, tier: set, name: str) -> dict:
    """Mean of L(adapter) - L(v044) over the probe samples of the tier's tasks that both hold, with the interval of a
    cluster bootstrap over the demonstrations (B = 10000, generator seeded from the name)."""
    keys = sorted(k for k in la if (k[0], k[1]) in tier and k in lv)
    if not keys:
        return {"n": 0}
    sums: dict = collections.defaultdict(float)
    counts: collections.Counter = collections.Counter()
    for k in keys:
        sums[k[:3]] += la[k] - lv[k]
        counts[k[:3]] += 1
    demos = sorted(sums)
    s, c = np.array([sums[d] for d in demos]), np.array([counts[d] for d in demos])
    est = float(s.sum() / c.sum())
    pick = rng_for(name).integers(0, len(demos), (10000, len(demos)))
    var = float(np.var(s[pick].sum(1) / c[pick].sum(1)))
    half = 1.96 * float(np.sqrt(var))
    return {"n": len(keys), "demos": len(demos), "est": est, "lo": est - half, "hi": est + half, "var": var}
