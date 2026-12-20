#!/usr/bin/env python3
"""S2 check before the sequences run (the supplementary protocol 2.x): a merged checkpoint (merge_adapter.py) acts like its
base + adapter. For each (suite, task, seed) the env is reset, then each policy is reset with the same seed (same
flow-matching noise) and asked for one action chunk on the same observation. Prints the largest |merged - adapted|
next to |adapted - base| (the adapter's own effect), so the merge error is read against the size of what it merges.

    CUDA_VISIBLE_DEVICES=<n> python scripts/supp/check_merge.py --base V044 --adapter AD --merged OUT \
        --pairs libero_spatial_swap_wide_dev:0 --seeds 1150 1151 1152
"""
import argparse
import gc
import json
import sys

import numpy as np


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--merged", required=True)
    ap.add_argument("--pairs", nargs="+", required=True, help="suite:task")
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    a = ap.parse_args(argv)
    import torch

    from aprpt.core.registry import build
    from aprpt.core.types import CkptRef, TaskSpec

    env = build("env", "libero")
    items = []
    for pair in a.pairs:
        s, t = pair.rsplit(":", 1)
        for seed in a.seeds:
            task = TaskSpec(s, int(t))
            items.append((pair, seed, env.reset(task, seed)))
    out = {}
    for name, ref in (("base", CkptRef(a.base, None)), ("adapted", CkptRef(a.base, a.adapter)),
                      ("merged", CkptRef(a.merged, None))):
        pol = build("policy", "pi05", ckpt=ref)
        chunks = []
        for _, seed, obs in items:
            pol.reset(seed)
            chunks.append(pol.act(obs))
        out[name] = np.stack(chunks)
        del pol
        gc.collect()
        torch.cuda.empty_cache()
    merge_err = np.abs(out["merged"] - out["adapted"])
    effect = np.abs(out["adapted"] - out["base"])
    rec = {"n_obs": len(items), "merge_err_max": float(merge_err.max()), "merge_err_mean": float(merge_err.mean()),
           "adapter_effect_max": float(effect.max()), "adapter_effect_mean": float(effect.mean()),
           "ratio_mean": float(merge_err.mean() / max(effect.mean(), 1e-12))}
    print(json.dumps(rec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
