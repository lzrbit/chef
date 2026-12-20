"""Keep exactly the requested checkpoints of a LeRobot training run (called at the end of scripts/agent/train_cfg.sh).

    python scripts/agent/prune_ckpts.py OUT_DIR STEPS SAVE_STEPS [--hp JSON]

LeRobot's --save_freq only saves at a fixed interval, so train_cfg.sh trains with save_freq = gcd(SAVE_STEPS) and this
script then (1) deletes every checkpoints/<step>/ directory whose step is not in SAVE_STEPS, (2) removes training_state
(the ~108 MB optimizer state) from the kept intermediate checkpoints, keeping the final (step == STEPS) one complete,
(3) checks that checkpoints/last resolves to the step-STEPS checkpoint and that every kept checkpoint's
aprpt_adapter.json says step == its directory name, and (4) with --hp, writes that JSON object as "hyperparameters"
into every kept checkpoint's aprpt_adapter.json. Any check failure exits non-zero (nothing is partially "fixed").
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from functools import reduce
from pathlib import Path


def parse_save_steps(text: str, steps: int) -> list[int]:
    """Comma list -> sorted ints; must be distinct, in (0, STEPS], strictly increasing as given, and include STEPS."""
    try:
        vals = [int(x) for x in text.split(",") if x.strip()]
    except ValueError as e:
        raise SystemExit(f"SAVE_STEPS must be a comma list of ints, got {text!r}: {e}")
    if not vals:
        raise SystemExit("SAVE_STEPS is empty")
    if vals != sorted(vals) or len(set(vals)) != len(vals):
        raise SystemExit(f"SAVE_STEPS must be strictly increasing: {vals}")
    if vals[0] < 1 or vals[-1] > steps:
        raise SystemExit(f"SAVE_STEPS must lie in [1, STEPS={steps}]: {vals}")
    if steps not in vals:
        raise SystemExit(f"SAVE_STEPS must include STEPS={steps}: {vals}")
    return vals


def save_freq(save_steps: list[int]) -> int:
    """The fixed interval LeRobot must save at so that every requested step is hit."""
    return reduce(math.gcd, save_steps)


def prune(out_dir: Path, steps: int, save_steps: list[int], hp: dict | None = None) -> dict:
    ck = out_dir / "checkpoints"
    if not ck.is_dir():
        raise SystemExit(f"{ck} missing")
    keep = {f"{s:06d}" for s in save_steps}
    final = ck / f"{steps:06d}"
    removed: list[str] = []
    for d in sorted(p for p in ck.iterdir() if p.is_dir() and not p.is_symlink() and p.name.isdigit()):
        if d.name not in keep:
            shutil.rmtree(d)
            removed.append(d.name)
    for name in sorted(keep):
        d = ck / name
        adapter = d / "pretrained_model"
        if not (adapter / "adapter_model.safetensors").exists():
            raise SystemExit(f"checkpoint {name} has no adapter_model.safetensors")
        mp = adapter / "aprpt_adapter.json"
        if not mp.exists():
            raise SystemExit(f"checkpoint {name} has no aprpt_adapter.json")
        m = json.loads(mp.read_text())
        if m.get("step") != int(name):
            raise SystemExit(f"checkpoint {name}: aprpt_adapter.json says step {m.get('step')}")
        if d != final:
            ts = d / "training_state"
            if ts.exists():
                shutil.rmtree(ts)
        if hp is not None:
            m["hyperparameters"] = hp
            mp.write_text(json.dumps(m, indent=1))
    last = ck / "last"
    if not last.exists() or last.resolve() != final.resolve():
        raise SystemExit(f"checkpoints/last is not the step-{steps} checkpoint (-> {last.resolve() if last.exists() else None})")
    kept = sorted(int(p.name) for p in ck.iterdir() if p.is_dir() and not p.is_symlink() and p.name.isdigit())
    if kept != save_steps:
        raise SystemExit(f"kept checkpoints {kept} != SAVE_STEPS {save_steps}")
    return {"kept": kept, "removed": removed}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out_dir", type=Path)
    p.add_argument("steps", type=int)
    p.add_argument("save_steps")
    p.add_argument("--hp", default=None, help="JSON object written as 'hyperparameters' into every kept checkpoint's aprpt_adapter.json")
    p.add_argument("--freq-only", action="store_true", help="print gcd(SAVE_STEPS) and exit (used before training)")
    a = p.parse_args(argv)
    ss = parse_save_steps(a.save_steps, a.steps)
    if a.freq_only:
        print(save_freq(ss))
        return 0
    r = prune(a.out_dir, a.steps, ss, json.loads(a.hp) if a.hp else None)
    print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
