"""RETAIN-style scaling of a trained LoRA adapter (src/aprpt/learners/cl/retain.py): every lora_B x ALPHA, no training.

The copy is laid out like a lerobot-train run (DST/checkpoints/<step>/pretrained_model plus the relative `last` link),
so an arm_job3.sh-style job finds an existing adapter at DST/checkpoints/last/pretrained_model, skips training and
only evaluates it. It is built next to DST and renamed into place, so a DST that exists is complete. The adapter's
own adapter_config.json (base checkpoint) and processors are kept; aprpt_adapter.json records alpha, the program, the
source's data, steps and seed, and the source adapter's sha256 and manifest. Add-on A3 (scripts/addons/jobs_a.py
retain) runs it on round 3's primary adapters:

    python scripts/learners/scale_adapter.py --src $DATA_ROOT/outputs/pilot/round3/train/<task>_<p>_s1000 \
        --dst $DATA_ROOT/outputs/pilot/round3x/retain/train/<task>_retain_a0.5_s1000 --alpha 0.5 --program <p>

--src is a training run dir (its checkpoints/last is used) or a pretrained_model dir. DST must not exist.
"""

import argparse
import os
from pathlib import Path

from aprpt.learners.cl.retain import scale_adapter


def source_adapter(src: Path) -> tuple[Path, str]:
    """(pretrained_model dir, step dir name) of a run dir or of a pretrained_model dir."""
    if (src / "adapter_config.json").exists():
        return src, src.resolve().parent.name
    last = src / "checkpoints" / "last"
    if not (last / "pretrained_model" / "adapter_config.json").exists():
        raise SystemExit(f"{src}: neither an adapter dir nor a run with checkpoints/last/pretrained_model")
    return last / "pretrained_model", last.resolve().name


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--dst", type=Path, required=True, help="new run dir")
    p.add_argument("--alpha", type=float, required=True)
    p.add_argument("--program", help="the repair program whose data the source learned from (checked against its dataset)")
    args = p.parse_args()

    adapter, step = source_adapter(args.src)
    if args.dst.exists():
        raise SystemExit(f"{args.dst} exists")
    tmp = args.dst.with_name(f"{args.dst.name}.tmp.{os.getpid()}")
    scale_adapter(adapter, tmp / "checkpoints" / step / "pretrained_model", args.alpha, args.program)
    os.symlink(step, tmp / "checkpoints" / "last")  # relative, as lerobot-train's update_last_checkpoint
    tmp.rename(args.dst)
    print(f"{adapter} x {args.alpha} on lora_B -> {args.dst / 'checkpoints' / step / 'pretrained_model'}")


if __name__ == "__main__":
    main()
