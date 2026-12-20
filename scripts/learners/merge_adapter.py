#!/usr/bin/env python3
"""Merge a LoRA adapter into its base π0.5 checkpoint: the next stage's base in a task sequence (the supplementary protocol
S2). The output is a LeRobot checkpoint like v044's directory: train_cfg.sh takes it as BASE (5th argument), so the
next stage's KL reference (adapter disabled) and RETAIN scaling (lora_B only) are relative to it, as S2 wants.

    python scripts/learners/merge_adapter.py --adapter RUN_OR_PRETRAINED_MODEL --out OUT [--base BASE] [--check 8]

--base defaults to the base the adapter's adapter_config.json names (it must be that one). The base directory's
other files (processors with v044's normalization statistics, README) are copied; config.json and model.safetensors
come from the merged policy, cast back to the base file's dtypes. Before writing, --check LoRA layers (all if 0) are
compared: merged weight == base weight + PEFT's delta (lora_B @ lora_A * scaling); afterwards the written file is
loaded back with pi05.check_loaded. Built in OUT.tmp and renamed, so an OUT that exists is complete; aprpt_merge.json
records the base, the adapter and its manifest. CPU is enough (CUDA_VISIBLE_DEVICES= ; about 15 GB of memory).
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch


def adapter_dir(p: Path) -> Path:
    if (p / "adapter_config.json").exists():
        return p
    q = p / "checkpoints" / "last" / "pretrained_model"
    if (q / "adapter_config.json").exists():
        return q
    raise SystemExit(f"{p}: neither an adapter dir nor a run with checkpoints/last/pretrained_model")


def sha256(f: Path) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", type=Path, default=None)
    ap.add_argument("--check", type=int, default=8, help="LoRA layers to compare before writing (0: all)")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from peft import PeftModel
    from peft.tuners.lora import LoraLayer
    from safetensors import safe_open

    from aprpt.policies.pi05 import adapter_base, check_loaded

    ad = adapter_dir(a.adapter)
    named = adapter_base(ad)
    base = a.base or named
    if (base / "model.safetensors").resolve() != (named / "model.safetensors").resolve():
        raise SystemExit(f"{ad} was trained on {named}, not on {base}")
    config = PreTrainedConfig.from_pretrained(base)
    config.device = "cpu"
    policy = PI05Policy.from_pretrained(base, config=config)
    check_loaded(policy, base / "model.safetensors")
    with safe_open(str(base / "model.safetensors"), framework="pt") as f:
        dtypes = {k: f.get_slice(k).get_dtype() for k in f.keys()}
    peft = PeftModel.from_pretrained(policy, str(ad))
    layers = [(n, m) for n, m in peft.named_modules() if isinstance(m, LoraLayer) and "default" in m.lora_A]
    if not layers:
        raise SystemExit(f"{ad}: no LoRA layer found")
    pick = layers if a.check == 0 else layers[:: max(1, len(layers) // a.check)][: a.check]
    want = {n: (m.get_base_layer().weight.detach().float() + m.get_delta_weight("default").float()).clone() for n, m in pick}
    merged = peft.merge_and_unload()
    mods = dict(merged.named_modules())
    worst = 0.0
    for n, w in want.items():
        key = n.replace("base_model.model.", "", 1)
        got = mods[key].weight.detach().float()
        worst = max(worst, float((got - w).abs().max()))
    tol = 1e-2  # bf16 rounding of the merged weight
    if worst > tol:
        raise SystemExit(f"merged weights differ from base + delta by {worst:g} (> {tol})")
    tmp = a.out.with_name(a.out.name + ".tmp")
    if tmp.exists():
        raise SystemExit(f"{tmp} exists, inspect the incomplete merge before restarting")
    tmp.mkdir(parents=True)
    for f in base.iterdir():
        if f.is_file() and f.name not in ("model.safetensors", "config.json"):
            shutil.copy2(f, tmp / f.name)
    merged.save_pretrained(str(tmp))
    # keep the base file's dtypes (save_pretrained writes the in-memory ones)
    from safetensors.torch import load_file, save_file

    sd = load_file(str(tmp / "model.safetensors"))
    tdt = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    for k, v in sd.items():
        d = dtypes.get(k) or dtypes.get(k.removeprefix("model."))
        if d in tdt and v.dtype != tdt[d]:
            sd[k] = v.to(tdt[d])
    save_file(sd, str(tmp / "model.safetensors"), metadata={"format": "pt"})
    back = PI05Policy.from_pretrained(tmp, config=PreTrainedConfig.from_pretrained(tmp))
    check_loaded(back, tmp / "model.safetensors")
    # the merge ran with device "cpu"; the saved config must keep the base's, or a later stage trains on the CPU
    # (12-01: S2 stage 2 trained from such a merge at ~2500 s a step)
    cj = json.loads((tmp / "config.json").read_text())
    cj["device"] = json.loads((base / "config.json").read_text()).get("device", "cuda")
    (tmp / "config.json").write_text(json.dumps(cj, indent=4) + "\n")
    man = ad / "aprpt_adapter.json"
    rec = {"base": str(base), "adapter": str(ad), "adapter_sha256": sha256(ad / "adapter_model.safetensors"),
           "adapter_manifest": json.loads(man.read_text()) if man.exists() else None,
           "lora_layers": len(layers), "checked": len(pick), "max_abs_diff": worst}
    (tmp / "aprpt_merge.json").write_text(json.dumps(rec, indent=1) + "\n")
    tmp.rename(a.out)
    print(json.dumps({k: rec[k] for k in ("lora_layers", "checked", "max_abs_diff")}), "->", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
