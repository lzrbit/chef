"""RETAIN-style weight interpolation for a trained LoRA adapter, post hoc and without training: lora_B x alpha.

Each adapted module computes W = W0 + s * B * A (s = lora_alpha / r), so scaling B by alpha gives
W(alpha) = W0 + alpha * s * B * A = (1 - alpha) * W0 + alpha * (W0 + s * B * A): exactly RETAIN's
theta~ = (1 - alpha) theta_pre + alpha theta_ft (Yadav et al., arXiv 2512.08333, Eq. 2) on the adapted modules, while
every other parameter is the base (v044) in both. That holds for plain LoRA only, so scale_adapter() refuses DoRA,
trained biases and modules_to_save, and the scaled adapter must be evaluated on the base it was trained on (its
adapter_config.json is kept). RETAIN merges the language backbone, which our expert-only LoRA does not touch, so
smaller effects than RETAIN reports are expected.

    scale_adapter(Path(".../checkpoints/last/pretrained_model"), Path(".../retain_a0.5/.../pretrained_model"), 0.5, "guided3")

The copy's manifest aprpt_adapter.json (learner "cl.retain") carries what the source was trained on: program, data
(data.pilot_io's fingerprint), steps and seed, from the source's own manifest or, for a train_lora.sh adapter (round
3), from the train_config.json lerobot-train saved next to it. scripts/learners/scale_adapter.py is the command line
(it lays the copy out as a lerobot-train run).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

ADAPTER_WEIGHTS = "adapter_model.safetensors"


def check_plain_lora(cfg: dict) -> None:
    problems = []
    if cfg.get("peft_type") != "LORA":
        problems.append(f"peft_type {cfg.get('peft_type')}")
    if cfg.get("use_dora"):
        problems.append("DoRA")
    if cfg.get("bias", "none") != "none" or cfg.get("lora_bias"):
        problems.append("trained biases")
    if cfg.get("modules_to_save"):
        problems.append(f"modules_to_save {cfg['modules_to_save']}")
    if problems:
        raise ValueError(f"lora_B x alpha is RETAIN's interpolation only for plain LoRA, not with {', '.join(problems)}")


def source_training(src: Path, manifest: str) -> dict:
    """{program, data, steps, seed} of the run that trained the adapter dir src: its manifest when the shared hook
    trained it, else lerobot-train's train_config.json (train_lora.sh: no program, data from the dataset root)."""
    from aprpt.learners.lerobot_hook import dataset_info

    if (src / manifest).exists():
        m = json.loads((src / manifest).read_text())
        return {"program": m.get("program"), "data": m.get("data"), "steps": m.get("steps"), "seed": m.get("seed")}
    if (src / "train_config.json").exists():
        t = json.loads((src / "train_config.json").read_text())
        ds = t.get("dataset") or {}
        return {"program": None, "data": dataset_info(ds.get("root"), ds.get("repo_id")), "steps": t.get("steps"), "seed": t.get("seed")}
    return {"program": None, "data": None, "steps": None, "seed": None}


def scale_adapter(src: Path, dst: Path, alpha: float, program: str | None = None) -> Path:
    """Copy the adapter dir src (a lerobot-train pretrained_model dir) to the new dir dst with every lora_B tensor
    multiplied by alpha; writes dst/aprpt_adapter.json (learner "cl.retain") and returns dst. program: the repair
    program whose data the source learned from; it must be the arm of the source's dataset when that is known."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    from aprpt.core.ledger import code_version
    from aprpt.learners.lerobot_hook import MANIFEST, SCHEMA

    src, dst = Path(src), Path(dst)
    if not 0 <= alpha <= 1:
        raise ValueError(f"alpha {alpha} outside [0, 1] is extrapolation, not interpolation")
    cfg = json.loads((src / "adapter_config.json").read_text())
    check_plain_lora(cfg)
    trained = source_training(src, MANIFEST)
    arm = (((trained["data"] or {}).get("summary")) or {}).get("arm")
    program = program or trained["program"]
    if program is not None and arm is not None and arm != program:
        raise ValueError(f"{src}: trained on a dataset of arm {arm}, not of the program {program}")
    with safe_open(str(src / ADAPTER_WEIGHTS), framework="pt") as f:
        metadata = f.metadata()
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    scaled = 0
    for key, value in tensors.items():
        if ".lora_B." in key:
            tensors[key] = (value.to(torch.float64) * alpha).to(value.dtype)
            scaled += 1
        elif ".lora_A." not in key:
            raise ValueError(f"{src}: unexpected adapter tensor {key} (not lora_A / lora_B)")
    if not scaled:
        raise ValueError(f"{src}: no lora_B tensors")
    dst.mkdir(parents=True, exist_ok=False)
    for f in src.iterdir():
        if f.is_file() and f.name not in (ADAPTER_WEIGHTS, MANIFEST):
            shutil.copy2(f, dst / f.name)
    save_file(tensors, str(dst / ADAPTER_WEIGHTS), metadata=metadata)
    manifest = {
        "schema": SCHEMA,
        "learner": "cl.retain",
        "learner_cfg": {"alpha": alpha},
        "program": program,
        "inference": {},
        "steps": trained["steps"],  # the source's training; scaling trains nothing
        "seed": trained["seed"],
        "data": trained["data"],
        "source": {
            "adapter": str(src.resolve()),
            "sha256": hashlib.sha256((src / ADAPTER_WEIGHTS).read_bytes()).hexdigest(),
            "manifest": json.loads((src / MANIFEST).read_text()) if (src / MANIFEST).exists() else None,
        },
        "scaled_tensors": scaled,
        "base": cfg.get("base_model_name_or_path"),
        "code_version": code_version(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (dst / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    return dst
