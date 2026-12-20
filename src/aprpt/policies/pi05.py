"""LeRobot pi0.5 as the student: from a LeRobot checkpoint, or from openpi PyTorch weights plus dataset statistics.

act(obs) runs lerobot-eval's per-step pipeline on one observation from aprpt.envs, which has already applied the
environment processor: numpy -> batched tensors as preprocess_observation makes them -> policy preprocessor
(normalize, put the discretized state into the prompt, tokenize, move to the device) -> predict_action_chunk ->
postprocessor (unnormalize) -> the first n_action_steps actions, as a (n_action_steps, 7) numpy chunk.

Checkpoint layouts (CkptRef.path):
- LeRobot: config.json with "type": "pi05" plus the saved policy_preprocessor / policy_postprocessor;
- openpi PyTorch weights (e.g. pi05_base_openpi_pytorch): no LeRobot config and no statistics, so PI05Config is
  built from the features of `dataset` (a LeRobot dataset root) and normalization uses its meta/stats.json.
CkptRef.adapter is a LoRA dir saved by lerobot-train with --peft (adapter_model.safetensors, adapter_config.json,
config.json, processors); its config and processors replace the base's, as in LeRobot's make_policy.

n_action_steps defaults to the checkpoint's own (50 for pi05_libero_finetuned_v044, which is what its model card
evaluates with). As in lerobot-eval, TF32 matmuls are on. The flow-matching noise comes from the policy's own
generator: reset(seed) re-seeds it from (policy seed, episode seed), so an episode's noise does not depend on what
ran before it, and two checkpoints evaluated on the same seeds see the same noise (paired comparisons).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from aprpt import paths
from aprpt.core.registry import register
from aprpt.core.types import ActionChunk, CkptRef, Obs

DEFAULT_DATASET = paths.DATASETS / "libero_lerobot"


def is_lerobot_checkpoint(path: Path) -> bool:
    cfg = path / "config.json"
    return cfg.exists() and json.loads(cfg.read_text()).get("type") == "pi05"


@register("policy", "pi05")
class Pi05Policy:
    def __init__(
        self,
        ckpt: CkptRef,
        dataset: str | None = None,
        n_action_steps: int | None = None,
        device: str = "cuda",
        seed: int | None = 0,
        num_inference_steps: int | None = None,
        tf32: bool = True,
    ):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy

        path = Path(ckpt.path)
        adapter = Path(ckpt.adapter) if ckpt.adapter else None
        if adapter is None and (path / "adapter_config.json").exists() and not (path / "model.safetensors").exists():
            path, adapter = adapter_base(path), path  # a lerobot-train --peft output passed as the checkpoint
        if adapter is not None:
            base = adapter_base(adapter)
            if base.exists() and os.path.realpath(base / "model.safetensors") != os.path.realpath(path / "model.safetensors"):
                raise ValueError(f"adapter {adapter} was trained on {base}, not on {path}")
        # config and processors come from the adapter dir when there is one, else from a LeRobot base checkpoint
        saved = next((p for p in (adapter, path) if p is not None and is_lerobot_checkpoint(p)), None)
        if saved is not None:
            config, stats = PreTrainedConfig.from_pretrained(saved), None
        else:
            config, stats = openpi_config(Path(dataset) if dataset else DEFAULT_DATASET)
        if n_action_steps:
            if not 0 < n_action_steps <= config.chunk_size:
                raise ValueError(f"n_action_steps {n_action_steps} must be in 1..chunk_size ({config.chunk_size})")
            config.n_action_steps = n_action_steps
        config.device = device
        config.compile_model = False  # inference only; compiling costs minutes per process
        config.gradient_checkpointing = False
        if num_inference_steps:
            config.num_inference_steps = num_inference_steps
        if tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

        self.policy = PI05Policy.from_pretrained(path, config=config)
        check_loaded(self.policy, path / "model.safetensors")
        if adapter is not None:
            from peft import PeftModel

            self.policy = PeftModel.from_pretrained(self.policy, str(adapter))  # is_trainable=False -> eval mode
        self.policy.eval()

        if saved is not None:
            overrides = {"device_processor": {"device": device}}
            self.preprocessor, self.postprocessor = make_pre_post_processors(
                config, pretrained_path=str(saved), preprocessor_overrides=overrides
            )
        else:
            self.preprocessor, self.postprocessor = make_pre_post_processors(config, dataset_stats=stats)
        self.config = config
        self.n_action_steps = config.n_action_steps
        self.device = torch.device(device)
        self._seed = seed
        self._generator = None if seed is None else torch.Generator(self.device).manual_seed(seed)
        self.info = {  # what actually took effect, for the ledger
            "config_from": str(saved) if saved else f"openpi weights + stats of {dataset or DEFAULT_DATASET}",
            "n_action_steps": config.n_action_steps,
            "num_inference_steps": config.num_inference_steps,
            "dtype": config.dtype,
            "normalization": {k: str(getattr(v, "value", v)) for k, v in config.normalization_mapping.items()},
            "seed": seed,
            "tf32": tf32,
        }

    def reset(self, seed: int | None = None) -> None:
        self.policy.reset()
        if seed is not None and self._generator is not None:
            self._generator.manual_seed(int(np.random.SeedSequence([self._seed, seed]).generate_state(1)[0]))

    def act(self, obs: Obs) -> ActionChunk:
        import torch

        with torch.inference_mode():
            batch = self.preprocessor(to_batch(obs, self.config.image_features))
            noise = None
            if self._generator is not None:
                shape = (1, self.config.chunk_size, self.config.max_action_dim)
                noise = torch.normal(0.0, 1.0, shape, generator=self._generator, device=self.device)
            chunk = self.postprocessor(self.policy.predict_action_chunk(batch, noise=noise))
        return chunk[0, : self.n_action_steps].float().cpu().numpy()


def to_batch(obs: Obs, image_keys: Any) -> dict[str, Any]:
    """aprpt observation -> the batch lerobot-eval hands the policy preprocessor: B x C x H x W float32 images in
    [0, 1], B x D float32 state, and the instruction as a list of strings."""
    import torch

    batch: dict[str, Any] = {"task": [obs["task"]]}
    for k, v in obs.items():
        if k.startswith("observation.images.") and k in image_keys:
            batch[k] = torch.from_numpy(np.ascontiguousarray(v)).permute(2, 0, 1)[None].float() / 255
        elif k == "observation.state":
            batch[k] = torch.from_numpy(np.asarray(v, np.float32))[None]
    return batch


def openpi_config(dataset: Path) -> tuple[Any, dict[str, Any]]:
    """PI05Config for openpi weights, with the features and statistics of a LeRobot dataset; the camera layout of
    LeRobot's LIBERO checkpoint (two cameras plus one empty slot, as openpi pads LIBERO's missing right wrist)."""
    from lerobot.configs.types import FeatureType
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.utils.feature_utils import dataset_to_policy_features

    meta = LeRobotDatasetMetadata("local/" + dataset.name, root=dataset)
    features = dataset_to_policy_features(meta.features)
    config = PI05Config(
        input_features={k: f for k, f in features.items() if f.type is not FeatureType.ACTION},
        output_features={k: f for k, f in features.items() if f.type is FeatureType.ACTION},
        dtype="bfloat16",
        empty_cameras=1,
    )
    return config, meta.stats


def adapter_base(adapter: Path) -> Path:
    """The base checkpoint a LoRA adapter was trained on, as recorded in its adapter_config.json."""
    from peft import PeftConfig

    base = PeftConfig.from_pretrained(str(adapter)).base_model_name_or_path
    if not base:
        raise ValueError(f"{adapter}/adapter_config.json names no base model")
    return Path(base)


def check_loaded(policy: Any, weights: Path) -> None:
    """PI05Policy.from_pretrained only prints a warning when loading fails, and returns random or partially loaded
    weights; fail loudly instead. Under LeRobot's renaming of openpi keys, the file and the model must have the same
    tensors and every parameter must equal its tensor in the file (one sequential read of the file)."""
    import torch
    from safetensors import safe_open

    params = policy.state_dict()
    with safe_open(str(weights), framework="pt") as f:
        names = {}  # model parameter -> file key, as PI05Policy.from_pretrained maps them
        for k in f.keys():
            name = k if k.startswith("model.") else f"model.{k}"
            names[name.replace("model.action_time_mlp_", "model.time_mlp_")] = k
        lm_head = "model.paligemma_with_expert.paligemma.lm_head.weight"
        embed = "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
        if lm_head in names and embed not in names:
            names[embed] = names[lm_head]  # openpi stores the tied embedding once
        missing, unexpected = sorted(set(params) - set(names)), sorted(set(names) - set(params))
        if missing or unexpected:
            raise RuntimeError(f"{weights}: {len(missing)} parameters not in the file {missing[:3]}, {len(unexpected)} tensors not in the model {unexpected[:3]}")
        for name, k in names.items():
            p = params[name]
            if not torch.equal(p, f.get_tensor(k).to(device=p.device, dtype=p.dtype)):
                raise RuntimeError(f"{weights}: {name} differs from the file (LeRobot fell back to random weights?)")
