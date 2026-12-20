"""Learner hooks (src/aprpt/learners) on CPU, against LeRobot 0.6.1's own code.

The model is a random-weight pi0.5 with its widths and heads at depth 2 (PaliGemma, SigLIP, action expert), float32,
wrapped by LeRobot's wrap_with_peft with round 3's LoRA flags read from scripts/agent/train_cfg.sh. Checks:
- the flow helpers reproduce PI05Policy.forward (same draws, same loss bit for bit) and leave no hook behind;
- PEFT disable_adapter gives the base velocity bit for bit after every lora_B is perturbed, and restores requires_grad;
- the replaced update_policy with "sft", ConSFT at tau0 = inf and the KL anchor at lam = 0 matches lerobot_train's
  own update_policy bit for bit (loss, grad norm, updated LoRA weights);
- ConSFT's temperature schedule and weights; the KL anchor is 0 at LoRA init and its gradient is SFT's toward the
  mixed target (u + lam v_0) / (1 + lam);
- weighting rules, sidecar, registry, the adapter manifest (aprpt_adapter.json, with the program and data.pilot_io's
  dataset fingerprint), RETAIN scaling.
CPU only, about two minutes and 8 GB of RAM:  pytest tests/test_learners_hook.py
"""

import dataclasses
import json
import math
import os
import re
import shlex
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # no GPU was picked: keep this process off the shared GPUs
torch = pytest.importorskip("torch")
pytest.importorskip("lerobot")
pytest.importorskip("peft")

from aprpt.learners.cl.consft import ConSFTConfig, temperature, weights  # noqa: E402
from aprpt.learners.cl.retain import scale_adapter  # noqa: E402
from aprpt.learners.hooks import ColumnWeight, FixedInference, HookLearner, Sidecar, StepContext, build_learner  # noqa: E402
from aprpt.learners.lerobot_hook import (  # noqa: E402
    MANIFEST,
    STEP_LOG,
    TRAIN_SOURCES,
    RunState,
    learner_from_env,
    make_capture_config,
    make_save_checkpoint,
    make_update_policy,
)
from aprpt.learners.pi05_flow import PI05_SOURCES, FlowBatch, FlowOutputs, check_sources, flow_batch, flow_forward, no_hooks_left  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TRAIN_LORA = ROOT / "scripts" / "agent" / "train_cfg.sh"
TRAIN_LEARNER = ROOT / "scripts" / "agent" / "train_cfg.sh"
TARGETS = re.search(r"TARGETS='([^']+)'", TRAIN_LORA.read_text()).group(1)


@pytest.fixture(scope="module")
def model():
    """PeftModel around a depth-2 random PI05Policy (pi0.5 widths), round 3's LoRA config, train mode."""
    import lerobot.policies.pi05.modeling_pi05 as M
    from lerobot.configs.default import PeftConfig
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from transformers import PaliGemmaConfig
    from transformers.models.auto import CONFIG_MAPPING

    gemma_config, paligemma_config = M.get_gemma_config, CONFIG_MAPPING["paligemma"]

    def shallow(variant):
        c = gemma_config(variant)
        c.depth = 2
        return c

    class ShallowPaliGemma(PaliGemmaConfig):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.vision_config.num_hidden_layers = 2

    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 16))
    M.get_gemma_config = shallow  # only while building: other tests load the real 18-layer model
    CONFIG_MAPPING.register("paligemma", ShallowPaliGemma, exist_ok=True)
    try:
        torch.manual_seed(0)
        cfg = PI05Config(
            input_features={
                "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
                "observation.images.image2": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
                "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
            },
            output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
            dtype="float32",
            empty_cameras=1,
            device="cpu",
            gradient_checkpointing=True,
        )
        policy = M.PI05Policy(cfg)
    finally:
        M.get_gemma_config = gemma_config
        CONFIG_MAPPING.register("paligemma", paligemma_config, exist_ok=True)
    policy.config.pretrained_path = "random-weights"  # wrap_with_peft needs a path; nothing is loaded
    overrides = dataclasses.asdict(PeftConfig(target_modules=TARGETS, method_type="LORA", r=32, lora_alpha=32))  # = lerobot-train's
    peft_model = policy.wrap_with_peft(peft_cli_overrides=overrides)
    peft_model.train()
    yield peft_model
    torch.set_num_threads(threads)


def make_batch(n: int = 2, seed: int = 1) -> dict:
    """A preprocessed batch as PI05Policy.forward sees it (images in [0, 1], 16 prompt tokens, 7-D action chunk)."""
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    g = torch.Generator().manual_seed(seed)
    mask = torch.ones(n, 16, dtype=torch.bool)
    mask[:, 12:] = False
    return {
        "observation.images.image": torch.rand(n, 3, 256, 256, generator=g),
        "observation.images.image2": torch.rand(n, 3, 256, 256, generator=g),
        "observation.state": torch.randn(n, 8, generator=g),
        OBS_LANGUAGE_TOKENS: torch.randint(0, 1000, (n, 16), generator=g),
        OBS_LANGUAGE_ATTENTION_MASK: mask,
        "action": torch.randn(n, 50, 7, generator=g),
        "index": torch.arange(n),
    }


def lora_params(model) -> dict:
    return {n: p for n, p in model.named_parameters() if "lora_" in n}


@contextmanager
def perturbed_lora_B(model, seed: int = 3):
    """Every lora_B ~ N(0, 0.02) inside the block (they start at 0), restored afterwards."""
    saved = {n: p.detach().clone() for n, p in lora_params(model).items()}
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in lora_params(model).items():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.02)
    try:
        yield
    finally:
        with torch.no_grad():
            for n, p in lora_params(model).items():
                p.copy_(saved[n])
        model.zero_grad(set_to_none=True)


def test_lerobot_sources_are_the_checked_ones():
    check_sources({**PI05_SOURCES, **TRAIN_SOURCES})


def test_flow_helpers_reproduce_policy_forward(model):
    pol = model.base_model.model
    batch = make_batch()
    with torch.no_grad():
        torch.manual_seed(5)
        ref_loss, _ = pol.forward(batch)
        rng_after_forward = torch.get_rng_state()
        torch.manual_seed(5)
        ref_per_sample, _ = pol.forward(batch, reduction="none")
        torch.manual_seed(5)
        fb = flow_batch(pol, batch)
        assert torch.equal(torch.get_rng_state(), rng_after_forward)  # the same draws, nothing more
        out = flow_forward(pol, fb)
        again = flow_forward(pol, flow_batch(pol, batch, noise=fb.noise, time=fb.time))  # explicit draws: no RNG use
    assert torch.equal(torch.get_rng_state(), rng_after_forward)
    assert torch.equal(out.loss, ref_loss)  # noise before time, as PI05Policy.forward draws them
    assert torch.equal(out.per_sample, ref_per_sample)
    assert torch.equal(again.loss, out.loss)
    assert out.v.shape == (2, 50, 32) and out.per_elem.shape == (2, 50, 7) and fb.dims == 7
    torch.testing.assert_close(out.per_elem, ((fb.u - out.v) ** 2)[..., :7], rtol=1e-6, atol=0)
    assert no_hooks_left(pol)


def test_velocity_hook_is_gone_before_backward(model):
    """action_out_proj is checkpointed: a hook left on it fires again when backward recomputes the layer (torch 2.11
    skips it only because checkpoint early stop aborts the recomputation once the saved tensors are back)."""
    from torch.utils.checkpoint import set_checkpoint_early_stop

    pol = model.base_model.model
    with perturbed_lora_B(model):
        fb = flow_batch(pol, make_batch())
        calls = []
        handle = pol.model.action_out_proj.register_forward_hook(lambda m, a, o: calls.append(1))
        with set_checkpoint_early_stop(False):
            pol.model.forward(fb.images, fb.img_masks, fb.tokens, fb.masks, fb.actions, fb.noise, fb.time)[..., :7].mean().backward()
        handle.remove()
        assert len(calls) == 2  # forward + recomputation in backward
        model.zero_grad(set_to_none=True)
        out = flow_forward(pol, fb)
        assert no_hooks_left(pol) and out.v.requires_grad
        out.loss.backward()
        assert all(p.grad is not None for p in lora_params(model).values())


def test_disable_adapter_is_the_base_bit_for_bit(model):
    pol = model.base_model.model
    torch.manual_seed(7)
    fb = flow_batch(pol, make_batch())
    lora = lora_params(model)
    with torch.no_grad():
        with model.disable_adapter():
            v0 = flow_forward(pol, fb).v
        assert torch.equal(flow_forward(pol, fb).v, v0)  # lora_B = 0 at init
    with perturbed_lora_B(model):
        before = [p.requires_grad for p in lora.values()]
        with torch.no_grad():
            with model.disable_adapter():
                inside = [p.requires_grad for p in lora.values()]
                v0_again = flow_forward(pol, fb).v
            v_adapted = flow_forward(pol, fb).v
        after = [p.requires_grad for p in lora.values()]
    assert torch.equal(v0_again, v0)
    assert not torch.equal(v_adapted, v0)
    assert len(lora) == 2 * (7 * 2 + 4) and all(before) and not any(inside) and all(after)
    assert not any(p.requires_grad for n, p in model.named_parameters() if "lora_" not in n)


@pytest.fixture(scope="module")
def accelerator():
    from accelerate import Accelerator

    return Accelerator(cpu=True, mixed_precision="no")


def one_step(update_policy, model, batch, accelerator, seed: int = 9):
    """One call of an update_policy from the current weights, with a fresh AdamW (pi0.5 preset) and scheduler; the
    weights are restored afterwards. Returns (loss, grad_norm, updated trainable tensors)."""
    from lerobot.utils.logging_utils import AverageMeter, MetricsTracker

    params = [p for p in model.parameters() if p.requires_grad]
    saved = [p.detach().clone() for p in params]
    optimizer = torch.optim.AdamW(params, lr=1e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 0.5)
    meters = {k: AverageMeter(k) for k in ("loss", "grad_norm", "lr", "update_s", "dataloading_s")}
    tracker = MetricsTracker(16, 100, 10, meters)
    torch.manual_seed(seed)
    update_policy(tracker, model, batch, optimizer, 1.0, accelerator=accelerator, lr_scheduler=scheduler)
    result = (tracker.loss.val, tracker.grad_norm.val, [p.detach().clone() for p in params])
    with torch.no_grad():
        for p, s in zip(params, saved, strict=True):
            p.copy_(s)
    model.zero_grad(set_to_none=True)
    return result


@pytest.mark.parametrize(
    "name,cfg",
    [("sft", {}), ("cl.consft", {"tau0": math.inf}), ("cl.kl_anchor", {"lam": 0.0})],
    ids=["sft", "consft_tau0_inf", "kl_anchor_lam0"],
)
def test_neutral_learners_are_lerobot_update_policy(model, accelerator, monkeypatch, tmp_path, name, cfg):
    from lerobot.scripts import lerobot_train

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # both versions read it; keep CUDA untouched
    batch = make_batch()
    state = RunState(build_learner(name, cfg), cfg=SimpleNamespace(steps=10, output_dir=tmp_path))
    with perturbed_lora_B(model):  # non-zero gradients for lora_A too
        ref_loss, ref_norm, ref_params = one_step(lerobot_train.update_policy, model, batch, accelerator)
        loss, norm, params = one_step(make_update_policy(state, lerobot_train.update_policy), model, batch, accelerator)
    assert norm == ref_norm and all(torch.equal(a, b) for a, b in zip(params, ref_params, strict=True))
    # ConSFT's (1/B) sum_b w_b l_b reduces a contiguous product, PI05Policy.forward a strided slice: the same gradient,
    # the loss value up to summation order
    assert loss == ref_loss if name != "cl.consft" else loss == pytest.approx(ref_loss, rel=1e-6, abs=0)
    row = json.loads((tmp_path / STEP_LOG).read_text().splitlines()[0])
    assert row["step"] == 1 and row["loss"] == loss and state.step == 1  # the step log holds the learner's own loss


def test_lerobot_learner_runs_the_original(model, accelerator, monkeypatch, tmp_path):
    from lerobot.scripts import lerobot_train

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    calls = []

    def original(*args, **kwargs):
        calls.append(1)
        return lerobot_train.update_policy(*args, **kwargs)

    state = RunState(build_learner("lerobot"), cfg=SimpleNamespace(steps=10, output_dir=tmp_path))
    loss, _, _ = one_step(make_update_policy(state, original), model, make_batch(), accelerator)
    assert calls == [1] and json.loads((tmp_path / STEP_LOG).read_text())["loss"] == loss


def test_consft_schedule_and_weights():
    c = ConSFTConfig(tau0=0.2)  # the authors' code defaults otherwise
    for p, kappa_over_tau in {0.0: 15.0, 0.25: 10.0636, 0.5: 4.67958, 0.75: 1.46324, 0.9: 0.432630}.items():
        assert 3.0 / temperature(round(p * 1000), 1000, c) == pytest.approx(kappa_over_tau, rel=1e-4)
    assert temperature(1000, 1000, c) == pytest.approx(0.2 / 1e-8)  # the end of the schedule: plain SFT
    assert temperature(3000, 1000, c) == temperature(1000, 1000, c)
    taus = [temperature(s, 100, c) for s in range(101)]
    assert all(a < b for a, b in zip(taus, taus[1:], strict=False))
    assert temperature(0, 1000, ConSFTConfig()) == 1.0  # tau0 defaults to 1
    assert temperature(1000, 1000, ConSFTConfig(tau_end=5.0)) == 5.0
    assert temperature(500, 99, ConSFTConfig(tau0=0.2, decay_steps=1000)) == temperature(500, 1000, c)
    assert dataclasses.asdict(ConSFTConfig()) == {
        "tau0": 1.0, "kappa": 3.0, "decay": 3.0, "curve": 1.5, "tau_end": None, "w_min": 0.0, "decay_steps": None
    }
    loss = torch.tensor([0.0, 0.5, 1.4])
    torch.testing.assert_close(weights(loss, 0.2, c), torch.exp(-15.0 * loss))
    assert torch.equal(weights(loss, math.inf, c), torch.ones(3))
    assert weights(loss, 0.2, ConSFTConfig(tau0=0.2, w_min=1e-3)).min() == pytest.approx(1e-3)
    with pytest.raises(ValueError):
        ConSFTConfig(tau0=0.0)


def synthetic_outputs(n: int = 8, seed: int = 0) -> FlowOutputs:
    g = torch.Generator().manual_seed(seed)
    noise, actions = torch.randn(n, 50, 32, generator=g), torch.randn(n, 50, 32, generator=g)
    fb = FlowBatch([], [], None, None, actions, noise, torch.linspace(0.05, 0.95, n), 7)
    return FlowOutputs(fb, torch.rand(n, 50, 7, generator=g).requires_grad_(), torch.zeros(n, 50, 32))


def test_consft_learner_logs_and_down_weights():
    out = synthetic_outputs()
    learner = build_learner("cl.consft", {"tau0": 0.2})
    loss, stats = learner.loss(StepContext(0, 100, {}, out))
    w = torch.exp(-15.0 * out.per_sample.detach())
    torch.testing.assert_close(loss, (w * out.per_sample).mean())  # (1/B) sum w l, not divided by sum w
    assert stats["consft_tau"] == 0.2 and stats["consft_w_mean"] == pytest.approx(float(w.mean()), rel=1e-6)
    assert stats["consft_ess"] == pytest.approx(float(w.sum() ** 2 / (w.pow(2).sum() * 8)), rel=1e-5)
    assert {f"consft_w_t{q}" for q in range(4)} <= set(stats) and torch.equal(stats["loss_sft"], out.loss.detach())


def test_weighting_rules():
    out = synthetic_outputs()
    ones = {"w": torch.ones(8)}
    loss, _ = HookLearner("t", weighters=(ColumnWeight("w"),)).loss(StepContext(0, 10, {}, out, ones))
    assert float(loss.detach()) == pytest.approx(float(out.loss.detach()), rel=1e-6)  # all-ones "sum_w" weights: the plain loss
    quarter = {"w": torch.full((8,), 0.25)}
    loss, _ = HookLearner("t", weighters=(ColumnWeight("w", normalize="batch"),)).loss(StepContext(0, 10, {}, out, quarter))
    torch.testing.assert_close(loss, 0.25 * out.loss)  # "batch" keeps the down-scaling
    w = torch.ones(8)
    w[3] = 0
    loss, _ = HookLearner("t", weighters=(ColumnWeight("w"),)).loss(StepContext(0, 10, {}, out, {"w": w}))
    loss.backward()
    assert out.per_elem.grad[3].abs().max() == 0 and out.per_elem.grad[2].abs().min() > 0
    with pytest.raises(ValueError):
        HookLearner("t", weighters=(ColumnWeight("a"), ColumnWeight("b", normalize="batch")))
    with pytest.raises(KeyError):
        HookLearner("t", weighters=(ColumnWeight("missing"),)).loss(StepContext(0, 10, {}, synthetic_outputs(), ones))
    with pytest.raises(ValueError):
        HookLearner("t", weighters=(ColumnWeight("w"),)).loss(StepContext(0, 10, {}, synthetic_outputs(), {"w": -w}))


def test_kl_anchor_zero_at_init_and_mixed_target_gradient(model):
    pol = model.base_model.model
    batch = make_batch()
    learner = build_learner("cl.kl_anchor", {"lam": 1.0})
    assert learner.needs_reference and not build_learner("cl.kl_anchor", {"lam": 0.0}).needs_reference
    torch.manual_seed(11)
    fb = flow_batch(pol, batch)
    with torch.no_grad():
        with model.disable_adapter():
            ref = flow_forward(pol, fb)
        out = flow_forward(pol, fb)
        loss, stats = learner.loss(StepContext(0, 10, batch, out), ref)
    assert float(stats["kl_anchor"]) == 0.0 and torch.equal(loss, 0.5 * out.loss)  # step 0: v = v_0 exactly
    with perturbed_lora_B(model):
        with torch.no_grad(), model.disable_adapter():
            ref = flow_forward(pol, fb)
        out = flow_forward(pol, fb)
        loss, stats = learner.loss(StepContext(0, 10, batch, out), ref)
        u_star = (fb.u + ref.v) / 2  # (u + lam v_0) / (1 + lam)
        mixed = ((out.v - u_star) ** 2)[..., :7].mean()
        constant = ((fb.u - ref.v) ** 2)[..., :7].mean() / 4  # lam / (1 + lam)^2 * mean (u - v_0)^2
        torch.testing.assert_close(loss, mixed + constant, rtol=1e-5, atol=0)
        params = list(lora_params(model).values())
        g_kl = torch.autograd.grad(loss, params, retain_graph=True)
        g_mix = torch.autograd.grad(mixed, params)
    rel = max(float((a - b).norm() / (b.norm() + 1e-30)) for a, b in zip(g_kl, g_mix, strict=True))
    assert float(stats["kl_anchor"]) > 0 and rel < 1e-5


def test_sidecar(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"index": [5, 3, 9], "weight": [0.5, 0.3, 0.9], "success": [True, False, True], "source": ["a", "b", "c"]}), tmp_path / "s.parquet")
    sidecar = Sidecar(tmp_path / "s.parquet")
    meta = sidecar.gather(torch.tensor([9, 3]))
    assert set(meta) == {"weight", "success"} and meta["weight"].tolist() == [0.9, 0.3] and meta["success"].tolist() == [True, False]
    with pytest.raises(KeyError):
        sidecar.gather(torch.tensor([4]))
    pq.write_table(pa.table({"index": [1, 1], "weight": [0.5, 0.3]}), tmp_path / "dup.parquet")
    with pytest.raises(ValueError):
        Sidecar(tmp_path / "dup.parquet")


def test_registry_and_spec():
    assert build_learner("sft").plain and build_learner("lerobot").native
    assert dict(build_learner("cl.kl_anchor").cfg) == {"lam": 1.0, "dims": "action", "normalize": True}
    with pytest.raises(KeyError):
        build_learner("cl.nope")
    with pytest.raises(TypeError):
        build_learner("cl.consft", {"temperature": 1.0})
    learner, sidecar, program = learner_from_env({"APRPT_LEARNER": '{"learner": "cl.consft", "cfg": {"tau0": 5}}'})
    assert learner.name == "cl.consft" and learner.cfg["tau0"] == 5 and sidecar is None and program is None
    assert learner_from_env({"APRPT_LEARNER": '{"learner": "sft", "program": "guided3"}'})[2] == "guided3"
    for bad in ({}, {"APRPT_LEARNER": '{"name": "sft"}'}, {"APRPT_LEARNER": '{"learner": "sft", "extra": 1}'},
                {"APRPT_LEARNER": '{"learner": "sft", "program": 3}'}, {"APRPT_LEARNER": '{"learner": "sft", "program": ""}'}):
        with pytest.raises(SystemExit):
            learner_from_env(bad)


def test_manifest_and_config_capture(tmp_path):
    from aprpt.data.pilot_io import dataset_ref

    assert MANIFEST == "aprpt_adapter.json"  # one manifest name: the contract's
    assert f'"$ADAPTER/{MANIFEST}"' in TRAIN_LEARNER.read_text()  # and train_learner.sh checks for that file
    data = tmp_path / "ds"
    (data / "meta").mkdir(parents=True)
    (data / "meta" / "info.json").write_text('{"total_frames": 10, "total_episodes": 2}')
    (data / "pilot_summary.json").write_text(json.dumps({"arm": "guided3", "frames": 10, "replay_frames": 0, "other": 1}))
    learner = HookLearner("recap_test", {"x": 1}, conditioner=FixedInference("recap", {"policy": "pi05_cond", "prompt_suffix": "\nAdvantage: positive"}))
    cfg = SimpleNamespace(
        steps=20, seed=1000, batch_size=16, resume=False, output_dir=tmp_path / "run",
        policy=SimpleNamespace(pretrained_path="/base/v044"), dataset=SimpleNamespace(root=str(data), repo_id="local/ds"),
    )
    state = RunState(learner, program="guided3")
    assert make_capture_config(state, lambda c, p: "optimizer")(cfg, None) == "optimizer" and state.total_steps == 20
    with pytest.raises(ValueError, match="arm guided3"):  # a program the dataset does not hold, before the first step
        make_capture_config(RunState(learner, program="retarget3"), lambda c, p: "optimizer")(cfg, None)
    state.log({"step": 1, "loss": 1.0, "update_s": 3.0})
    state.log({"step": 2, "loss": 0.5, "update_s": 2.0})

    def original(checkpoint_dir, step, cfg, policy=None):
        (checkpoint_dir / "pretrained_model").mkdir(parents=True)

    make_save_checkpoint(state, original)(checkpoint_dir=tmp_path / "run" / "000020", step=20, cfg=cfg, policy=None)
    m = json.loads((tmp_path / "run" / "000020" / "pretrained_model" / MANIFEST).read_text())
    assert m["schema"] == "aprpt.adapter/1" and m["program"] == "guided3"
    assert m["learner"] == "recap_test" and m["learner_cfg"] == {"x": 1} and m["steps"] == 20 and m["seed"] == 1000
    assert m["inference"] == {"policy": "pi05_cond", "prompt_suffix": "\nAdvantage: positive"}
    ref = dataset_ref(data)  # the one dataset fingerprint (core.types.DatasetRef)
    assert m["data"]["summary"] == {"arm": "guided3", "frames": 10, "replay_frames": 0} and m["data"]["fingerprint"] == ref.fingerprint
    assert (m["data"]["frames"], m["data"]["episodes"], m["data"]["pool_frames"], len(ref.fingerprint)) == (10, 2, 0, 64)
    assert m["train"]["update_s_median"] == 2.0 and m["train"]["last"]["loss"] == 0.5 and m["base"] == "/base/v044"
    assert build_learner("cl.consft").inference() == {}
    with pytest.raises(NotImplementedError):
        make_capture_config(RunState(learner), lambda c, p: None)(SimpleNamespace(resume=True), None)


def fake_adapter(path: Path, **config) -> Path:
    from safetensors.torch import save_file

    path.mkdir(parents=True)
    g = torch.Generator().manual_seed(0)
    tensors = {
        "base_model.model.model.action_out_proj.lora_A.weight": torch.randn(4, 16, generator=g),
        "base_model.model.model.action_out_proj.lora_B.weight": torch.randn(32, 4, generator=g),
    }
    save_file(tensors, str(path / "adapter_model.safetensors"), metadata={"format": "pt"})
    cfg = {"peft_type": "LORA", "r": 4, "lora_alpha": 4, "bias": "none", "modules_to_save": None, "use_dora": False, "base_model_name_or_path": "/base"}
    (path / "adapter_config.json").write_text(json.dumps({**cfg, **config}))
    (path / "config.json").write_text('{"type": "pi05"}')
    return path


def test_retain_scales_lora_B_only(tmp_path):
    from safetensors.torch import load_file

    from aprpt.data.pilot_io import dataset_ref

    src = fake_adapter(tmp_path / "run" / "checkpoints" / "000020" / "pretrained_model")
    data = tmp_path / "ds"  # the source's training data, as train_lora.sh's lerobot-train records it
    (data / "meta").mkdir(parents=True)
    (data / "meta" / "info.json").write_text('{"total_frames": 10, "total_episodes": 2}')
    (data / "pilot_summary.json").write_text(json.dumps({"arm": "guided3", "frames": 10, "replay_frames": 0}))
    (src / "train_config.json").write_text(json.dumps({"dataset": {"root": str(data), "repo_id": "local/ds"}, "steps": 938, "seed": 2000}))
    dst = scale_adapter(src, tmp_path / "a0.5", 0.5, program="guided3")
    a, b = load_file(str(src / "adapter_model.safetensors")), load_file(str(dst / "adapter_model.safetensors"))
    for k in a:
        assert torch.equal(b[k], a[k] * 0.5 if ".lora_B." in k else a[k])
    assert (dst / "config.json").read_text() == (src / "config.json").read_text()
    m = json.loads((dst / MANIFEST).read_text())
    assert m["learner"] == "cl.retain" and m["learner_cfg"] == {"alpha": 0.5} and m["scaled_tensors"] == 1
    assert (m["schema"], m["program"], m["steps"], m["seed"]) == ("aprpt.adapter/1", "guided3", 938, 2000)
    assert m["data"]["fingerprint"] == dataset_ref(data).fingerprint and m["source"]["manifest"] is None
    assert json.loads((scale_adapter(dst, tmp_path / "again", 0.5) / MANIFEST).read_text())["program"] == "guided3"  # from the source's manifest
    with pytest.raises(ValueError, match="arm guided3"):
        scale_adapter(src, tmp_path / "wrong", 0.5, program="retarget3")
    (src / "train_config.json").unlink()
    for i, kwargs in enumerate(({"use_dora": True}, {"modules_to_save": ["action_out_proj"]}, {"bias": "lora_only"})):
        with pytest.raises(ValueError):
            scale_adapter(fake_adapter(tmp_path / f"bad{i}", **kwargs), tmp_path / "never", 0.5)
    with pytest.raises(ValueError):
        scale_adapter(src, tmp_path / "a1.5", 1.5)
    with pytest.raises(FileExistsError):
        scale_adapter(src, dst, 0.5)
    (tmp_path / "run" / "checkpoints" / "last").symlink_to("000020")
    out = tmp_path / "retain_run"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "learners" / "scale_adapter.py"), "--src", str(tmp_path / "run"), "--dst", str(out), "--alpha", "0.25"], check=True)
    assert os.readlink(out / "checkpoints" / "last") == "000020"
    assert (out / "checkpoints" / "last" / "pretrained_model" / "adapter_model.safetensors").exists()
