"""cl.combo (merged learner, 11-19): reduces to masked SFT, to offline_rl.weighted, and to ConSFT / KL on the masked
loss; zero-weight frames get no gradient; the anchor ignores padded steps. CPU only."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

torch = pytest.importorskip("torch")

from aprpt.learners.cl.consft import ConSFTConfig, temperature, weights  # noqa: E402
from aprpt.learners.hooks import StepContext, build_learner  # noqa: E402
from aprpt.learners.offline_rl import masked  # noqa: E402


@dataclass
class Batch:
    dims: int = 7


@dataclass
class Out:
    per_elem: torch.Tensor
    v: torch.Tensor
    batch: Batch

    @property
    def per_sample(self):
        return self.per_elem.mean(dim=(1, 2))

    @property
    def loss(self):
        return self.per_elem.mean()


def make(b=4, h=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    e = torch.rand(b, h, 7, generator=g).requires_grad_()
    v = torch.rand(b, h, 32, generator=g).requires_grad_()
    pad = torch.zeros(b, h, dtype=torch.bool)
    pad[1, 4:] = True
    return e, v, pad


def ctx(e, v, pad, meta=None, step=0, total=10):
    return StepContext(step, total, {"action_is_pad": pad}, Out(e, v, Batch()), meta or {})


def test_defaults_are_plain_masked_sft():
    e, v, pad = make()
    a, _ = build_learner("cl.combo").loss(ctx(e, v, pad))
    m, _ = build_learner("offline_rl.masked_sft").loss(ctx(e, v, pad))
    torch.testing.assert_close(a, m)
    assert not build_learner("cl.combo").needs_reference


def test_columns_match_offline_rl_weighted():
    e, v, pad = make()
    meta = {"iql_weight": torch.tensor([1.0, 2.0, 0.5, 1.0]), "clean_weight": torch.tensor([1.0, 1.0, 0.0, 1.0])}
    cfg = {"columns": ["iql_weight", "clean_weight"]}
    a, stats = build_learner("cl.combo", cfg).loss(ctx(e, v, pad, meta))
    b, _ = build_learner("offline_rl.weighted", cfg).loss(ctx(e, v, pad, meta))
    torch.testing.assert_close(a, b)
    assert stats["w_zero"] == pytest.approx(0.25)


def test_zero_weight_frames_have_no_gradient():
    e, v, pad = make()
    meta = {"clean_weight": torch.tensor([1.0, 0.0, 1.0, 1.0])}
    loss, _ = build_learner("cl.combo", {"columns": ["clean_weight"], "tau0": 1.0}).loss(ctx(e, v, pad, meta))
    (g,) = torch.autograd.grad(loss, e)
    assert torch.all(g[1] == 0) and torch.all(g[0] > 0)


def test_consft_weights_on_the_masked_loss():
    e, v, pad = make()
    c = ctx(e, v, pad, step=3, total=10)
    loss, stats = build_learner("cl.combo", {"tau0": 1.0}).loss(c)
    l, _ = masked.masked_per_sample(c)
    w = weights(l, temperature(3, 10, ConSFTConfig(tau0=1.0)), ConSFTConfig(tau0=1.0))
    torch.testing.assert_close(loss, (w * l).mean())
    assert stats["consft_tau"] == pytest.approx(temperature(3, 10, ConSFTConfig(tau0=1.0)))


def test_kl_anchor_is_masked_and_normalized():
    e, v, pad = make()
    ref_v = torch.zeros_like(v)
    learner = build_learner("cl.combo", {"lam": 1.0})
    assert learner.needs_reference
    c = ctx(e, v, pad)
    loss, stats = learner.loss(c, Out(e.detach(), ref_v, Batch()))
    l, valid = masked.masked_per_sample(c)
    sq = (v.float() ** 2)[..., :7]
    anchor = (sq * valid[..., None]).sum() / (valid.sum() * 7)
    torch.testing.assert_close(loss, l.mean() / 2 + anchor / 2)
    torch.testing.assert_close(stats["kl_anchor"], anchor.detach())
    # padded steps of sample 1 do not move the anchor
    v2 = v.detach().clone()
    v2[1, 4:] += 100.0
    _, s2 = learner.loss(ctx(e, v2, pad), Out(e.detach(), ref_v, Batch()))
    torch.testing.assert_close(s2["kl_anchor"], anchor.detach())


def test_kl_needs_reference_and_bad_configs_refused():
    e, v, pad = make()
    with pytest.raises(ValueError, match="reference"):
        build_learner("cl.combo", {"lam": 0.5}).loss(ctx(e, v, pad), None)
    for bad in ({"lam": -1}, {"tau0": 0}, {"columns": ["a", "a"]}, {"kappa": -1}, {"nan_weight": -1.0}):
        with pytest.raises(ValueError):
            build_learner("cl.combo", bad)
    with pytest.raises(KeyError, match="sidecar"):
        build_learner("cl.combo", {"columns": ["missing"]}).loss(ctx(e, v, pad))


def test_unmasked_switch_is_pi05s_own_loss():
    """masked=False (jl2 ablation): the loss is PI05Policy's plain mean over every step, padded ones too, and the
    manifest records the switch only when it is off."""
    e, v, pad = make()
    lrn = build_learner("cl.combo", {"masked": False})
    a, _ = lrn.loss(ctx(e, v, pad))
    torch.testing.assert_close(a, e.mean())
    m, _ = build_learner("cl.combo").loss(ctx(e, v, pad))
    assert not torch.allclose(a, m)
    assert lrn.cfg["masked"] is False and "masked" not in build_learner("cl.combo").cfg
    with pytest.raises(ValueError):
        build_learner("cl.combo", {"masked": "no"})
