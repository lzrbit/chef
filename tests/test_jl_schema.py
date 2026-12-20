"""jl_schema (merged loop's config space, 11-19): defaults, ranges, canonical form, seeded names, learner spec."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "jl"))
import jl_schema as S  # noqa: E402


def test_defaults_and_seeded_names():
    assert S.canon({}) == {"data": "p", "lam": 0.0, "tau0": None, "alpha": 1.0, "lr": 1e-4, "steps_mult": 1.0}
    assert S.arm({}) == "j_none" and S.arm({"alpha": 0.5}) == "j_retain" and S.arm({"lr": 3e-4, "steps_mult": 2}) == "j_data"
    assert S.arm({"lam": 0.33}).startswith("j") and len(S.arm({"lam": 0.33})) == 9
    assert S.arm({"lam": 0.331}) == S.arm({"lam": 0.33})  # two significant digits
    assert S.base({"alpha": 0.5, "lam": 1.0}) == S.canon({"lam": 1.0})


def test_ranges_refused():
    for bad in ({"data": "x"}, {"lam": 0.01}, {"lam": 6}, {"tau0": 0.05}, {"alpha": 0.09}, {"lr": 1e-3}, {"steps_mult": 3.1},
                {"learner": "kl"}, {"lam": True}):
        with pytest.raises(ValueError):
            S.canon(bad)
    assert S.canon({"lam": None})["lam"] == 0.0 and S.canon({"why": "x"}) == S.canon({})


def test_learner_spec_and_text():
    c = {"lam": 0.3, "tau0": 1.0, "lr": 3e-4, "steps_mult": 2, "alpha": 0.7}
    assert S.learner_spec(c, "guided3") == {"learner": "cl.combo", "cfg": {"lam": 0.3, "tau0": 1.0}, "program": "guided3"}
    assert S.text(c) == "p + kl 0.3 + consft 1 · lr 3e-04 × 2 steps · alpha 0.7"


def test_study_boundaries():
    extended = {"alpha": 0.1, "steps_mult": 3}
    if S.JL2:
        assert S.canon(extended)["steps_mult"] == 3
    else:
        with pytest.raises(ValueError):
            S.canon(extended)
