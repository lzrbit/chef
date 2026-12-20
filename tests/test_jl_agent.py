"""jl_agent (merged loop's driver, 11-19) without the model or the server: random draws are valid, deterministic and new;
the prompt shows the ledger; the agent's proposals are checked and retried."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "jl"))
import jl_agent as J  # noqa: E402
import jl_schema as S  # noqa: E402


def ledger():
    def e(c, learn, dl):
        c = S.canon(c)
        return {"config": c, "arm": S.arm(c), "text": S.text(c), "learn": learn, "dL": dl, "seeds": {"1000": {"learn": learn, "dL": dl}}}
    t = {"instruction": "put the bowl", "primary": "guided3", "v044_rate": 0.1,
         "entries": [e({}, 0.3, 0.02), e({"alpha": 0.5}, 0.2, 0.01), e({"lam": 1.0}, None, None)]}
    return {"libero_goal_swap_1": t, "libero_object_swap_0": json.loads(json.dumps(t))}


def test_random_props_valid_new_and_deterministic():
    led = ledger()
    a, b = J.random_props(led, "r1", 1, 3), J.random_props(led, "r1", 1, 3)
    assert a == b and a != J.random_props(led, "r2", 1, 3)
    for n, picks in a["tasks"].items():
        arms = [S.arm(p["config"]) for p in picks]
        assert len(picks) == 3 and len(set(arms)) == 3
        assert not set(arms) & {"j_none", "j_retain"}  # complete entries are not drawn again
        for p in picks:
            assert S.canon(p["config"]) == p["config"]


def test_prompt_has_the_table_and_the_space():
    led = ledger()
    text = J.intro("libero_goal_swap_1", led["libero_goal_swap_1"])
    assert "| 1 | p · lr 1e-04 × 1 steps | +30 | 0.0200 |" in text and "steps_mult" in text and "原模型是 10%" in text
    assert "| 3 | p + kl 1 · lr 1e-04 × 1 steps | – | – |" in text


def test_propose_retries_and_keeps_valid():
    replies = iter([{"candidates": [{"lr": 1.0}, {"lam": 0.3}]}, {"candidates": [{"lam": 0.3}, {"lr": 2e-4, "steps_mult": 1.5}]}])
    good, plan = J.propose(lambda what, user: next(replies), ledger(), "libero_goal_swap_1", 1, 2, 3)
    assert [S.arm(g["config"]) for g in good] == [S.arm({"lam": 0.3}), S.arm({"lr": 2e-4, "steps_mult": 1.5})]


def test_choose_refuses_an_incomplete_row():
    replies = iter([{"final": 3}, {"final": 2, "reason": "x"}])
    e, reason = J.choose(lambda what, user: next(replies), ledger(), "libero_goal_swap_1")
    assert e["arm"] == "j_retain" and reason == "x"
