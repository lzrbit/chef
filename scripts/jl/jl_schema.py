"""Config space of the merged ("joint") loop, 11-19 (records/preregistrations/jl_prereg.md).

The agent tunes both sides at once:
- training side: lam (KL anchor, 0 = off, else 0.05-5), tau0 (ConSFT, null = off, else 0.1-10), alpha (RETAIN
  scale of the trained LoRA, 0.2-1, 1 = none), data ("p" repair data only; "rep20" plus ~20% of the student's own
  old-task successes; "mixF" both programs' data, half each);
- data/optimizer side: lr (5e-5 to 5e-4) and steps_mult (0.5-2 times the task's round-3 full steps).
Every config trains with cl.combo (masked flow loss). Numbers are kept to two significant digits, so near-equal
proposals are one config. SEEDED: the fixed methods every run's ledger starts from (round 0).
"""
import hashlib
import json
import os

DATA = ("p", "rep20", "mixF")
LAM = (0.05, 5.0)
TAU0 = (0.1, 10.0)
ALPHA = (0.2, 1.0)
LR = (5e-5, 5e-4)
STEPS_MULT = (0.5, 2.0)
# jl2 (records/preregistrations/jl2_prereg.md, 11-27): the same space with alpha 0.1-1 and steps_mult 0.5-3, selected by JL2=1 in the
# environment (jl_agent.py, jl_server.py, analyze_jl.py). Canonical configs and arm names do not change.
JL2 = os.environ.get("JL2") == "1"
if JL2:
    ALPHA, STEPS_MULT = (0.1, 1.0), (0.5, 3.0)
DEFAULT = {"data": "p", "lam": 0.0, "tau0": None, "alpha": 1.0, "lr": 1e-4, "steps_mult": 1.0}
SEEDED = {
    "j_none": dict(DEFAULT),  # masked SFT, round 3's recipe: no mitigation
    "j_retain": {**DEFAULT, "alpha": 0.5},  # the best single method so far (RETAIN)
    "j_kl": {**DEFAULT, "lam": 1.0},  # KL anchor at its default
    "j_data": {**DEFAULT, "lr": 3e-4, "steps_mult": 2.0},  # best data-side setting (lr 3e-4, twice the steps)
}


def sig2(x: float) -> float:
    return float(f"{x:.2g}")


def number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def canon(cfg: dict) -> dict:
    """The canonical config (missing keys take DEFAULT); ValueError says what is wrong."""
    if not isinstance(cfg, dict):
        raise ValueError("a config is a JSON object")
    unknown = set(cfg) - set(DEFAULT) - {"why"}
    if unknown:
        raise ValueError(f"unknown keys {sorted(unknown)}: allowed {sorted(DEFAULT)}")
    c = {**DEFAULT, **{k: v for k, v in cfg.items() if k != "why"}}
    if c["data"] not in DATA:
        raise ValueError(f"data {c['data']!r}: want one of {', '.join(DATA)}")
    out = {"data": c["data"]}
    lam = c["lam"]
    if lam is None:
        lam = 0.0
    if not number(lam) or not (lam == 0 or LAM[0] <= lam <= LAM[1]):
        raise ValueError(f"lam is 0 (off) or in [{LAM[0]}, {LAM[1]}], got {lam!r}")
    out["lam"] = sig2(lam) if lam else 0.0
    tau0 = c["tau0"]
    if tau0 is not None and (not number(tau0) or not TAU0[0] <= tau0 <= TAU0[1]):
        raise ValueError(f"tau0 is null (off) or in [{TAU0[0]}, {TAU0[1]}], got {tau0!r}")
    out["tau0"] = None if tau0 is None else sig2(tau0)
    for k, (lo, hi) in (("alpha", ALPHA), ("lr", LR), ("steps_mult", STEPS_MULT)):
        v = c[k]
        if not number(v) or not lo <= v <= hi:
            raise ValueError(f"{k} in [{lo:g}, {hi:g}], got {v!r}")
        out[k] = sig2(v)
    return out


def rule_v2(entries: list[dict]) -> tuple[dict | None, dict | None]:
    """jl2's fixed rule (records/preregistrations/jl2_prereg.md section 2): best_fixed = the old rule (agent_loop.rule_pick) among the
    seeded methods' probes; then, among all complete entries, those whose learning proxy is at least best_fixed's,
    the smallest dL first (ties: arm name). Returns (pick, best_fixed); best_fixed itself always qualifies."""
    from agent_loop import complete, rule_pick, s1  # scripts/cl on sys.path (the callers put it there)
    bf = rule_pick([e for e in entries if e.get("by") == "seed"])
    if bf is None:
        return None, None
    ref = s1(bf)[0]
    ok = [e for e in entries if complete(e) and s1(e)[0] >= ref - 1e-12]
    return min(ok, key=lambda e: (s1(e)[1], e["arm"])), bf


def key(cfg: dict) -> str:
    return json.dumps(canon(cfg), sort_keys=True)


def base(cfg: dict) -> dict:
    """The trained run a config scales: the same config with alpha 1."""
    return {**canon(cfg), "alpha": 1.0}


def arm(cfg: dict) -> str:
    """A seeded method's name, else "j" + 8 hex digits of the canonical config's sha1."""
    k = key(cfg)
    for name, c in SEEDED.items():
        if key(c) == k:
            return name
    return "j" + hashlib.sha1(k.encode()).hexdigest()[:8]


def learner_spec(cfg: dict, program: str | None) -> dict:
    """APRPT_LEARNER for the config's training run (alpha is applied afterwards)."""
    c = canon(cfg)
    return {"learner": "cl.combo", "cfg": {"lam": c["lam"], "tau0": c["tau0"]}, "program": program}


def text(cfg: dict) -> str:
    """e.g. "p + kl 0.3 + consft 1 · lr 3e-04 × 2 steps · alpha 0.7"."""
    c = canon(cfg)
    parts = [c["data"]]
    if c["lam"]:
        parts.append(f"kl {c['lam']:g}")
    if c["tau0"] is not None:
        parts.append(f"consft {c['tau0']:g}")
    s = " + ".join(parts) + f" · lr {c['lr']:.0e} × {c['steps_mult']:g} steps"
    return s + (f" · alpha {c['alpha']:g}" if c["alpha"] != 1.0 else "")
