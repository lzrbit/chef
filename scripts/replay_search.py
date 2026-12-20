#!/usr/bin/env python3
"""Replay CHEF from stored messages with no network, GPU, or external packages."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def compare(actual, path):
    expected = json.loads(path.read_text(encoding="utf-8"))
    if actual != expected:
        fields = [k for k in expected if actual.get(k) != expected[k]]
        raise ValueError(f"Mismatch in {path.relative_to(ROOT)} fields {fields}")


def verify_study(jl2):
    sys.path.insert(0, str(ROOT / "scripts" / "jl"))
    import jl_agent as agent
    from jl_schema import arm, base
    pairs = answers = nprops = 0
    for prefix in ("bq" if jl2 else "ar"):
        for i in range(1, 4):
            tag = f"{prefix}{i}"
            path = ROOT / "records" / "jloop" / ("loop_" + tag)
            ask = agent.Recorded(path / "state_backup" / "calls.jsonl")
            ledger = [json.loads((path / f"ledger_r{r}.json").read_text(encoding="utf-8")) for r in range(3)]
            for rnd in (1, 2):
                proposals = agent.proposals(ask, ledger[rnd - 1], tag, rnd)
                compare(proposals, path / f"proposals_r{rnd}.json")
                for task, props in proposals["tasks"].items():
                    nprops += len(props)
                    arms = {e["arm"]: e["config"] for e in ledger[rnd - 1][task]["entries"]}
                    for item in props:
                        cfg = item["config"]
                        arms[arm(cfg)] = cfg
                        arms[arm(base(cfg))] = base(cfg)
                    recorded = ledger[rnd][task]["entries"]
                    if list(arms.items()) != [(e["arm"], e["config"]) for e in recorded]:
                        raise ValueError(f"{tag} {task} round {rnd} ledger differs")
            choices = agent.final_choices(ask, ledger[2], tag)
            compare(choices, path / "final_choices.json")
            if ask.used != set(ask.calls):
                raise ValueError(f"Unused replies in {tag}")
            pairs += len(choices["rule"])
            answers += len(ask.used)
            print(tag, "  ".join(task.split("_")[1] + "=" + entry["arm"]
                                 for task, entry in choices["rule"].items()), flush=True)
    if (answers, pairs) != (27, 18):
        raise ValueError("Unexpected study size")
    print(f"JL{1 + jl2} OK | {answers} calls | {nprops} proposals | {pairs} rule choices", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--study"]:
        verify_study(int(os.environ["JL2"]))
    else:
        for study in ("0", "1"):
            subprocess.run([sys.executable, "-B", __file__, "--study"],
                           env={**os.environ, "JL2": study}, check=True)
