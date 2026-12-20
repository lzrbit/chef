#!/usr/bin/env python3
"""Verify the distributed files and re-run the evidence checks on a CPU."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_hashes():
    seen = set()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        expected, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        require(ROOT in path.parents and path not in seen, f"Invalid manifest entry {name}")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"Changed file {name}")
        seen.add(path)
    print(f"Verified {len(seen)} files.", flush=True)


def cross_check():
    """Connect the compact evaluation tables to the original per-round logs."""
    data = ROOT / "evaluation" / "data"
    records = ROOT / "records"

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    choices = read(data / "choices.json")
    configs = read(data / "configurations.json")
    rows = []
    for run, selected in choices.items():
        folder = records / "jloop" / ("loop_" + run)
        final = read(folder / "final_choices.json")
        for method, arms in selected.items():
            require(arms == {n: rec["arm"] for n, rec in final[method].items()}, f"Choice mismatch {run}")
        for task, info in read(folder / "ledger_r2.json").items():
            for e in info["entries"]:
                require(e["config"] == configs[e["arm"]], f"Config mismatch {run} {task}")
                rows.append([run, task, str(e["round"]), e["by"], e["arm"]])
    with (data / "candidates.csv").open(encoding="ascii") as f:
        archived = list(csv.reader(f))[1:]
    require(sorted(rows) == sorted(archived), "Candidate index does not match the search records")
    ablations = read(records / "jl2_full" / "ablation.json")["tasks"]
    for task, items in read(data / "comparators.json").items():
        for key, arm in items.items():
            require(ablations[task][key]["arm"] == arm, f"Comparator mismatch {task} {key}")
    print(f"Matched {len(rows)} evaluation entries to the original search ledgers.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="standard library only, skip interval estimation")
    parser.add_argument("--skip-hashes", action="store_true", help="run checks after editing the source")
    args = parser.parse_args()
    if not args.skip_hashes:
        verify_hashes()
    cross_check()
    scripts = ["records/verify.py", "scripts/replay_search.py", "compute/report.py"]
    if not args.quick:
        scripts.append("evaluation/reproduce.py")
    for script in scripts:
        print(f"\n--- {script} ---", flush=True)
        subprocess.run([sys.executable, "-B", str(ROOT / script)], cwd=ROOT, check=True)
    print("\nAll requested checks passed.")


if __name__ == "__main__":
    main()
