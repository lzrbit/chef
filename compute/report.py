"""Summarize the JL2 runs from the anonymized attempt table."""
from pathlib import Path
from collections import Counter
import csv


def costs(rows):
    charges = Counter()
    seconds = 0
    for row in rows:
        elapsed = int(row["seconds"])
        seconds += elapsed
        if row["batch"] in ("round1", "round2"):
            owners = row["owners"].split(",")
            for tag in owners:
                charges[tag] += elapsed / (len(owners) if int(row["fm"]) else 1)
    hours = {run: charges[run] / 3600 for run in sorted(charges)}
    ratio = sum(v for k, v in hours.items() if k.startswith("b")) / sum(
        v for k, v in hours.items() if k.startswith("q"))
    return seconds / 3600, hours, ratio


def main():
    with Path(__file__).with_name("jl2.csv").open(encoding="ascii") as f:
        attempts = list(csv.DictReader(f))
    matched = [r for r in attempts if r["source"] == "queue"]
    success = [r for r in attempts if r["success"] == "1"]
    print("JL2 | total GPU hours | probe hours charged to each search | agent/random")
    for name, data in (("Successful only (paper)", success),
                       ("Queue pairs", matched),
                       ("All attempts (estimate)", attempts)):
        total, hrs, ratio = costs(data)
        pairs = " ".join(f"{k}={v:.2f}" for k, v in hrs.items())
        print(f"{name:27} {len(data):3d}  {total:6.2f}  {pairs}  {ratio:.1%}")
    total, hrs, ratio = costs(success)
    agent = [round(v, 1) for k, v in hrs.items() if k.startswith("b")]
    random = [round(v, 1) for k, v in hrs.items() if k.startswith("q")]
    paper = (len(success), round(total), min(agent), max(agent), min(random), max(random), round(ratio * 100, 1))
    if paper != (198, 236, 13.1, 14.6, 34.2, 49.6, 33.0) or len(matched) != 205 or len(attempts) != 214:
        raise ValueError("Accounting check failed")
    queue_total, _, queue_ratio = costs(matched)
    all_total, _, all_ratio = costs(attempts)
    if (round(queue_total, 2), round(queue_ratio * 100, 1)) != (236.75, 30.1):
        raise ValueError("Accounting check failed")
    if (round(all_total, 2), round(all_ratio * 100, 1)) != (260.32, 34.4):
        raise ValueError("Accounting check failed")


if __name__ == "__main__":
    main()
