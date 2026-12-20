"""Check a CHEF record archive offline and optionally display one model exchange."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = ("libero_spatial_swap_0", "libero_goal_swap_1", "libero_object_swap_0")
FIXED = ("j_none", "j_retain", "j_kl", "j_data")


def require(condition, where):
    if not condition:
        raise ValueError(f"Record mismatch at {where}")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_files():
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        require(ROOT in path.parents, name)
        require(digest(path.read_bytes()) == expected, name)


def folder(run):
    return ROOT / ("discontinued" if run.endswith("4") else "jloop") / ("loop_" + run)


def exchanges(run):
    return [json.loads(line) for line in
            (folder(run) / "state_backup/calls.jsonl").read_text(encoding="utf-8").splitlines()]


def full_prompt(call):
    return (ROOT / "system.txt").read_text(encoding="utf-8") + "\n\n" + call["user"]


def check_call(call, task, phase, entries, record, where):
    expected = "final" if phase == 3 else f"round {phase}"
    require(call["what"] == f"{expected} {task} try 1" and call["model"] == "gpt-6.1-sol", where)
    table = [f"| {i} | {e['text']} | {100 * e['learn']:+.0f} | {e['dL']:.4f} |"
             for i, e in enumerate(entries, 1)]
    require("\n".join(table) in call["user"], where)
    reply = json.loads(call["reply"])
    if phase == 3:
        pick = record["agent"][task]
        require(1 <= reply["final"] <= len(entries), where)
        require(entries[reply["final"] - 1]["arm"] == pick["arm"], where)
        require(reply["reason"] == pick["reason"], where)
    else:
        require(record["plans"][task] == reply["plan"] and len(reply["candidates"]) == 3, where)
        for raw, prop in zip(reply["candidates"], record["tasks"][task]):
            # The driver rounds numeric fields to two significant digits before submission.
            canonical = {key: float(f"{v:.2g}") if isinstance(v, (float, int)) else v
                         for key, v in raw.items() if key != "why"}
            require(canonical == prop["config"] and raw["why"] == prop["why"], where)


def winner(entries, floor):
    return min((e for e in entries if e["learn"] >= floor - 1e-12),
               key=lambda e: (e["dL"], e["arm"]))


def verify_selection(study, run, task, entries, choices):
    fixed = [e for e in entries if e["by"] == "seed"]
    best = winner(fixed, max(e["learn"] for e in fixed) - 0.1)
    floor = max(e["learn"] for e in entries) - 0.1 if study == "JL1" else best["learn"]
    chosen = winner(entries, floor)
    where = f"{run} {task} final"
    for key in ("arm", "config", "text"):
        require(chosen[key] == choices["rule"][task][key], where)
    agent = choices["agent"][task]
    require(any(e["arm"] == agent["arm"] and e["config"] == agent["config"]
                for e in entries), where)
    llm = run[0] in "ab"
    require(llm or agent["arm"] == chosen["arm"], where)
    return (study, run, task, best["arm"], floor, chosen["arm"], chosen["by"],
            chosen["learn"], chosen["dL"], agent["arm"] if llm else "")


def make_indices():
    calls = [("study", "run", "status", "file", "line", "time", "phase", "task", "model",
              "tokens", "prompt_sha256", "reply_sha256")]
    picks = [("study", "run", "task", "best_fixed", "floor", "rule_arm", "source",
              "learn", "dL", "llm_arm")]
    for group in "arbq":
        study = "JL1" if group in "ar" else "JL2"
        for k in range(1, 4 if study == "JL1" else 5):
            run = group + str(k)
            root = folder(run)
            status = "complete" if k < 4 else "discontinued"
            last = 3 if k < 4 else 1
            log = exchanges(run) if group in "ab" else []
            require(len(log) == (3 * last if group in "ab" else 0), run)
            ledger = read(root / "ledger_r0.json")
            require(set(ledger) == set(TASKS), run)
            for t in TASKS:
                require(tuple(e["arm"] for e in ledger[t]["entries"]) == FIXED, run)
            for phase in range(1, last + 1):
                if phase < 3:
                    record = read(root / f"proposals_r{phase}.json")
                    submitted = read(root / f"round{phase}.json")
                    after = read(root / f"ledger_r{phase}.json") if k < 4 else None
                else:
                    record = read(root / "final_choices.json")
                for pos, task in enumerate(TASKS):
                    where = f"{run} {task} phase {phase}"
                    entries = ledger[task]["entries"]
                    if log:
                        idx = 3 * (phase - 1) + pos
                        call = log[idx]
                        check_call(call, task, phase, entries, record, where)
                        path = (root / "state_backup/calls.jsonl").relative_to(ROOT).as_posix()
                        calls.append((study, run, status, path, idx + 1, call["time"],
                                      "final" if phase == 3 else phase, task, call["model"],
                                      call["usage"]["tokens"], digest(full_prompt(call).encode()),
                                      digest(call["reply"].encode())))
                    if phase == 3:
                        picks.append(verify_selection(study, run, task, entries, record))
                        continue
                    props = record["tasks"][task]
                    rows = submitted["tasks"][task]
                    explicit = [{key: e[key] for key in ("by", "why", "config")}
                                for e in rows if e["by"] != "base"]
                    require(len(props) == 3 and props == explicit, where)
                    require(all(e["by"] == ("agent" if log else "random") for e in props), where)
                    if after is None:
                        continue
                    seen = {e["arm"] for e in entries}
                    additions = []
                    for row in rows:
                        if row["arm"] not in seen:
                            seen.add(row["arm"])
                            additions.append(row)
                    actual = after[task]["entries"]
                    require(actual[:len(entries)] == entries and len(actual) == len(seen), where)
                    for row, e in zip(additions, actual[len(entries):]):
                        require(e["round"] == phase and all(e[a] == b for a, b in row.items()), where)
                if phase < 3:
                    ledger = after
    return {"calls.csv": calls, "selections.csv": picks}


def render(rows):
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", nargs=2, metavar=("RUN", "LINE"), help="Example --show b1 5")
    args = parser.parse_args()
    check_files()
    indices = make_indices()
    for name, rows in indices.items():
        require(render(rows) == (ROOT / name).read_text(encoding="utf-8"), name)
    print("Verified 54 calls from completed searches, 3 calls from b4 and 36 rule selections.")
    if args.show:
        run, line = args.show
        valid = [(row[1], str(row[4])) for row in indices["calls.csv"][1:]]
        if (run, line) not in valid:
            parser.error("Choose a run and line listed in calls.csv")
        call = exchanges(run)[int(line) - 1]
        print("\nPrompt\n\n" + full_prompt(call) + "\n\nReply\n\n" + call["reply"])


if __name__ == "__main__":
    main()
