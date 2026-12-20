#!/usr/bin/env python3
"""CHEF proposal and selection interface. The caller supplies a reply function."""
import argparse
import json
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cl"))
import jl_schema as S
from agent_loop import SYSTEM, complete, parse_reply, pct, rule_pick, s1

SYSTEM_NOTE = "你是机器人后训练实验里的 agent，同时负责“学得多”和“忘得少”。"

INTRO = """任务：{n}，指令“{instr}”。要用主程序 {p} 的修复数据，对机器人策略 π0.5（原模型 v044）做 LoRA 后训练。后训练会让模型在别的已会任务上掉点（灾难性遗忘）。

{goal}

一个配置有 6 个参数（都可以组合）：
- data：p 只用修复数据；rep20 是修复数据加约 20% 学生自己在旧任务上的成功回合；mixF 是两个修复程序的成功数据各一半。
- lam：KL 锚，把动作速度场拉向原模型；0 表示不用，否则 0.05–5，越大越保守。
- tau0：ConSFT 按样本损失降权；null 表示不用，否则 0.1–10，越小越保守。
- alpha：训完后把 LoRA 的改动乘以 alpha（RETAIN 做法），{alo:g}–1.0，1.0 表示不缩放；只改 alpha 的配置直接缩放同一底座，便宜。
- lr：学习率，5e-5 到 5e-4（默认 1e-4）。
- steps_mult：训练步数相对默认步数的倍数，0.5–{shi:g}（默认 1）。步数越多越贵。
所有配置都用屏蔽了补齐动作的 flow-matching 损失。

探针：每个配置按正式训练的配方完整训一次（种子 1000），测两个代理：
- 学习代理：该任务 60 个开发布局上的成功率减去原模型的（原模型是 {v:.0f}%），单位百分点，越高越好；60 个回合，噪声约 ±12 个点。
- 遗忘代理 ΔL：别的任务示范上 flow-matching 损失的平均增量，越大预计遗忘越多；它和正式训练后掉点的相关约 −0.8。
成本：一个新的底座配置约 0.5–1.5 GPU 小时（steps_mult 为 1 时；越大越贵，3 倍约 3–4 GPU 小时）；只改 alpha 的约 0.2 GPU 小时。

这个任务已经试过的配置（“–”表示探针没有结果）：
{table}
"""
# Reconstruct the exact historical cost sentence used for each study.
if not S.JL2:
    INTRO = INTRO.replace("steps_mult 为 1 时；越大越贵，3 倍约 3–4 GPU 小时", "steps_mult 越大越贵")
ROUND = """
别的两个任务目前按规则看较好的配置（任务不同，只供参考）：
{others}

这是第 {r} 轮，共 {k} 轮。本轮最多提 {m} 个新配置，不要重复表里已有结果的配置。所有轮次结束后，你会从表里有结果的配置中选一个做正式训练。
只输出一个 JSON 对象：{{"plan": "一两句：这一轮想弄清什么", "candidates": [{{"data": "p", "lam": 0.3, "tau0": null, "alpha": 1.0, "lr": 2e-4, "steps_mult": 1.5, "why": "一句话"}}]}}"""
FINAL = """
所有探针都已跑完。从上表里有结果的配置中选一个做正式训练（完整步数，两个新种子）。
只输出一个 JSON 对象：{"final": 表中的序号, "reason": "两三句理由"}"""


def table(entries: list) -> str:
    rows = ["| 序号 | 配置 | 学习代理 | ΔL |", "|---|---|---|---|"]
    for i, e in enumerate(entries, 1):
        lr, dl = s1(e) if complete(e) else (e.get("learn"), e.get("dL"))
        rows.append(f"| {i} | {e['text']} | {pct(lr)} | {'–' if dl is None else f'{dl:.4f}'} |")
    return "\n".join(rows)


def others(led: dict, n: str) -> str:
    out = []
    for m, t in led.items():
        if m != n:
            ok = sorted((e for e in t["entries"] if complete(e)), key=lambda e: -s1(e)[0])[:3]
            if ok:
                out.append(f"- {m}：" + "；".join(f"{e['text']}（学习 {pct(s1(e)[0])}，ΔL {s1(e)[1]:.4f}）" for e in ok))
    return "\n".join(out) or "（还没有）"


GOAL1 = "目标：最后从试过的配置里选一个做正式训练。正式训练后的学习收益不能比试过的配置里最好的低 10 个点以上；在此前提下，别的任务上的遗忘越小越好。"
GOAL2 = ("目标：最后从试过的配置里选一个做正式训练。选择的前提：学习代理不低于最好的固定方法（本任务是 {bf}，学习代理 {x}）；"
         "在这个前提下，别的任务上的遗忘（ΔL）越小越好。所以有用的新配置是：学习代理不低于 {x}、ΔL 比现有满足条件的配置更小的。")


def pick(entries: list) -> dict | None:
    """The fixed rule of this version: jl2's rule_v2, else jl1's (agent_loop.rule_pick)."""
    return S.rule_v2(entries)[0] if S.JL2 else rule_pick(entries)


def intro(n: str, t: dict) -> str:
    goal = GOAL1
    if S.JL2:
        bf = S.rule_v2(t["entries"])[1]
        goal = GOAL2.format(bf=bf["text"], x=pct(s1(bf)[0])) if bf else GOAL1
    return INTRO.format(n=n, instr=t["instruction"], p=t["primary"], v=100 * (t["v044_rate"] or 0), table=table(t["entries"]),
                        goal=goal, alo=S.ALPHA[0], shi=S.STEPS_MULT[1])


def propose(ask, led: dict, n: str, r: int, k: int, m: int) -> tuple[list, str]:
    t = led[n]
    have = {e["arm"] for e in t["entries"] if complete(e)}
    user = SYSTEM_NOTE + "\n\n" + intro(n, t) + ROUND.format(others=others(led, n), r=r, k=k, m=m)
    best, best_plan, extra = [], "", ""
    for attempt in range(2):
        obj = ask(f"round {r} {n} try {attempt + 1}", user + extra)
        cands = obj.get("candidates") if obj else None
        good, errors = [], []
        for item in (cands if isinstance(cands, list) else [])[:m]:
            try:
                c = S.canon(item)
            except ValueError as e:
                errors.append(f"{json.dumps(item, ensure_ascii=False)}：{e}")
                continue
            if S.arm(c) in have or any(S.arm(c) == S.arm(g["config"]) for g in good):
                errors.append(f"{S.text(c)}：表里已有结果或本轮重复")
                continue
            good.append({"config": c, "why": str(item.get("why", "")), "by": "agent"})
        if obj is None:
            errors.append("回答不是一个 JSON 对象")
        if len(good) > len(best):
            best, best_plan = good, str((obj or {}).get("plan", ""))
        if good and not errors:
            break
        extra = "\n\n上一次的回答有问题：" + "；".join(errors or ["没有可用的候选"]) + "。请按要求重新输出整个 JSON 对象。"
    return best, best_plan


def choose(ask, led: dict, n: str) -> tuple[dict | None, str]:
    t = led[n]
    base = SYSTEM_NOTE + "\n\n" + intro(n, t) + FINAL
    user = base
    for attempt in range(2):
        obj = ask(f"final {n} try {attempt + 1}", user)
        i = (obj or {}).get("final")
        if isinstance(i, int) and not isinstance(i, bool) and 1 <= i <= len(t["entries"]):
            e = t["entries"][i - 1]
            if complete(e):
                return e, str(obj.get("reason", ""))
            user = base + f"\n\n上一次选的第 {i} 行没有完整的探针结果，不能选。请从有结果的行里重新选。"
        else:
            user = base + "\n\n上一次的回答里 final 不是表中的序号，请重新输出。"
    return None, ""


def random_config(rng: random.Random) -> dict:
    """A uniform draw over the joint space: data uniform; lam off or log-uniform, tau0 off or log-uniform (each half the
    time); lr log-uniform; steps_mult uniform; alpha 1 or uniform on [ALPHA low end, 0.95] (half the time)."""
    lu = lambda lo, hi: math.exp(rng.uniform(math.log(lo), math.log(hi)))  # noqa: E731
    return S.canon({"data": rng.choice(S.DATA), "lam": lu(*S.LAM) if rng.random() < 0.5 else 0.0,
                    "tau0": lu(*S.TAU0) if rng.random() < 0.5 else None, "lr": lu(*S.LR),
                    "steps_mult": rng.uniform(*S.STEPS_MULT), "alpha": 1.0 if rng.random() < 0.5 else rng.uniform(S.ALPHA[0], 0.95)})


def random_props(led: dict, tag: str, r: int, m: int) -> dict:
    rng = random.Random(f"{'jl2' if S.JL2 else 'jl'}:{tag}:{r}")
    out = {"tasks": {}}
    for n, t in led.items():
        have, picks = {e["arm"] for e in t["entries"] if complete(e)}, []
        while len(picks) < m:
            c = random_config(rng)
            if S.arm(c) not in have | {S.arm(p["config"]) for p in picks}:
                picks.append({"config": c, "why": "随机搜索", "by": "random"})
        out["tasks"][n] = picks
    return out



def proposals(ask, ledger: dict, tag: str, rnd: int) -> dict:
    """Three candidates per task. Each search uses only its own current ledger."""
    if tag.startswith(("r", "q")):
        return random_props(ledger, tag, rnd, 3)
    result = {"tasks": {}, "plans": {}}
    for task in ledger:
        candidates, plan = propose(ask, ledger, task, rnd, 2, 3)
        result["tasks"][task] = candidates
        result["plans"][task] = plan
    return result


def final_choices(ask, ledger: dict, tag: str) -> dict:
    result = {"tasks": {}, "agent": {}, "rule": {}}
    for task, data in ledger.items():
        fixed = pick(data["entries"])
        if fixed is None:
            raise ValueError(f"{task} has no eligible configuration")
        agent, reason = ((fixed, "随机搜索：规则选择") if tag.startswith(("r", "q"))
                         else choose(ask, ledger, task))
        if agent is None:
            raise ValueError(f"{task} has no valid nomination")
        result["agent"][task] = {k: agent[k] for k in ("config", "arm", "text")}
        result["agent"][task]["reason"] = reason
        result["rule"][task] = {k: fixed[k] for k in ("config", "arm", "text")}
        result["tasks"][task] = [agent["config"]]
        if fixed["arm"] != agent["arm"]:
            result["tasks"][task].append(fixed["config"])
    return result


class Recorded:
    """Replay stored text, with exact equality checks for regenerated prompts."""

    def __init__(self, path: Path):
        self.calls = {}
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                call = json.loads(line)
                if call["what"] in self.calls:
                    raise ValueError(f"duplicate call in {path}")
                self.calls[call["what"]] = call
        self.used = set()

    def __call__(self, what, user):
        call = self.calls[what]
        if call["user"] != user:
            raise ValueError(f"Prompt differs from recording for {what}")
        self.used.add(what)
        return parse_reply(call["reply"])


def live(model: str, calls: Path):
    """Use a user-selected Codex CLI model only on explicit request."""
    def ask(what, user):
        with tempfile.TemporaryDirectory() as tmp:
            answer = Path(tmp) / "reply.txt"
            subprocess.run(["codex", "exec", "-m", model, "-s", "read-only",
                            "--skip-git-repo-check", "--ephemeral", "-C", tmp, "-o", str(answer), "-"],
                           input=SYSTEM + "\n\n" + user, check=True, text=True, timeout=900)
            reply = answer.read_text(encoding="utf-8")
        item = dict(what=what, model=model, user=user, reply=reply)
        with calls.open("a", encoding="utf-8") as f:
            print(json.dumps(item, ensure_ascii=False), file=f)
        return parse_reply(reply)
    return ask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=[g + str(i) for g in ("bq" if S.JL2 else "ar") for i in range(1, 4)])
    parser.add_argument("stage", choices=["1", "2", "final"])
    parser.add_argument("ledger", type=Path)
    parser.add_argument("output", type=Path, help="new JSON file")
    parser.add_argument("--live-model", help="explicitly send prompts to this model using Codex CLI")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    led = json.loads(args.ledger.read_text(encoding="utf-8"))
    recorded = Path(__file__).resolve().parents[2] / "records" / "jloop" / ("loop_" + args.tag)
    ask = (live(args.live_model, args.output.with_suffix(".calls.jsonl")) if args.live_model
           else Recorded(recorded / "state_backup" / "calls.jsonl"))
    result = (final_choices(ask, led, args.tag) if args.stage == "final"
              else proposals(ask, led, args.tag, int(args.stage)))
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(result, ensure_ascii=False, indent=1), file=f)


if __name__ == "__main__":
    main()
