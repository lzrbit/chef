"""Shared prompt prefix, response parser and fixed operating-point rule."""
import json
import re

MARGIN = 0.10
SYSTEM = ("你是机器人后训练实验里负责缓解灾难性遗忘的 agent。你可以组合方法、调参数，用短程探针评估候选配置，"
          "最后为每个任务选一个配置去做正式训练。按要求只输出一个 JSON 对象。")


def parse_reply(text: str) -> dict | None:
    """Extract the JSON object using the original agent's parsing rule."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        obj = json.loads(m.group(0)) if m else None
    except ValueError:
        obj = None
    return obj if isinstance(obj, dict) else None


def pct(x) -> str:
    return "–" if x is None else f"{100 * x:+.0f}"


def s1(e: dict) -> tuple:
    """Seed 1000's (learning proxy, dL): every entry has seed 1000, paired in data order and scaling base."""
    x = e["seeds"].get("1000") or {}
    return x.get("learn"), x.get("dL")


def complete(e: dict) -> bool:
    return e["learn"] is not None and e["dL"] is not None


def rule_order(entries: list[dict]) -> list[dict]:
    """The fixed rule's candidates in its order: seed 1000's learning proxy at least the best minus 10 points, then
    the smallest dL first."""
    ok = [e for e in entries if None not in s1(e)]
    if not ok:
        return []
    best = max(s1(e)[0] for e in ok)
    return sorted((e for e in ok if s1(e)[0] >= best - MARGIN - 1e-12), key=lambda e: (s1(e)[1], e["arm"]))


def rule_pick(entries: list[dict]) -> dict | None:
    order = rule_order(entries)
    return order[0] if order else None
