"""Name -> implementation registry, so configs and the agent refer to modules by name only.

    @register("learner", "lora_sft")
    class LoraSFT: ...

    learner = build("learner", "lora_sft", **cfg)

build() imports aprpt.<package>.<name> on first use, so implementations register themselves lazily and
heavy dependencies (simulators, torch) load only when that module is actually built.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

_REGISTRY: dict[str, dict[str, Callable[..., Any]]] = {}
_PACKAGES = {
    "env": "envs",
    "policy": "policies",
    "learner": "learners",
}


def register(kind: str, name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def deco(obj: Callable[..., Any]) -> Callable[..., Any]:
        table = _REGISTRY.setdefault(kind, {})
        if name in table and table[name] is not obj:
            raise KeyError(f"{kind} '{name}' is already registered by {table[name]!r}")
        table[name] = obj
        return obj

    return deco


def build(kind: str, name: str, **kwargs: Any) -> Any:
    if name not in _REGISTRY.get(kind, {}) and kind in _PACKAGES:
        module = f"aprpt.{_PACKAGES[kind]}.{name}"
        try:
            importlib.import_module(module)
        except ModuleNotFoundError as e:
            if e.name != module:  # the module exists but one of its dependencies is missing
                raise
    try:
        factory = _REGISTRY[kind][name]
    except KeyError:
        raise KeyError(f"unknown {kind} '{name}'; available: {available(kind)}") from None
    return factory(**kwargs)


def available(kind: str) -> list[str]:
    return sorted(_REGISTRY.get(kind, {}))
