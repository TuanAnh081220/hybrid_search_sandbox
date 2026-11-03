"""Config "type" -> class.

A Registry maps a short name to "module:Class" and imports lazily, so heavy
libraries (torch, FAISS) load only when a config uses them. Each module keeps
its own registries (see lab/search/registry.py). A config may also name a
class directly as "some.module:SomeClass".
"""

from __future__ import annotations

import importlib
from typing import Any


class Registry:
    def __init__(self, kind: str, entries: dict[str, str]):
        self.kind = kind
        self.entries = dict(entries)

    def register(self, name: str, target: str) -> None:
        self.entries[name] = target

    def resolve(self, type_: str) -> type:
        target = self.entries.get(type_, type_)
        if ":" not in target:
            raise ValueError(f"unknown {self.kind} type {type_!r}; known: {sorted(self.entries)}")
        module, cls = target.split(":")
        return getattr(importlib.import_module(module), cls)

    def build(self, cfg: dict[str, Any]) -> Any:
        cfg = dict(cfg)
        return self.resolve(cfg.pop("type"))(**cfg)
