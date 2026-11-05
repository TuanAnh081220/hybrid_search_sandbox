"""Config `type:` -> LLM backend. A config is a dict or a path to a YAML file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from lab.common.registry import Registry
from lab.llm.interface import LLM

LLMS = Registry("llm", {
    "openai-compatible": "lab.llm.openai_compat:OpenAICompatLLM",
})


def load_llm_config(cfg: dict[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(cfg, (str, Path)):
        return yaml.safe_load(Path(cfg).read_text())
    return dict(cfg)


def build_llm(cfg: dict[str, Any] | str | Path) -> LLM:
    cfg = load_llm_config(cfg)
    cfg.pop("price_per_m", None)  # read by the runner for the cost column
    use_cache = cfg.pop("cache", True)
    llm = LLMS.build(cfg)
    if use_cache:
        from lab.llm.cache import CachedLLM
        llm = CachedLLM(llm)
    return llm
