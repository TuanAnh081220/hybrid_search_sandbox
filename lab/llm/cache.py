"""Disk cache for LLM replies: one JSON file per exact request.

The key is a hash of the request (messages, tools, tool_choice) plus the
backend's settings (address, model, temperature, ...). With temperature 0 a
rerun of a crashed job, or re-scoring, costs nothing and gives the same
answers. A hit keeps the original `seconds`, so timings stay real.

Writes go to a temp file, then os.replace, so several threads can share it.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

from lab.common.paths import LLM_CACHE
from lab.llm.interface import LLM, LLMReply


class CachedLLM(LLM):
    def __init__(self, inner: LLM, cache_dir: str | Path = LLM_CACHE):
        self.inner = inner
        self.cache_dir = Path(cache_dir)
        self.hits = self.misses = 0  # a miss is a real call to the backend
        self._count_lock = threading.Lock()

    def cache_id(self) -> dict[str, Any]:
        return self.inner.cache_id()

    def key(self, messages, tools, tool_choice) -> str:
        blob = json.dumps({"llm": self.inner.cache_id(), "messages": messages, "tools": tools,
                           "tool_choice": tool_choice if tools else None},
                          sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def chat(self, messages, tools=None, tool_choice="auto") -> LLMReply:
        path = self._path(self.key(messages, tools, tool_choice))
        if path.exists():
            reply = LLMReply.from_dict(json.loads(path.read_text()))
            reply.from_cache = True
            with self._count_lock:
                self.hits += 1
            return reply
        with self._count_lock:
            self.misses += 1
        reply = self.inner.chat(messages, tools, tool_choice)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(reply.to_dict(), f, ensure_ascii=False)
        os.replace(tmp, path)
        return reply
