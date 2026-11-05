"""What every LLM backend takes and returns."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # the raw JSON string the model wrote; the agent parses it


@dataclass
class LLMReply:
    text: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0      # prompt tokens served from the provider's prefix cache
    seconds: float = 0.0
    model: str = ""             # the id the server reports, not the config name
    from_cache: bool = False    # True when our disk cache answered
    finish_reason: str = ""     # why the reply ended ("stop", "length", "tool_calls"); "" if not saved

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LLMReply":
        d = dict(d)
        d["tool_calls"] = [ToolCall(**t) for t in d.get("tool_calls", [])]
        return cls(**d)

    def as_message(self) -> dict[str, Any]:
        """This reply as the assistant message to append to the history."""
        msg: dict[str, Any] = {"role": "assistant", "content": self.text or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {"id": t.id, "type": "function", "function": {"name": t.name, "arguments": t.arguments}}
                for t in self.tool_calls
            ]
        return msg


class LLM(ABC):
    @abstractmethod
    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             tool_choice: str = "auto") -> LLMReply: ...

    def cache_id(self) -> dict[str, Any]:
        """Everything besides the request that changes the reply (for the disk cache)."""
        return {"class": type(self).__name__}
