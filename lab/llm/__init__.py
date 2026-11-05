"""LLM client used by phase 2's agents (and later by the HyDE rewriter and
the LLM reranker). One small interface, `LLM.chat(messages, tools)`, with
OpenAI-style message dicts in and an `LLMReply` out.

Any server that speaks the OpenAI-style API works through `OpenAICompatLLM`:
the DeepSeek API now, our own Ollama or vLLM server in phase 3. Switching is a
config change (base_url, model), not new code. Replies are cached on disk.

lab/inference (phase 3) is about running the model ourselves; this module only
talks to a server.
"""

from lab.llm.interface import LLM, LLMReply, ToolCall
from lab.llm.registry import build_llm, load_llm_config

__all__ = ["LLM", "LLMReply", "ToolCall", "build_llm", "load_llm_config"]
