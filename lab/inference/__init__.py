"""Phase 3: LLM inference. Holds the OpenAI-compatible client that phase 2's
agents use (DeepSeek API first), then local Qwen via Ollama and vLLM serving
configs, plus latency benchmarks (prefix caching on/off, top-k vs latency)."""
