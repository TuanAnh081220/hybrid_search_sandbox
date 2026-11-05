"""Phase 3: LLM inference, running the model ourselves: local Qwen via Ollama,
then vLLM serving configs, plus latency benchmarks (prefix caching on/off,
top-k vs latency). The client the agents use lives in lab/llm and only needs
a new base_url to talk to these servers."""
