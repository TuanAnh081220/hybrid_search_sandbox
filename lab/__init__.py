"""Learning sandbox, one module per goal from the project outline:

  search/     phase 1: hybrid search (BM25 + dense, fusion, reranking)
  agents/     phase 2: agents that call search as a tool
  inference/  phase 2: serving and benchmarking LLMs (vLLM)
  common/     data types, datasets and the config registry shared by all three

Dependencies point one way: agents use search and inference; search never
imports agents or inference.
"""
