"""Learning sandbox, one module per goal from the project outline:

  search/     phase 1: hybrid search (BM25 + dense, fusion, reranking)
  agents/     phase 2: agents that call search as a tool
  inference/  phase 2: serving and benchmarking LLMs (vLLM)
  common/     data types, datasets and the config registry shared by all three

Dependencies point one way: agents use search and inference; search never
imports agents or inference.
"""

import os
import sys

# On macOS, PyTorch and FAISS each bring their own OpenMP runtime, and dense search
# segfaults at the first query when both run multi-threaded. One OpenMP thread avoids
# it. setdefault: a value set in the shell still wins.
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

