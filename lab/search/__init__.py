"""Phase 1: hybrid search.

  retrievers/  find candidates in the whole corpus (BM25, dense)
  fusion/      merge several candidate lists into one (RRF, convex)
  rerankers/   rescore a short list with a costlier model (cross-encoder)
  searcher.py  wires them together from a config
  experiment.py, evaluate.py, rankings.py  run and score experiments

Each component folder has interface.py (the contract) next to its
implementations; registry.py maps config `type:` names to classes.
"""
