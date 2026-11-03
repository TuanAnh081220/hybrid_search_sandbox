"""Where everything is written. All outputs live under results/:

  results/scores.csv         one row per (dataset, experiment): the headline numbers
  results/retrieved/         what each experiment returned: for every query, the
                             top docs in order (a "ranking"; papers call it a run file)
  results/tuning/            every setting tried while tuning one knob (e.g. fusion alpha)
  results/plots/             figures used by the reports
  cache/                     doc embeddings, rebuilt on demand (not a result)
"""

from pathlib import Path

RESULTS = Path("results")
SCORES_CSV = RESULTS / "scores.csv"
RETRIEVED = RESULTS / "retrieved"
TUNING = RESULTS / "tuning"
PLOTS = RESULTS / "plots"
CACHE = Path("cache")
