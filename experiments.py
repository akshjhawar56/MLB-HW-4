"""experiments.py: the time-honest 2025 backtests behind the design choices (folds defined in backtest.py).

Every row rebuilds the vectors with make_vectors.build(date, params) at each simulated decision date, using
only information dated before it, and scores 2025 versions of Tests 1-3.      python experiments.py
Columns: T1 roll = mean AUC over the 22 listings, each scored with vectors built at its listing date;
late = the 6 listings of Nov-Dec 2025 (when earlier listings' holders were already public, as in the real
test); folds = vectors built once at 1 Jul, 15 Aug or 1 Nov 2025 for the listings after that date;
T2 = Test 2 on those folds; T3 2q / 1q = June 2025 -> December 2025 and September -> December 2025.
"""
import sys

import numpy as np

import backtest as bt
import make_vectors as mv

F = mv.FINAL_PARAMS


def score(params, label):
    ext = mv.load_external(params["model"])

    def f(date):
        S, M = mv.build(date, params, ext)
        return bt.cosine(M, S)
    return bt.run_all(f, label)


ABLATIONS = [
    ("holdings factors only", {**F, "content": False, "appetite": False}),
    ("+ IPO appetite (share of recent IPOs held)", {**F, "content": False, "c_total": 0.0, "c_share": 0.0}),
    ("+ portfolio size and large-cap share", {**F, "content": False}),
    ("+ content (final model)", F),
]
MODELS = [(f"text model: {m}", {**F, "model": m}) for m in ["bge", "gte", "mpnet", "e5", "e5+mpnet"]]
DIMS = [(f"split {k}+{r}", {**F, "k_cf": k, "r_content": r}) for k, r in [(6, 7), (7, 6), (9, 4), (10, 3)]]


def main():
    rng = np.random.default_rng(0)
    bt.run_all(lambda d: rng.normal(size=(len(mv.MGRS), len(mv.STOCKS))), "random")
    groups = {"ablations": ABLATIONS, "models": MODELS, "dims": DIMS}
    for g in (sys.argv[1:] or ["ablations"]):
        for label, P in groups[g]:
            score(P, label)


if __name__ == "__main__":
    main()
