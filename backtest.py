"""backtest.py: time-honest historical versions of the three tests, run on 2025 data.

Every fold has a decision date D. A model may use only 13F reports with filing_date < D, annual
reports public by D, and, for an IPO, its own registration statement filed before it listed.

Test 1/2 folds ("ipo"): for each 2025H2 listing the decision date is its listing date; each investor
contributes its latest report filed before that date. Ownership is measured at the first quarter-end
on or after the listing date, among investors that filed for that quarter; listings with >= 3 holders
are scored.
Test 3 folds ("new"): snapshot quarter Q0 (decision date just after its filing deadline), outcome
quarter Q1. Candidates are stocks trading at Q0 that the investor did not hold at Q0; stocks with < 3
new holders are dropped; four popularity groups (holders at Q0); AUC within group, mean over groups,
then over investors.
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")
QUARTERS = ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]


def load():
    h = pd.read_csv(os.path.join(D, "holdings.csv"), dtype={"manager_id": str, "stock_id": str})
    f = pd.read_csv(os.path.join(D, "filings.csv"), dtype=str)
    c = pd.read_csv(os.path.join(D, "companies.csv"), dtype=str)
    m = pd.read_csv(os.path.join(D, "manager_info.csv"), dtype={"manager_id": str})
    return h, f, c, m


H, F, C, MI = load()
STOCKS = C.stock_id.tolist()
MGRS = MI.manager_id.tolist()
SIDX = {s: i for i, s in enumerate(STOCKS)}
MIDX = {m: i for i, m in enumerate(MGRS)}


def holding_matrix(q, value=False):
    """200 x 197 matrix of positions at quarter-end q (1/0, or US$ value)."""
    X = np.zeros((len(MGRS), len(STOCKS)))
    d = H[H.quarter_end == q]
    X[d.manager_id.map(MIDX).to_numpy(), d.stock_id.map(SIDX).to_numpy()] = d.value_usd.to_numpy(float) if value else 1.0
    return X


HQ = {q: holding_matrix(q) for q in QUARTERS}
VQ = {q: holding_matrix(q, value=True) for q in QUARTERS}
FILED = {q: set(F[F.quarter_end == q].manager_id) for q in QUARTERS}
FILEDATE = {(r.manager_id, r.quarter_end): r.filing_date for r in F.itertuples()}


def info_as_of(date):
    """What a model may see at decision date `date`: per quarter, the reports filed before it.
    Returns {quarter: (holding matrix with rows of unfiled investors zeroed, mask of investors whose report is public)}."""
    out = {}
    for q in QUARTERS:
        mask = np.array([(m, q) in FILEDATE and FILEDATE[(m, q)] < date for m in MGRS])
        if mask.any():
            out[q] = (HQ[q] * mask[:, None], VQ[q] * mask[:, None], mask)
    return out


def listed_by(date):
    """Stocks trading by `date` (established, or listing_date < date)."""
    return np.array([(s.status == "established") or (isinstance(s.listing_date, str) and s.listing_date < date)
                     for s in C.itertuples()])


def first_qe_on_or_after(d):
    for q in QUARTERS + ["2026-03-31", "2026-06-30"]:
        if q >= d:
            return q
    return None


def auc(scores, y):
    """AUC with ties counting one half (Mann-Whitney)."""
    y = np.asarray(y).astype(bool)
    pos, neg = scores[y], scores[~y]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    allv = np.concatenate([pos, neg])
    ranks = pd.Series(allv).rank(method="average").to_numpy()
    rp = ranks[:len(pos)].sum()
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def cosine(Mv, Sv):
    Mn = Mv / np.linalg.norm(Mv, axis=1, keepdims=True)
    Sn = Sv / np.linalg.norm(Sv, axis=1, keepdims=True)
    return Mn @ Sn.T


# ---------------------------------------------------------------- Test 1 / Test 2 (IPO folds)
IPO25 = C[C.status == "ipo_2025H2"]


def ipo_targets():
    """For each 2025H2 listing: (stock index, outcome quarter, investor mask that filed, holder vector)."""
    out = []
    for s in IPO25.itertuples():
        q = first_qe_on_or_after(s.listing_date)
        filed = np.array([m in FILED[q] for m in MGRS])
        y = HQ[q][:, SIDX[s.stock_id]].astype(bool)
        if (y & filed).sum() >= 3:
            out.append((SIDX[s.stock_id], s.listing_date, q, filed, y))
    return out


IPO_TARGETS = ipo_targets()


IPO_FOLDS = ["2025-07-01", "2025-08-15", "2025-11-01"]  # single-submission folds (like the real test)


def test2_pairs(cos, targets):
    """Test 2 on one set of vectors: share of correct comparisons per listing pair, listed per pair."""
    out = []
    for a in range(len(targets)):
        for b in range(a + 1, len(targets)):
            (A, fa, ya), (B, fb, yb) = targets[a], targets[b]
            only_a = np.where(fa & fb & ya & ~yb)[0]
            only_b = np.where(fa & fb & yb & ~ya)[0]
            if len(only_a) == 0 or len(only_b) == 0:
                continue
            cA, cB = cos[:, A], cos[:, B]
            # cos(i,A)+cos(j,B) - cos(i,B) - cos(j,A) for all i in only_a, j in only_b
            diff = (cA[only_a] - cB[only_a])[:, None] + (cB[only_b] - cA[only_b])[None, :]
            out.append(np.mean((diff > 0) + 0.5 * (diff == 0)))
    return out


def test1_test2(score_fn, cache=None):
    """score_fn(date) -> cosine matrix (200 x 197) built with information public before `date`.
    Test 1 'rolling': each listing scored with vectors built at its own listing date.
    Test 1 / Test 2 'folds': one set of vectors per decision date, scoring the listings after it."""
    cache = {} if cache is None else cache
    per = {}
    for (j, date, q, filed, y) in IPO_TARGETS:
        if date not in cache:
            cache[date] = score_fn(date)
        per[STOCKS[j]] = auc(cache[date][filed, j], y[filed])
    fold_t1, pairs = [], []
    for D0 in IPO_FOLDS:
        if D0 not in cache:
            cache[D0] = score_fn(D0)
        cos = cache[D0]
        tg = [(j, filed, y) for (j, date, q, filed, y) in IPO_TARGETS if date >= D0]
        fold_t1 += [auc(cos[f, j], y[f]) for (j, f, y) in tg]
        pairs += test2_pairs(cos, tg)
    return float(np.nanmean(list(per.values()))), float(np.mean(fold_t1)), float(np.mean(pairs)), per, len(pairs)


# ---------------------------------------------------------------- Test 3 (new-holdings folds)
NEW_FOLDS = [  # (decision date, snapshot quarter, outcome quarter)
    ("2025-08-15", "2025-06-30", "2025-12-31"),   # two quarters ahead, like the real test
    ("2025-11-15", "2025-09-30", "2025-12-31"),   # one quarter ahead, includes 2025H2 listings
]


def test3(cos, date, q0, q1):
    trading = listed_by(date) & np.array([(s.status != "ipo_2025H2") or (s.listing_date <= q0) for s in C.itertuples()])
    X0, X1 = HQ[q0], HQ[q1]
    filed0 = np.array([m in FILED[q0] and FILEDATE[(m, q0)] < date for m in MGRS])
    filed1 = np.array([m in FILED[q1] for m in MGRS])
    new = (X0 == 0) & (X1 == 1) & filed0[:, None] & filed1[:, None]
    n_new = new.sum(axis=0)
    keep = trading & (n_new >= 3)
    pop = X0[filed0].sum(axis=0)
    idx = np.where(keep)[0]
    # four popularity groups of (nearly) equal size, by holders at q0
    order = idx[np.argsort(pop[idx], kind="stable")]
    groups = np.array_split(order, 4)
    res = []
    for i in np.where(filed0 & filed1)[0]:
        aucs = []
        for g in groups:
            g = g[X0[i, g] == 0]
            if len(g) < 3:
                continue
            y = X1[i, g] == 1
            if y.all() or (~y).all():
                continue
            aucs.append(auc(cos[i, g], y))
        if aucs:
            res.append(np.mean(aucs))
    return float(np.mean(res)), len(res), int(keep.sum())


def run_all(score_fn, label="", verbose=True):
    cache = {}
    t1, t1f, t2, per, npairs = test1_test2(score_fn, cache)
    t3 = []
    for date, q0, q1 in NEW_FOLDS:
        if date not in cache:
            cache[date] = score_fn(date)
        t3.append(test3(cache[date], date, q0, q1)[0])
    late = [v for k, v in per.items() if C.set_index("stock_id").loc[k, "listing_date"] >= "2025-10-01"]
    if verbose:
        print(f"{label:34s} T1 roll {t1:.4f} late {np.mean(late):.4f} folds {t1f:.4f} | T2 {t2:.4f} ({npairs}) | "
              f"T3 2q {t3[0]:.4f} 1q {t3[1]:.4f}", flush=True)
    return {"t1": t1, "t1_late": float(np.mean(late)), "t1_folds": t1f, "t2": t2, "t3a": t3[0], "t3b": t3[1], "per": per}
