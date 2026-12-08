"""make_vectors.py: build stocks.csv and managers.csv, 16 numbers per stock and per investor.

Runs offline from the four supplied files in data/ and external.parquet (EDGAR text embeddings, dated SIC
codes, 13F cover-page totals; see build_external.py). Closed-form linear algebra in float64 with no random
numbers, so reruns give the same tables.          Usage:  python make_vectors.py

Score model (before conversion to cosine), for investor i and stock j:
    score(i, j) = u_i . v_j                      holdings factors (8)    rank-8 SVD of the holdings matrix
                + a_i * n_j                      IPO appetite (1)        n_j = 1 for a listing, 0 otherwise
                + c_i . w_j                      content directions (5)  reduced-rank regression on text/sector
A new listing has no holders, so its v_j is predicted from its content by ridge regression.
Two padding coordinates make every investor vector one length and every stock vector another, so
cos(i, j) = score(i, j) / constant for every pair.
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
EXTERNAL = os.path.join(HERE, "external.parquet")
# Decision date, exclusive: only information dated before 3 March 2026, i.e. public by 2 March 2026, is used
# (a 2026 listing additionally uses its own registration statement filed before it listed).
CUTOFF = "2026-03-03"
K = 16

FINAL_PARAMS = dict(
    k_cf=8,             # holdings factors
    sold_weight=0.5,    # position held earlier in 2025 but sold by the latest report
    add_weight=0.3,     # extra weight on a position new in the latest report
    row_norm=0.5,       # rows of the holdings matrix divided by (row sum) ** row_norm
    sv_pow=0.5,         # stock factors V * s**sv_pow, investor factors U * s
    model="e5+mpnet",   # text embeddings used (approved models, columns of external.parquet)
    k_text=16,          # whitened principal components of the text embeddings
    w_sector=1.0,       # weight of the 12 SIC-sector indicators
    lam_map=100.0,      # ridge penalty, content -> holdings factors
    r_content=5,        # content directions (reduced-rank regression)
    lam_rrr=10.0,       # ridge penalty of the reduced-rank regression
    prior_strength=10.0,  # empirical-Bayes prior weight (in listings) for the IPO appetite
    c_total=0.01,       # appetite: + z(log number of positions in the whole 13F report)
    c_share=0.01,       # appetite: - z(share of those positions that are among the 197 stocks)
    content=True,       # ablations only (experiments.py): False drops steps 2 and 3
    appetite=True,      # ablations only (experiments.py): False drops step 4
)

# ------------------------------------------------------------------ supplied data
H = pd.read_csv(os.path.join(DATA, "holdings.csv"), dtype={"manager_id": str, "stock_id": str, "quarter_end": str,
                                                          "filing_date": str})
F = pd.read_csv(os.path.join(DATA, "filings.csv"), dtype=str)
C = pd.read_csv(os.path.join(DATA, "companies.csv"), dtype=str)
MI = pd.read_csv(os.path.join(DATA, "manager_info.csv"), dtype={"manager_id": str})
STOCKS, MGRS = C.stock_id.tolist(), MI.manager_id.tolist()
NS, NM = len(STOCKS), len(MGRS)
SIDX, MIDX = {s: i for i, s in enumerate(STOCKS)}, {m: i for i, m in enumerate(MGRS)}
LISTED = pd.to_datetime(C.listing_date).to_numpy()
ESTABLISHED = (C.status == "established").to_numpy()
QUARTERS = sorted(H.quarter_end.unique())


def reports_before(asof):
    """For each quarter-end: the positions in the 13F reports filed before `asof` (1/0), and who filed."""
    out = []
    for q in QUARTERS:
        f = F[(F.quarter_end == q) & (F.filing_date < asof)]
        if f.empty:
            continue
        filed = np.zeros(NM, bool)
        filed[f.manager_id.map(MIDX).to_numpy()] = True
        h = H[(H.quarter_end == q) & (H.filing_date < asof)]
        X = np.zeros((NM, NS))
        X[h.manager_id.map(MIDX).to_numpy(), h.stock_id.map(SIDX).to_numpy()] = 1.0
        out.append((q, X, filed))
    return out


def trading_before(asof):
    """Stocks with a market (and so possibly holders) before the decision date."""
    return ESTABLISHED | (LISTED < np.datetime64(asof))


# ------------------------------------------------------------------ external data (EDGAR)
SECTORS = ["health", "tech", "energy", "utilities", "finance", "realestate", "media_telecom", "materials",
           "staples", "consumer", "industrial", "other"]


def sic_sector(sic):
    """Coarse sector of a 4-digit SIC code (a fixed mapping; nothing is fitted)."""
    try:
        x = int(float(sic))
    except (TypeError, ValueError):
        return "other"
    if 2830 <= x <= 2836 or 3841 <= x <= 3851 or 8000 <= x <= 8099 or x in (8731, 5122, 5047):
        return "health"
    if 3570 <= x <= 3579 or 3660 <= x <= 3679 or 3812 <= x <= 3829 or 7370 <= x <= 7379 or x == 3559:
        return "tech"
    if 1300 <= x <= 1399 or 2900 <= x <= 2999 or x in (4610, 4612, 4613, 4922, 4923):
        return "energy"
    if 4900 <= x <= 4999:
        return "utilities"
    if 6000 <= x <= 6799:
        return "realestate" if x == 6798 else "finance"
    if 4800 <= x <= 4899 or 2700 <= x <= 2799 or 7800 <= x <= 7899:
        return "media_telecom"
    if 1000 <= x <= 1499 or 2800 <= x <= 2899 or 3300 <= x <= 3399 or 2600 <= x <= 2699:
        return "materials"
    if 2000 <= x <= 2199 or 5400 <= x <= 5499:
        return "staples"
    if 5000 <= x <= 5999 or 7000 <= x <= 7299 or 3711 <= x <= 3716 or 2300 <= x <= 2399:
        return "consumer"
    if 3400 <= x <= 3569 or 3580 <= x <= 3659 or 3700 <= x <= 3799 or 1500 <= x <= 1799 or 4000 <= x <= 4799 \
            or 7300 <= x <= 7369 or 8700 <= x <= 8799:
        return "industrial"
    return "other"


def load_external(model=FINAL_PARAMS["model"]):
    """Filing table, its text embeddings for `model` ("a+b" concatenates two models) and 13F cover totals."""
    ext = pd.read_parquet(EXTERNAL)
    docs = ext[ext.kind == "filing"].reset_index(drop=True)
    emb = np.column_stack([docs[[c for c in ext.columns if c.startswith(f"{m}_")]].to_numpy(np.float64)
                           for m in model.split("+")])
    cover = ext[ext.kind == "cover13f"].reset_index(drop=True)
    return {"docs": docs, "emb": emb, "cover": cover}


def stock_documents(asof, ext):
    """Row of the external table used for each stock at `asof`: an established stock's latest annual report
    filed before `asof`; a listing's last registration statement before it listed."""
    docs = ext["docs"]
    pick = np.full(NS, -1)
    for i, s in enumerate(STOCKS):
        d = docs[docs.stock_id == s]
        if ESTABLISHED[i]:
            d = d[d.filing_date < asof]
        if len(d):
            pick[i] = d.sort_values("filing_date").index[-1]
    return pick


def content_features(asof, ext, known, P):
    """Content matrix Z (197 x 29): whitened text principal components fitted on the stocks trading before
    `asof` only, 12 sector indicators from the dated SIC code, and a new-listing flag."""
    pick = stock_documents(asof, ext)
    ok = pick >= 0
    E = np.zeros((NS, ext["emb"].shape[1]))
    E[ok] = ext["emb"][pick[ok]]
    E[~ok] = E[ok & known].mean(0)
    mu = E[known].mean(0)
    _, s, V = svd_k(E[known] - mu, P["k_text"])
    T = (E - mu) @ V / (s / np.sqrt(known.sum()))
    sic = [ext["docs"].sic.iloc[j] if j >= 0 else "" for j in pick]
    sec = np.array([[sic_sector(x) == k for k in SECTORS] for x in sic], float)
    return np.column_stack([T, P["w_sector"] * sec, (~ESTABLISHED).astype(float)])


def portfolio_size(asof, ext):
    """Number of positions in each investor's whole 13F report, latest report public before `asof`:
    December 2025 from manager_info.csv when that report is public, else the 13F cover pages."""
    out = np.full(NM, np.nan)
    c = ext["cover"]
    c = c[(c.filing_date.astype(str) < asof)
          & ((c.form == "13F-HR") | c.amendment_type.fillna("").astype(str).str.upper().str.contains("RESTATEMENT"))]
    for r in c.sort_values(["quarter_end", "filing_date"]).groupby("manager_id").tail(1).itertuples():
        if r.manager_id in MIDX:
            out[MIDX[r.manager_id]] = float(r.entries)
    dec = F[(F.quarter_end == "2025-12-31") & (F.filing_date < asof)].manager_id
    for m in dec:
        out[MIDX[m]] = float(MI.total_positions_dec2025.iloc[MIDX[m]])
    return out


# ------------------------------------------------------------------ linear-algebra helpers
def svd_k(A, k):
    """Top-k singular triplets, each sign fixed so the largest-magnitude entry of V's column is positive."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    U, s, V = U[:, :k], s[:k], Vt[:k].T
    sg = np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(V.shape[1])])
    sg[sg == 0] = 1.0
    return U * sg, s, V * sg


def ridge(X, Y, lam):
    """argmin_B ||Y - X B||^2 + lam ||B||^2."""
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)


def zscore(x, ok):
    z = np.zeros(len(x))
    z[ok] = (x[ok] - x[ok].mean()) / (x[ok].std() + 1e-12)
    return z


def to_cosine(Mv, Sv):
    """Append two coordinates so every investor vector has length R_m and every stock vector length R_s;
    then cos(m, s) = m.s / (R_m R_s) for every pair. Rows are scaled to unit length (cosine unchanged)."""
    nm, ns = np.linalg.norm(Mv, axis=1), np.linalg.norm(Sv, axis=1)
    Rm, Rs = nm.max() * (1 + 1e-3), ns.max() * (1 + 1e-3)
    Mp = np.column_stack([Mv, np.sqrt(Rm ** 2 - nm ** 2), np.zeros(len(Mv))]) / Rm
    Sp = np.column_stack([Sv, np.zeros(len(Sv)), np.sqrt(Rs ** 2 - ns ** 2)]) / Rs
    return Mp, Sp


# ------------------------------------------------------------------ the model
def build(asof=CUTOFF, P=None, ext=None, return_parts=False):
    """Vectors (stocks 197 x 16, investors 200 x 16) from information dated before `asof` only."""
    P = {**FINAL_PARAMS, **(P or {})}
    ext = load_external(P["model"]) if ext is None else ext
    known = trading_before(asof)
    cold = ~known

    # latest public report of each investor; positions sold since an earlier 2025 report; new positions
    X, prev, ever = np.zeros((NM, NS)), np.zeros((NM, NS)), np.zeros((NM, NS))
    have, had_prev = np.zeros(NM, bool), np.zeros(NM, bool)
    for q, Xq, filed in reports_before(asof):
        prev[filed & have] = X[filed & have]
        had_prev |= filed & have
        X[filed] = Xq[filed]
        have |= filed
        ever = np.maximum(ever, Xq)
    sold = ever * (1 - X)
    added = X * (1 - prev) * had_prev[:, None]

    # 1. holdings factors: rank-k SVD of the row-normalised holdings of stocks trading before asof
    R = (X + P["sold_weight"] * sold + P["add_weight"] * added)[:, known]
    Rn = R / np.maximum(R.sum(1, keepdims=True), 1.0) ** P["row_norm"]
    _, s, V = svd_k(Rn[have], P["k_cf"])
    Mf = Rn @ V                                   # investor factors (= U s for the investors in the fit)
    Mf[~have] = Mf[have].mean(0)
    Sf = np.zeros((NS, P["k_cf"]))
    Sf[known] = V * s ** P["sv_pow"]

    Sc, Mc = np.zeros((NS, P["r_content"])), np.zeros((NM, P["r_content"]))
    if P["content"]:
        # 2. new listings: ridge map from content features to the stock factors (fitted on known stocks)
        Z = content_features(asof, ext, known, P)
        A = ridge(Z[known], Sf[known], P["lam_map"])
        Sf[cold] = Z[cold] @ A

        # 3. content directions: reduced-rank ridge regression of each investor's de-meaned row on Z
        Y = Rn[have] - Rn[have].mean(1, keepdims=True)
        B = ridge(Z[known], Y.T, P["lam_rrr"])
        _, _, Vf = svd_k(Z[known] @ B, P["r_content"])
        Sc = Z @ B @ Vf
        Mc[have] = Vf
        Mc[~have] = Vf.mean(0)

    # 4. IPO appetite: empirical-Bayes share of the recent listings held, plus portfolio shape
    recent = (~ESTABLISHED) & known & (LISTED >= np.datetime64(asof) - np.timedelta64(365, "D"))
    n_recent, held = recent.sum(), X[:, recent].sum(1)
    app = np.zeros(NM)
    if n_recent:
        p0 = (held[have] / n_recent).mean()
        app = (held + P["prior_strength"] * p0) / (n_recent + P["prior_strength"])
        app[~have] = p0
    size = portfolio_size(asof, ext)
    ok = have & np.isfinite(size) & (size > 0)
    app += P["c_total"] * zscore(np.log1p(np.nan_to_num(size)), ok)
    app -= P["c_share"] * zscore(X.sum(1) / np.where(ok, size, 1.0), ok)
    if not P["appetite"]:
        app = np.zeros(NM)
    listing = (~ESTABLISHED).astype(float)

    Mv = np.column_stack([Mf, app, Mc])           # 8 + 1 + 5 = 14
    Sv = np.column_stack([Sf, listing, Sc])
    Mv, Sv = to_cosine(Mv, Sv)                    # + 2 = 16
    assert Mv.shape[1] == K and Sv.shape[1] == K
    return (Sv, Mv) if not return_parts else (Sv, Mv, locals())


def main():
    S, M = build(CUTOFF)
    cols = [f"d{j}" for j in range(1, K + 1)]
    pd.concat([pd.DataFrame({"stock_id": STOCKS}), pd.DataFrame(S, columns=cols)], axis=1).to_csv(
        os.path.join(HERE, "stocks.csv"), index=False, float_format="%.10f", encoding="utf-8")
    pd.concat([pd.DataFrame({"manager_id": MGRS}), pd.DataFrame(M, columns=cols)], axis=1).to_csv(
        os.path.join(HERE, "managers.csv"), index=False, float_format="%.10f", encoding="utf-8")
    print(f"wrote stocks.csv {S.shape} and managers.csv {M.shape}")


if __name__ == "__main__":
    main()
