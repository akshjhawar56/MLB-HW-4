"""robustness.py: how firm the evidence behind design.md is.        python robustness.py

Uses the time-honest folds of backtest.py and make_vectors.build; the submitted vectors are not changed.
Every set of vectors is built once per decision date from information public before it.
  1. Test 1 per listing: listings before any earlier listing's holders were public (July-September 2025)
     against later ones; what holdings/appetite and company content each add (paired bootstrap).
  2. Test 2: one set of vectors per decision date; unique listings and eligible listing pairs per window,
     how windows reuse outcomes, paired bootstrap over listings, and dropping each listing in turn.
  3. Test 3 by popularity group, on a separate outcome quarter (March -> September 2025), and for nearby
     parameter settings (each halved or doubled).
Bootstrap: 2,000 resamples of listings (or investors), seed 0; intervals are 95% percentile intervals.
"""
import numpy as np

import backtest as bt
import make_vectors as mv

F = mv.FINAL_PARAMS
B = 2000
T3_WINDOWS = bt.NEW_FOLDS + [("2025-05-16", "2025-03-31", "2025-09-30")]  # last: separate outcome quarter
EARLY_END = "2025-10-01"  # before October no 2025 listing's holders could be public (first quarter-end 30 Sep)


def scorer(P, ext):
    memo = {}

    def f(date):
        if date not in memo:
            S, M = mv.build(date, P, ext)
            memo[date] = bt.cosine(M, S)
        return memo[date]
    return f


def t2_pairs(cos, targets):
    """As backtest.test2_pairs, but keeps the two listings of each pair."""
    out = []
    for a in range(len(targets)):
        for b in range(a + 1, len(targets)):
            (A, fa, ya), (Bj, fb, yb) = targets[a], targets[b]
            only_a = np.where(fa & fb & ya & ~yb)[0]
            only_b = np.where(fa & fb & yb & ~ya)[0]
            if len(only_a) == 0 or len(only_b) == 0:
                continue
            cA, cB = cos[:, A], cos[:, Bj]
            diff = (cA[only_a] - cB[only_a])[:, None] + (cB[only_b] - cA[only_b])[None, :]
            out.append((A, Bj, float(np.mean((diff > 0) + 0.5 * (diff == 0)))))
    return out


def t3_detail(cos, date, q0, q1):
    """As backtest.test3, keeping each investor's AUC in each popularity group."""
    C = bt.C
    trading = bt.listed_by(date) & np.array([(s.status != "ipo_2025H2") or (s.listing_date <= q0)
                                              for s in C.itertuples()])
    X0, X1 = bt.HQ[q0], bt.HQ[q1]
    filed0 = np.array([m in bt.FILED[q0] and bt.FILEDATE[(m, q0)] < date for m in bt.MGRS])
    filed1 = np.array([m in bt.FILED[q1] for m in bt.MGRS])
    new = (X0 == 0) & (X1 == 1) & filed0[:, None] & filed1[:, None]
    keep = trading & (new.sum(axis=0) >= 3)
    pop = X0[filed0].sum(axis=0)
    idx = np.where(keep)[0]
    groups = np.array_split(idx[np.argsort(pop[idx], kind="stable")], 4)
    per = {}
    for i in np.where(filed0 & filed1)[0]:
        g_auc = np.full(4, np.nan)
        for k, g in enumerate(groups):
            g = g[X0[i, g] == 0]
            if len(g) < 3:
                continue
            y = X1[i, g] == 1
            if y.all() or (~y).all():
                continue
            g_auc[k] = bt.auc(cos[i, g], y)
        if not np.isnan(g_auc).all():
            per[i] = g_auc
    return per, [(int(pop[g].min()), int(pop[g].max()), len(g)) for g in groups]


def evaluate(P, ext):
    f = scorer(P, ext)
    t1 = {j: bt.auc(f(date)[filed, j], y[filed]) for (j, date, q, filed, y) in bt.IPO_TARGETS}
    folds, pairs, t1f = {}, [], []
    for D0 in bt.IPO_FOLDS:
        cos = f(D0)
        tg = [(j, filed, y) for (j, date, q, filed, y) in bt.IPO_TARGETS if date >= D0]
        t1f += [bt.auc(cos[fl, j], y[fl]) for (j, fl, y) in tg]
        fp = t2_pairs(cos, tg)
        folds[D0] = (len(tg), fp)
        pairs += fp
    t3 = {w: t3_detail(f(w[0]), *w) for w in T3_WINDOWS}
    return {"t1": t1, "t1_roll": float(np.nanmean(list(t1.values()))), "t1_folds": float(np.mean(t1f)),
            "folds": folds, "pairs": pairs, "t2": float(np.mean([p[2] for p in pairs])), "t3": t3,
            "t3_mean": {w: float(np.mean([np.nanmean(v) for v in t3[w][0].values()])) for w in T3_WINDOWS}}


def boot_units(d, rng):
    """Mean of per-unit differences and its bootstrap interval (units resampled with replacement)."""
    d = np.asarray(d, float)
    m = d[rng.integers(0, len(d), (B, len(d)))].mean(axis=1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def boot_pairs(pairs1, pairs2, rng):
    """Difference in Test 2 between two models on the same pairs; listings resampled with replacement,
    a pair weighted by how often each of its two listings is drawn."""
    ids = sorted({p[0] for p in pairs1} | {p[1] for p in pairs1})
    pos = {s: k for k, s in enumerate(ids)}
    a = np.array([pos[p[0]] for p in pairs1])
    b = np.array([pos[p[1]] for p in pairs1])
    d = np.array([p[2] for p in pairs1]) - np.array([p[2] for p in pairs2])
    reps = []
    for _ in range(B):
        c = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))
        w = c[a] * c[b]
        if w.sum():
            reps.append((w * d).sum() / w.sum())
    return d.mean(), np.percentile(reps, 2.5), np.percentile(reps, 97.5)


def fmt(x):
    return f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"


def main():
    rng = np.random.default_rng(0)
    ext = mv.load_external(F["model"])
    R = {"final": evaluate(F, ext),
         "no content": evaluate({**F, "content": False}, ext),
         "industry codes, no text": evaluate({**F, "k_text": 0}, ext),
         "holdings factors only": evaluate({**F, "content": False, "appetite": False}, ext)}
    fin = R["final"]
    names = {j: bt.STOCKS[j] for (j, *_) in bt.IPO_TARGETS}
    early = [j for (j, date, *_) in bt.IPO_TARGETS if date < EARLY_END]
    late = [j for (j, date, *_) in bt.IPO_TARGETS if date >= EARLY_END]

    print("== Test 1 (rolling: vectors rebuilt at each listing date)")
    print(f"listings: {len(bt.IPO_TARGETS)} ({len(early)} before {EARLY_END}, {len(late)} after)")
    for k, r in R.items():
        e, l_ = np.mean([r["t1"][j] for j in early]), np.mean([r["t1"][j] for j in late])
        print(f"  {k:26s} all {r['t1_roll']:.3f} | early {e:.3f} | late {l_:.3f} | folds {r['t1_folds']:.3f}")
    for k in ["no content", "industry codes, no text"]:
        d = [fin["t1"][j] - R[k]["t1"][j] for j in names]
        de = [fin["t1"][j] - R[k]["t1"][j] for j in early]
        print(f"  final - {k}: all {fmt(boot_units(d, rng))}, early {fmt(boot_units(de, rng))}")
    d = [R["no content"]["t1"][j] - R["holdings factors only"]["t1"][j] for j in names]
    print(f"  appetite (no content - holdings only): {fmt(boot_units(d, rng))}")

    print("\n== Test 2 (one set of vectors per decision date)")
    count = {}
    for D0, (n, fp) in fin["folds"].items():
        ids = {p[0] for p in fp} | {p[1] for p in fp}
        for s in ids:
            count[s] = count.get(s, 0) + 1
        print(f"  window from {D0}: {n} listings, {len(ids)} in eligible pairs, {len(fp)} eligible pairs, "
              f"T2 {np.mean([p[2] for p in fp]):.3f}")
    uniq = {(p[0], p[1]) for p in fin["pairs"]}
    print(f"  pooled: {len(count)} unique listings, {len(fin['pairs'])} pair scores, {len(uniq)} unique pairs; "
          f"listings used in 1/2/3 windows: {[sum(v == k for v in count.values()) for k in (1, 2, 3)]}")
    first = bt.IPO_FOLDS[0]
    for k in ["no content", "industry codes, no text"]:
        print(f"  final - {k}: pooled {fmt(boot_pairs(fin['pairs'], R[k]['pairs'], rng))}, "
              f"first window only {fmt(boot_pairs(fin['folds'][first][1], R[k]['folds'][first][1], rng))}")
    ids = sorted(count)
    drops = []
    for s in ids:
        keep = [k for k, p in enumerate(fin["pairs"]) if s not in p[:2]]
        f_ = np.mean([fin["pairs"][k][2] for k in keep])
        t_ = np.mean([R["industry codes, no text"]["pairs"][k][2] for k in keep])
        drops.append((f_, f_ - t_, bt.STOCKS[s]))
    lo, hi = min(drops), max(drops)
    print(f"  drop one listing: final T2 from {lo[0]:.3f} (without {lo[2]}) to {hi[0]:.3f} (without {hi[2]}); "
          f"final - no text always between {min(d[1] for d in drops):+.3f} and {max(d[1] for d in drops):+.3f}")

    print("\n== Test 3 by popularity group (mean AUC over investors; groups by holders at the snapshot)")
    for w in T3_WINDOWS:
        per, grp = fin["t3"][w]
        g = np.nanmean(np.array(list(per.values())), axis=0)
        ho = R["holdings factors only"]["t3"][w][0]
        common = sorted(set(per) & set(ho))
        d = [np.nanmean(per[i]) - np.nanmean(ho[i]) for i in common]
        print(f"  {w[1]} -> {w[2]}: overall {fin['t3_mean'][w]:.3f} ({len(per)} investors) | groups "
              + " ".join(f"{x:.3f} ({a}-{b} holders, {n} stocks)" for x, (a, b, n) in zip(g, grp))
              + f" | final - holdings only {fmt(boot_units(d, rng))}")

    print("\n== nearby settings (each halved or doubled; others as in the final model)")
    near = [("sold_weight", 0.25), ("sold_weight", 1.0), ("add_weight", 0.15), ("add_weight", 0.6),
            ("lam_map", 50.0), ("lam_map", 200.0), ("lam_rrr", 5.0), ("lam_rrr", 20.0),
            ("prior_strength", 5.0), ("prior_strength", 20.0), ("k_text", 8), ("k_text", 32)]
    rows = [("final", fin)] + [(f"{k}={v}", evaluate({**F, k: v}, ext)) for k, v in near]
    for lab, r in rows:
        print(f"  {lab:20s} T1 {r['t1_roll']:.3f} folds {r['t1_folds']:.3f} | T2 {r['t2']:.3f} | T3 "
              + " ".join(f"{r['t3_mean'][w]:.3f}" for w in T3_WINDOWS), flush=True)
    for key, name in [("t1_roll", "T1"), ("t1_folds", "T1 folds"), ("t2", "T2")]:
        v = [r[key] for _, r in rows]
        print(f"  range of {name}: {min(v):.3f}-{max(v):.3f}")
    for w in T3_WINDOWS:
        v = [r["t3_mean"][w] for _, r in rows]
        print(f"  range of T3 {w[1]}->{w[2]}: {min(v):.3f}-{max(v):.3f}")


if __name__ == "__main__":
    main()
