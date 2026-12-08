# Design

## Making cosine a dot product

I build 14-number vectors m (investor) and s (stock) whose dot product is the score I want, then append
(√(R_m² − |m|²), 0) to every investor and (0, √(R_s² − |s|²)) to every stock, R being the largest length.
All investors then share one length and all stocks another, so cos(m, s) = m·s / (R_m R_s) for every pair
(rows are finally scaled to unit length). This keeps an investor-level term, which Test 1 needs and plain
cosine would remove.

## Data and cutoffs

- **Holdings**: every 2025 report was filed by 27 February 2026, so all are usable.
- **EDGAR** (dated rows in `external.parquet`): each established stock's latest 10-K or 20-F filed by
  2 March 2026; each listing's last full registration statement (S-1, F-1 or amendment) filed before it
  listed, so a 2026 listing uses only pre-IPO information. The SIC code comes from that filing's header.
- **Text**: the "Business" item or "Prospectus Summary" without disclaimers, company name replaced by
  "the Company". e5-large-v2 and all-mpnet-base-v2, at the pinned revisions, embed its first six 180-word
  chunks locally, averaged; no model is asked about any company.
- **Portfolio size**: positions in each investor's whole December 2025 report (`manager_info.csv`);
  for backtests, earlier quarters from the 13F cover pages.
- Every transformation is fitted only on stocks trading before the decision date.

## The vectors

1. **Holdings factors (d1–d8).** R: a row per investor, a column per stock trading at the cutoff; 1 for a
   position (+0.3 if new in the latest report), 0.5 if sold during 2025, 0 if never reported. Rows are
   divided by √(row sum). A rank-8 SVD, R ≈ UΣVᵀ, gives investors UΣ and stocks VΣ^½.
2. **Listings into that space.** Content z: 16 whitened principal components of the text embeddings,
   12 SIC-sector indicators, a listing flag. Ridge regression (λ = 100) from z to VΣ^½, fitted on the
   stocks trading at the cutoff, places each new listing where similar businesses sit.
3. **Content directions (d10–d14).** A reduced-rank ridge regression (λ = 10) of each investor's
   de-meaned row of R on z keeps five directions: stocks get their projected content, investors loadings.
4. **IPO appetite (d9).** Investor: (k + 10p̄)/(53 + 10), its share of the 53 recent listings held,
   shrunk towards the average share p̄, plus 0.01·z(log positions in its whole report), minus 0.01·z(share of them among the 197).
   Stock: 1 for a listing, else 0.
5. **Padding (d15–d16)**, as above.

## Choosing, without 2026 outcomes

I rebuilt 2025 versions of the tests using only information public at each simulated decision date,
including annual reports, SIC codes and fitted transformations (`backtest.py`, `experiments.py`):
- Tests 1–2: the 22 second-half-2025 listings with at least three holders, ownership at the first
  quarter-end after listing; vectors rebuilt at each listing date ("rolling") or once on 1 July,
  15 August and 1 November 2025 ("folds", also used for Test 2).
- Test 3: June 2025 holdings predicting new December positions (two quarters ahead, like the real
  test); September predicting December, with 2025 listings among candidates.

| AUC | T1 rolling | T1 folds | T2 | T3 Jun→Dec | T3 Sep→Dec |
|---|---|---|---|---|---|
| random | 0.49 | 0.50 | 0.53 | 0.50 | 0.50 |
| holdings factors | 0.50 | 0.50 | 0.50 | 0.654 | 0.655 |
| + recent-IPO share | 0.57 | 0.49 | 0.50 | 0.654 | 0.658 |
| + portfolio size, large-cap share | 0.72 | 0.69 | 0.50 | 0.654 | 0.661 |
| + content (final) | 0.80 | 0.77 | 0.73 | 0.661 | 0.658 |

What the evidence said:
- Test 1 is mostly about who buys new listings at all: broad portfolios outside the large caps, and
  earlier IPO buyers. A large share of a portfolio in the 197 stocks predicts *not* buying (AUC 0.32 alone).
- Text lifts Test 2 above 0.5. mpnet and e5 beat bge and gte on Tests 1–2 (T2 0.73 against 0.70–0.71);
  their concatenation was best on Test 2 and Test 1 folds and within 0.01 of the best elsewhere.
- For Test 3, the rank-8 SVD beat nearest-neighbour methods and EASE; sold and new positions helped.
- **16 dimensions**: two buy an exact cosine, one carries appetite. Splits of the other 13 between
  holdings factors and content directions, from 6+7 to 10+3, scored within 0.02 of each other and none
  was best on every test, so I kept 8+5, chosen earlier, rather than tune to noise.

## Limits

With 22 listings, differences below about 0.01 are noise. Holdings reflect allocations, not interest.
