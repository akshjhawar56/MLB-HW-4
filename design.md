# Design

## Making cosine a dot product

I build 14-number vectors m (investor) and s (stock) whose dot product is the score I want, then append
(√(R_m² − |m|²), 0) to every investor and (0, √(R_s² − |s|²)) to every stock, R being the largest length.
Then cos(m, s) = m·s / (R_m R_s) for every pair (rows then scaled to unit length), which keeps an
investor-level term that Test 1 needs and plain cosine would remove.

## Data and cutoffs

- **Holdings**: all 2025 reports, filed by 27 February 2026.
- **EDGAR** (dated rows in `external.parquet`): each established stock's latest 10-K or 20-F filed by
  2 March 2026; each listing's last full registration statement filed before it listed, so 2026 listings
  use only pre-IPO information; SIC codes come from each filing's header.
- **Text**: the "Business" item or "Prospectus Summary", company name replaced by "the Company", embedded
  locally in its first six 180-word chunks by e5-large-v2 and all-mpnet-base-v2 at the pinned revisions,
  averaged; no model is asked about any company.
- **Portfolio size**: positions in each investor's whole December 2025 report (`manager_info.csv`);
  for backtests, earlier quarters from the 13F cover pages.

## The vectors

1. **Holdings factors (d1–d8).** R: a row per investor, a column per stock trading at the cutoff; 1 for a
   position (+0.3 if new in the latest report), 0.5 if sold during 2025, 0 if never reported. Rows are
   divided by √(row sum). A rank-8 SVD, R ≈ UΣVᵀ, gives investors UΣ and stocks VΣ^½.
2. **Listings into that space.** Content z, fitted on stocks trading at the cutoff: 16 whitened principal
   components of the text embeddings, 12 SIC-sector indicators, a listing flag. Ridge regression
   (λ = 100) from z to VΣ^½ places each new listing where similar businesses sit.
3. **Content directions (d10–d14).** A reduced-rank ridge regression (λ = 10) of each investor's
   de-meaned row of R on z keeps five directions: stocks get their projected content, investors loadings.
4. **IPO appetite (d9).** Investor: (k + 10p̄)/(53 + 10), its share of the 53 recent listings held,
   shrunk towards the average share p̄, plus 0.01·z(log positions in its whole report), minus
   0.01·z(share of them among the 197). Stock: 1 for a listing, else 0.
5. **Padding (d15–d16)**, as above.

## Choosing, without 2026 outcomes

I rebuilt 2025 versions of the tests with only information public at each simulated decision date,
fitted transformations included (`backtest.py`, `experiments.py`, `robustness.py`). Tests 1–2: the 22
second-half-2025 listings with at least three holders, owners at the first quarter-end after listing;
vectors rebuilt at each listing date ("rolling") or once on 1 July, 15 August and 1 November ("folds",
also for Test 2). Test 3: June holdings predicting new December positions, as in the real test; also
September→December and March→September.

| AUC | T1 rolling | T1 folds | T2 | T3 Jun→Dec | T3 Sep→Dec |
|---|---|---|---|---|---|
| random | 0.49 | 0.50 | 0.53 | 0.50 | 0.50 |
| holdings factors | 0.50 | 0.50 | 0.50 | 0.654 | 0.655 |
| + IPO appetite | 0.72 | 0.69 | 0.50 | 0.654 | 0.661 |
| + content (final) | 0.80 | 0.77 | 0.73 | 0.661 | 0.658 |

What the evidence said (brackets: 95% intervals, resampling listings or investors):
- **Test 1** is mostly about who buys listings at all: broad portfolios outside the large caps, and earlier
  IPO buyers; a large share of a portfolio in the 197 stocks predicts *not* buying (0.32 alone). The 16
  listings before October, when no 2025 listing's holders were public, scored 0.78 (later ones 0.85);
  content added 0.09 [0.03, 0.14] there.
- **Test 2**: on 1 July the 22 listings form 230 eligible pairs (0.71); later windows reuse 14 of them.
  Text added 0.16 [0.05, 0.30] over sector codes alone, 0.12–0.18 whichever listing is dropped. mpnet and
  e5 beat bge and gte (0.73 against 0.70–0.71); their concatenation was best on Test 2 and Test 1 folds.
- **Test 3**: the rank-8 SVD beat nearest-neighbour methods and EASE; sold and new positions helped.
  Appetite and content moved it by under 0.01 (intervals spanning zero). It was weakest on the
  second-least-popular quarter of stocks (0.60–0.64); March→September scored 0.65.
- **Settings**: halving or doubling any of six kept every test within 0.03 of the final, except eight
  text components (T2 0.67).
- **16 dimensions**: two buy an exact cosine, one carries appetite. Splits of the other 13 (holdings
  factors + content directions) from 6+7 to 10+3 scored within 0.02 of each other, none best everywhere,
  so I kept 8+5, chosen earlier.

## Limits

With 22 listings, intervals on differences are wide (about ±0.05 on Test 1, ±0.1 on Test 2). Holdings
reflect allocations, not interest.
