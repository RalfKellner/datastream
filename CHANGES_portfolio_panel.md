# Portfolio panel (US) – changes and deviations log (branch `dataset/portfolio-panel-us`, December 2026)

Build instruction: `dataset-spec-v1.md` and `data-plan-v1.md` of the "Portfolio Selection" project
(monthly panel for sparse portfolio policies). This file logs every change to the pipeline and every deviation
from the spec.

## Step 1: penny stock-months flagged instead of dropped

**Spec:** "Use flags and do not drop rows" (`low_price` flag, `in_universe`); `ret_fwd` = return in t+1.

**Problem:** filter (21) of Landis & Skouras (2021) removes stock-months whose previous-month unadjusted price
is in the lowest quartile. In the standard panel this has two consequences for the portfolio panel:

* `ret_fwd` is missing exactly when a stock becomes a penny stock in t+1 – typically after large losses. For
  concentrated portfolios this is a selection bias.
* Rolling windows that need consecutive months (`ret`, momentum variants, `beta`, `coskew`) are interrupted by a
  single penny month.

**Change:**

* `DSPreprocess.filter_penny_stocks(..., mode="flag", flag_col="IsPenny")`: same rule and threshold, but all rows
  are kept and penny stock-months get `IsPenny = 1`. `mode="drop"` (default) is unchanged.
* `22_filter_prices_us.py --penny-mode flag` writes `US_data_panel_filtered_<p>_flag.feather` and
  `statics_filtered_<p>_flag.csv`; the standard files (`..._<p>.feather`) are not touched.
* `40_build_monthly_universe.py` carries `IsPenny` into the monthly universe if the panel has it;
  `build_baseline` keeps it in the baseline panel. Both are run with `--penny <p>_flag`.

Differences of the flagged panel to the standard panel: it contains the penny stock-months (and stocks that are
penny stocks in every month), and the EDGE spread is estimated on the uninterrupted daily series (penny days
included). All other filters are identical.

In the portfolio panel: `low_price = IsPenny`, `in_universe = 1 − low_price` (the other filters remove faulty
stock-days, not stocks from the universe).

```
uv run python scripts/22_filter_prices_us.py --penny-mode flag
uv run python scripts/40_build_monthly_universe.py --penny 0.25_flag
uv run python scripts/41_build_baseline_panel.py --penny 0.25_flag
```

## Decisions agreed before the build (2 December 2026)

* **Delisting returns:** the pipeline sets no delisting return (decision of 2 December 2026, `CHANGES_delisting.md`);
  every dead stock is truncated at its delisting date (from ENAME, fallback: last non-zero return). The delisting
  reason cannot be identified consistently over time (from about 2008 on Datastream writes `DELIST.` for
  takeovers as well), so the spec's "−30% for performance-related delistings" cannot be applied reliably. The panel
  stores `ret_fwd` (no delisting return), `delist_fwd` (stock delists in t+1) and `ret_fwd_dl30` (−30% compounded
  for every delisting in t+1, upper bound); the choice is left to the modelling code.
* **NYSE breakpoints (20th / 50th percentile)** of firm-level `me`; NYSE membership from the current exchange
  (`EXMNEM`, no history in Datastream). The Gao & Ritter (2010) NASDAQ volume adjustment uses the same current
  exchange (approximation).
* **`edge_12m`:** EDGE estimated directly over the last 252 trading days (instead of the average of overlapping
  21-day estimates); `edge_t` = existing 21-day estimate at the last trading day of t.
* **`high52`:** daily adjusted close (P) / its maximum over the last 252 trading days.

## Step 2: features from the daily panel (`45_build_portfolio_daily_features.py`)

Module `src/datastream/portfolio_features.py` (definitions in its docstring), tests
`tests/test_portfolio_features.py`. Output `<data-path>/portfolio/daily_features_<penny>.parquet` plus a yearly
summary (medians, coverage) for the unit check.

| Feature | Implementation | Deviation / note |
|---|---|---|
| `maxret` | max valid daily return in t, ≥ 15 days | – |
| `idiovol` | std (ddof = 1) of FF3 residuals, daily excess returns in t, ≥ 15 days | daily, not annualised |
| `betavix` | coefficient on ΔVIX in r − rf = a + b·Mkt-RF + c·ΔVIX, days of t, ≥ 15 days | **VIX from FRED (VIXCLS)**, not Datastream (no Datastream access to the VIX); ΔVIX in index points between consecutive VIX observations |
| `high52` | Close (adjusted P) at the last trading day of t / max Close over the last 252 trading days, ≥ 200 valid days | – |
| `turnover` | mean daily VO·1000 / (MV·10⁶ / UP) over months t−11 … t, ≥ 200 days | NASDAQ (current EXMNEM `NAS`, `NMS`) volume divided by 2.0 / 1.8 / 1.6 (before Feb 2001 / Feb–Dec 2001 / 2002–2003) |
| `amihud` | mean \|r\| / (UP · VO·1000) · 10⁶ over t−11 … t, ≥ 200 days | days with zero volume excluded; same NASDAQ adjustment |
| `edge_12m` | EDGE over the last 252 trading days (adjusted OHLC), signed, clipped to [0, 0.25] | clipping as in the existing 21-day estimate |
| `edge_t` | existing 21-day EDGE (`BidAsk_Spread`) at the last trading day of t | – |

Valid day: return not missing and no forward-filled price (`IsFilled`); prices of filled days are not used in
any window. Fama-French daily factors from the Ken French library via `datastream.ff_data` (cached).

```
uv run python scripts/45_build_portfolio_daily_features.py --penny 0.25_flag --vix D:/Datastream/External/VIXCLS.csv
```

## Step 3: assembly and handoff checks (`46_build_portfolio_panel.py`)

Module `src/datastream/portfolio_panel.py` (definitions in its docstring and in the generated README), tests
`tests/test_portfolio_panel.py`. Output in `<firm root>/Paneldata/portfolio/`: `portfolio_panel_us_v1.parquet`,
`portfolio_panel_us_v1_README.md` (columns, code version, run date, deviations, check results),
`coverage_us_v1.csv`, `decile_check_us_v1.csv`, `checks_us_v1.json`.

Implementation choices (also in the README's deviation list):

* **Firm-level market value** for `me`, `log_me`, `log_bm` (baseline `bm`), `ep` (baseline `ep`). The baseline's
  `validation.characteristics` uses the line market value; identical for single-line firms.
* **Monthly windows on a complete monthly grid per stock.** The baseline's row-based `mom_12_2` can span a missing
  month when the month t itself follows a gap; here every window over a missing month is missing.
* **NYSE breakpoints** (20th / 50th percentile) of firm `me` over firms with current exchange code `NYS`, one value
  per firm (Worldscope ID) and month, all rows (penny months included).
* **Targets:** `ret_fwd` = `ret` of t+1 (consecutive months). Exit month of a dead stock = month of its delisting
  date if it trades in that month (then `ret_fwd` is the partial-month return), otherwise the month after its last
  row (`ret_fwd` missing). `delist_fwd` = 1 in the month before the exit month; `ret_fwd_dl30` compounds −30% for
  every exit (missing `ret_fwd` counted as 0).
* **`indmom`:** leave-one-out value-weighted TRBC industry-group return, weights = line market value at t−1,
  compounded over t−5 … t (all 6 months); stored as robustness-only.
* **Checks:** look-ahead (`ret_fwd` at t = `ret` at t+1), delisting counts, market check (VW `ret_fwd` of non-micro
  in-universe stocks vs. Mkt-RF + RF of t+1), coverage of non-micro firm-months from 1999 (< 80% flagged), monthly
  decile sorts (non-micro, in universe, ≥ 100 stocks) with EW/VW high-minus-low `exret_fwd` and expected signs.

```
uv run python scripts/46_build_portfolio_panel.py
```

## First US run (2 December 2026) and volume basis

Checks of the first run: look-ahead clean (1.69 m pairs, max. difference 0), market check corr. 0.9989,
tracking error 0.75% p.a., +0.31% p.a. vs. Mkt-RF + RF; no feature below 80% non-micro coverage; 8,570 exits,
397 without a return in the exit month. Decile sign mismatches with |t| < 0.8: `log_bm` VW, `str_1` VW,
`momseas_short`, `high52`. **`turnover` H−L +1.5% per month (t = 6.9 EW, 5.1 VW) and `amihud` H−L negative
(t ≈ −2.7)** – suspected look-ahead: if Datastream VO is adjusted for later capital events (like P), dividing it by
the historical share count (MV/UP) overstates the earlier turnover of stocks that split later (future winners).

Added `--volume-basis {unadjusted, adjusted}` (45, `daily_features`): adjusted → shares = MV / P, dollar volume =
P · VO. Diagnostic `scripts/diagnostics/check_volume_adjustment.py`: change of log median volume around split
days (UP/P jumps) vs. the log split factor; slope ≈ 1 → VO unadjusted, ≈ 0 → VO adjusted.

**Result (2 December 2026):** split diagnostic on the US panel: 7,920 split events, median change in log volume
−0.12 at 2:1 splits (unadjusted volume would give +0.69), slope −0.33, stable across decades → **VO is adjusted**.
Rebuilt with `--volume-basis adjusted`: `turnover` H−L +0.3% EW (t = 0.9) / +0.6% VW (t = 1.6), `amihud` +0.2% EW
(t = 1.0) / −0.2% VW (t = −0.7); all other features unchanged. `adjusted` is now the default of 45 and
`daily_features`. Remaining sign mismatches (`log_bm` VW, `str_1` VW, `momseas_short`, `high52`, `turnover`) are
insignificant (|t| ≤ 1.6) and plausible for non-micro US stocks 1994–2025.
