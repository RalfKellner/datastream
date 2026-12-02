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
