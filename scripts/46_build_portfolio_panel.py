"""Portfolio panel, step 3: assemble the monthly panel for sparse portfolio policies and run the handoff checks.

Prerequisites (CHANGES_portfolio_panel.md):
    22_filter_prices_us.py --penny-mode flag
    40_build_monthly_universe.py --penny 0.25_flag
    41_build_baseline_panel.py --penny 0.25_flag
    45_build_portfolio_daily_features.py --penny 0.25_flag

Output: <firm root>/Paneldata/portfolio/
    portfolio_panel_us_v1.parquet          the panel (definitions: src/datastream/portfolio_panel.py)
    portfolio_panel_us_v1_README.md        column definitions, code version, run date, deviations, check results
    coverage_us_v1.csv                     non-missing share per feature and year (all in_universe / non-micro)
    decile_check_us_v1.csv                 EW/VW high-minus-low exret_fwd per feature
    checks_us_v1.json                      look-ahead, delisting, market and coverage checks

    uv run python scripts/46_build_portfolio_panel.py
"""
import argparse
import json
import logging
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

from datastream import portfolio_panel as pp
from datastream.ff_data import get_ff_factors
from datastream.preprocessing.firm_data import PANEL_SUBDIR, resolve_root

logging.basicConfig(format="%(asctime)s : %(levelname)s : %(message)s", level=logging.INFO)
REPO = Path(__file__).resolve().parents[1]


def git_version() -> str:
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True,
                           check=True).stdout.strip()
        b = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO, capture_output=True, text=True,
                           check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO,
                               capture_output=True, text=True).stdout.strip()
        return f"{b} @ {h}" + (" (uncommitted changes)" if dirty else "")
    except Exception:
        return "unknown"


DEFINITIONS = """
| Column | Definition |
|---|---|
| `id` | Datastream code (security level) |
| `wc_id` | Worldscope company ID (WC06105, fallback WC06035) |
| `date` | Month end *t* |
| `me` | Firm market value at *t* (sum over the firm's share classes), USD million |
| `size_group` | `micro` (< NYSE 20th pct.), `small` (20th–50th), `big` (≥ 50th) of firm `me`; NYSE = current exchange code `NYS`, one value per firm and month |
| `is_micro` | 1 if `size_group` = micro |
| `low_price` | 1 if the previous month's unadjusted price is in the lowest quartile of the month (Landis & Skouras filter 21; flagged, not dropped) |
| `in_universe` | 1 − `low_price` (all other L&S filters are applied to the rows) |
| `exchange` | Current exchange code (Datastream EXMNEM; not historical) |
| `trbc_*` | TRBC economic sector / business sector / industry group (**current classification, not point in time**) |
| `ret`, `retx` | Total / price return of month *t* (consecutive months only) |
| `ret_fwd` | Total return of month *t+1*; in the exit month of a delisted stock the return up to its delisting date; **no delisting return** |
| `rf_fwd` | Risk-free rate of month *t+1* (Ken French library) |
| `exret_fwd` | `ret_fwd − rf_fwd` |
| `delist_fwd` | 1 if the stock leaves the panel in *t+1* (delisting month if it trades in it, else the month after its last row) |
| `ret_fwd_dl30` | `ret_fwd` with −30% compounded in for every `delist_fwd` = 1 (missing `ret_fwd` treated as 0); upper bound, see deviations |
| `edge_t` | 21-day EDGE spread at the last trading day of *t* |
| `log_me` | log firm market value (USD m) |
| `log_bm` | log book-to-market, firm level, positive book equity (Worldscope common equity, point in time) |
| `ep` | Net income / firm market value |
| `mom_12_2` | Cumulative return *t−11 … t−1* (all 11 months) |
| `str_1` | Return of *t* |
| `op` | Operating income / book equity (positive) |
| `ag` | Total assets / previous-report total assets − 1 |
| `leverage` | Total debt / total assets |
| `invest_ta` | Capex / total assets |
| `roe` | Net income / book equity (positive) |
| `sales_growth` | Sales / previous-year sales − 1 |
| `vol_12m` | Std. dev. of monthly returns *t−11 … t* (all 12) |
| `dy_12m` | Sum of monthly dividend returns (ret − retx) over *t−11 … t* |
| `mom_6` | Cumulative return *t−5 … t−1* (all 5) |
| `intmom` | Cumulative return *t−11 … t−6* (all 6) |
| `mrrev` | Cumulative return *t−17 … t−12* (all 6) |
| `momseas_short` | Return of *t−11* |
| `momseas_2_5` | Mean return of *t−23, t−35, t−47, t−59* (≥ 2 of 4) |
| `beta` | Slope of monthly excess returns on Mkt-RF, *t−59 … t* (≥ 24) |
| `coskew` | mean(e_i·e_m²) / [sqrt(mean(e_i²))·mean(e_m²)], demeaned monthly excess returns, *t−59 … t* (≥ 24) |
| `maxret` | Maximum daily return in *t* (≥ 15 valid days) |
| `idiovol` | Std. dev. of daily FF3 residuals in *t* (≥ 15 days; daily, not annualised) |
| `betavix` | Coefficient on ΔVIX (index points) in r − rf = a + b·Mkt-RF + c·ΔVIX, days of *t* (≥ 15) |
| `high52` | Adjusted close at the end of *t* / max adjusted close over the last 252 trading days (≥ 200) |
| `turnover` | Mean daily volume / shares outstanding over months *t−11 … t* (≥ 200 days); shares = MV / P on the same split-adjusted basis as Datastream VO; NASDAQ volume Gao–Ritter adjusted |
| `amihud` | Mean \\|r_d\\| / (P·VO) in USD × 10⁶ over *t−11 … t* (≥ 200 days, zero-volume days excluded; P·VO = dollar volume, both split-adjusted); NASDAQ adjusted |
| `edge_12m` | EDGE spread over the last 252 trading days (≥ 200), clipped to [0, 0.25] |
| `indmom` | **Robustness only.** VW return of the stock's TRBC industry group over *t−5 … t*, excluding the stock (weights: market value at *t−1*) |
| `nyse_p20`, `nyse_p50` | NYSE breakpoints of the month (USD m) |

Valid day: return not missing and no forward-filled price. Values are raw (no ranking, winsorising or filling).
"""

DEVIATIONS = """
1. **Delisting returns.** The pipeline sets no delisting return (main version, as in Landis & Skouras, 2021). Every
   dead stock is truncated at its delisting date (from the Datastream name status text; fallback: last day with a
   non-zero return). The reason for a delisting cannot be identified consistently: from about 2008 on Datastream
   writes `DELIST.` for takeovers as well. The spec's "−30% for performance-related delistings" is therefore not
   applied; `delist_fwd` and `ret_fwd_dl30` (−30% for *every* exit) let the modelling code bound the effect.
2. **Penny stocks** are flagged (`low_price`), not dropped; the flagged panel is otherwise identical to the standard
   filtered panel. The EDGE estimates use the uninterrupted daily series.
3. **Exchange** (`exchange`, NYSE breakpoints, Gao–Ritter NASDAQ adjustment) is the current Datastream exchange
   code; Datastream has no history of it.
4. **TRBC** is the current classification (look-ahead risk for `indmom` and industry controls).
5. **VIX** from FRED (VIXCLS), not Datastream.
6. **Firm-level market value** for `me`, `log_me`, `log_bm`, `ep` (share classes combined via the Worldscope ID);
   identical to the line value for single-line firms.
7. **`edge_12m`** is estimated over 252 trading days directly (not the mean of overlapping 21-day estimates).
8. **Monthly windows** are computed on a complete monthly grid per stock, so a window never spans a missing month
   (stricter than the baseline's row-based `mom_12_2`).
9. **Volume basis.** Datastream VO is adjusted for later capital events (like P): around 7,920 split days, log
   volume does not jump with the split factor (median change −0.12 at 2:1 splits instead of +0.69). Turnover and
   dollar volume therefore use the adjusted price P (shares = MV / P). Dividing VO by the historical share count
   (MV / UP) would build look-ahead into `turnover` and `amihud` (stocks that split later are future winners); the
   first build showed this as a turnover H−L of +1.5% per month, t = 6.9.

Full log: `CHANGES_portfolio_panel.md`, `CHANGES_delisting.md` in the repository.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None)
    ap.add_argument("--price-path", default="D:/Datastream/PriceData/US/processed")
    ap.add_argument("--penny", default="0.25_flag")
    ap.add_argument("--baseline", default=None, help="Default: baseline_rolling_<penny>")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--no-indmom", action="store_true")
    args = ap.parse_args()

    root = resolve_root(args.root, "US")
    price = Path(args.price_path)
    bl_name = args.baseline or f"baseline_rolling_{args.penny}"
    bl = pd.read_parquet(root / PANEL_SUBDIR / "baseline" / f"{bl_name}.parquet")
    if "IsPenny" not in bl.columns:
        raise SystemExit(f"{bl_name} has no IsPenny column: run 22 --penny-mode flag, 40/41 --penny 0.25_flag.")
    daily = pd.read_parquet(price / "portfolio" / f"daily_features_{args.penny}.parquet")
    statics = pd.read_csv(price / f"statics_filtered_{args.penny}.csv", dtype=str, low_memory=False)
    ff = get_ff_factors(3, "monthly")
    ff.index = ff.index.to_timestamp(how="end").normalize() if isinstance(ff.index, pd.PeriodIndex) else \
        pd.to_datetime(ff.index).to_period("M").to_timestamp(how="end").normalize()
    logging.info(f"Baseline {bl_name}: {len(bl):,} rows; daily features: {len(daily):,} rows")

    d = pp.build_portfolio_panel(bl, daily, ff, statics, with_indmom=not args.no_indmom)
    feats = pp.FEATURES + ([] if args.no_indmom else pp.OPTIONAL_FEATURES)
    out = root / PANEL_SUBDIR / "portfolio"
    out.mkdir(parents=True, exist_ok=True)
    v = args.version
    d.to_parquet(out / f"portfolio_panel_us_{v}.parquet", index=False)
    logging.info(f"{len(d):,} stock-months, {d['id'].nunique():,} stocks -> portfolio_panel_us_{v}.parquet")

    cov = pp.coverage(d, feats)
    cov.to_csv(out / f"coverage_us_{v}.csv")
    dec = pp.decile_check(d, [f for f in feats if f in pp.EXPECTED_SIGNS or f in pp.FEATURES])
    dec.to_csv(out / f"decile_check_us_{v}.csv", index=False)
    checks = {"lookahead": pp.check_lookahead(d), "delisting": pp.delisting_check(d),
              "market": pp.market_check(d, ff), "low_coverage_nonmicro_from_1999": pp.low_coverage(cov, feats),
              "decile_sign_mismatches": dec.loc[dec["sign_ok"] == 0, ["feature", "weighting", "mean_hml", "t_stat"]]
              .round(4).to_dict("records")}
    (out / f"checks_us_{v}.json").write_text(json.dumps(checks, indent=2, default=str), encoding="utf-8")

    n_month = d.groupby("date").agg(all=("id", "size"), in_universe=("in_universe", "sum"),
                                    nonmicro=("is_micro", lambda s: int((s == 0).sum())))
    readme = [
        f"# Portfolio panel US {v}",
        "",
        f"Built {datetime.now():%Y-%m-%d %H:%M} with `scripts/46_build_portfolio_panel.py`, code version "
        f"`{git_version()}` (github.com/RalfKellner/datastream). Inputs: `{bl_name}`, "
        f"`daily_features_{args.penny}`, `statics_filtered_{args.penny}.csv`, Fama-French monthly/daily factors, "
        "FRED VIXCLS.",
        "",
        f"Rows: {len(d):,} stock-months, {d['id'].nunique():,} stocks, {d['date'].min():%Y-%m} to "
        f"{d['date'].max():%Y-%m}. Stocks per month (median): all {n_month['all'].median():,.0f}, in universe "
        f"{n_month['in_universe'].median():,.0f}, in universe and not micro "
        f"{d[(d.in_universe == 1) & (d.is_micro == 0)].groupby('date').size().median():,.0f}.",
        "",
        "Timing: one row per stock and month end *t*; all features use information available at the last trading "
        "day of *t*. Accounting data: fiscal year end (WC05350) + 4 months, at most 18 months old.",
        "",
        "## Columns", DEFINITIONS,
        "## Deviations from the specification", DEVIATIONS,
        "## Checks (spec section 6)", "",
        "```json", json.dumps(checks, indent=2, default=str), "```", "",
        f"Coverage per feature and year: `coverage_us_{v}.csv`; decile sorts: `decile_check_us_{v}.csv`.", "",
    ]
    (out / f"portfolio_panel_us_{v}_README.md").write_text("\n".join(readme), encoding="utf-8")
    logging.info("Checks:\n" + json.dumps(checks, indent=2, default=str))
    logging.info(f"Written to {out}")


if __name__ == "__main__":
    main()
