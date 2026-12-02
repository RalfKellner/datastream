"""Portfolio panel, step 2: monthly features from the filtered daily price panel (CHANGES_portfolio_panel.md).

Reads US_data_panel_filtered_<penny>.feather (run 22 with --penny-mode flag, i.e. --penny 0.25_flag), the
statics (current exchange for the NASDAQ volume adjustment), daily Fama-French factors (Ken French library,
cached by datastream.ff_data) and the daily VIX (FRED VIXCLS csv). Writes

    <data-path>/portfolio/daily_features_<penny>.parquet     Stock | Date | last_day | n_valid | maxret | idiovol |
                                                             betavix | high52 | turnover | amihud | edge_12m | edge_t
    <data-path>/portfolio/daily_features_<penny>_summary.csv yearly medians and coverage (unit check)

Definitions: src/datastream/portfolio_features.py.

    uv run python scripts/45_build_portfolio_daily_features.py --penny 0.25_flag
"""
import argparse
import logging
from pathlib import Path

import pandas as pd
import pyarrow.feather as feather

from datastream import portfolio_features as pf
from datastream.ff_data import get_ff_factors

logging.basicConfig(format="%(asctime)s : %(levelname)s : %(message)s", level=logging.INFO)

FEATURES = ["maxret", "idiovol", "betavix", "high52", "turnover", "amihud", "edge_12m", "edge_t"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-path", default="D:/Datastream/PriceData/US/processed")
    ap.add_argument("--penny", default="0.25_flag", help="Tag of the filtered panel (22 --penny-mode flag: 0.25_flag)")
    ap.add_argument("--vix", default="D:/Datastream/External/VIXCLS.csv")
    ap.add_argument("--chunk-size", type=int, default=500, help="Stocks per chunk")
    ap.add_argument("--volume-basis", default="adjusted", choices=["unadjusted", "adjusted"],
                    help="Share basis of VO (scripts/diagnostics/check_volume_adjustment.py): unadjusted -> "
                         "shares = MV/UP, dollar volume = UP*VO; adjusted (default; Datastream VO is adjusted for "
                         "later capital events, checked 2 Dec 2026) -> shares = MV/P, dollar volume = P*VO")
    args = ap.parse_args()

    data = Path(args.data_path)
    panel_file = data / f"US_data_panel_filtered_{args.penny}.feather"
    out_dir = data / "portfolio"
    out_dir.mkdir(exist_ok=True)

    names = feather.read_table(panel_file, memory_map=True).schema.names
    cols = [c for c in pf.DAILY_COLUMNS if c in names]
    missing = sorted(set(pf.DAILY_COLUMNS) - set(cols))
    if missing:
        logging.warning(f"Columns not in the daily panel: {missing}")
    logging.info(f"Reading {panel_file.name} ({cols})")
    df = feather.read_table(panel_file, columns=cols, memory_map=True).to_pandas()
    df["Stock"] = df["Stock"].astype(str).str.strip()
    logging.info(f"{len(df):,} stock-days, {df['Stock'].nunique():,} stocks")

    statics = pd.read_csv(data / f"statics_filtered_{args.penny}.csv", dtype=str, usecols=["DSCD", "EXMNEM"])
    nasdaq = set(statics.loc[statics["EXMNEM"].str.upper().isin(pf.NASDAQ_CODES), "DSCD"].str.strip())
    logging.info(f"{len(nasdaq):,} stocks with a NASDAQ exchange code (current EXMNEM): Gao & Ritter adjustment")

    ff = get_ff_factors(3, "daily")
    ff.index = pd.to_datetime(ff.index)
    vix = pf.load_vix(args.vix)
    logging.info(f"FF3 daily {ff.index.min():%Y-%m-%d} to {ff.index.max():%Y-%m-%d}; "
                 f"VIX {vix.index.min():%Y-%m-%d} to {vix.index.max():%Y-%m-%d}")
    if df["Date"].max() > ff.index.max():
        logging.warning("The daily panel extends beyond the Fama-French data: idiovol/betavix missing there.")

    logging.info(f"Volume basis: {args.volume_basis}")
    feats = pf.daily_features_in_chunks(df, ff, pf.vix_changes(vix), nasdaq, chunk_size=args.chunk_size,
                                        volume_basis=args.volume_basis)
    out = out_dir / f"daily_features_{args.penny}.parquet"
    feats.to_parquet(out, index=False)

    yr = feats.assign(Year=feats["Date"].dt.year).groupby("Year")
    summary = pd.concat({"median": yr[FEATURES].median(), "coverage": yr[FEATURES].apply(lambda g: g.notna().mean())},
                        axis=1)
    summary.to_csv(out_dir / f"daily_features_{args.penny}_summary.csv")
    logging.info(f"{len(feats):,} stock-months -> {out}")
    logging.info("Medians over all stock-months (unit check: daily turnover typically ~0.002-0.01; edge in "
                 "decimals):\n" + feats[FEATURES].median().to_string())


if __name__ == "__main__":
    main()
