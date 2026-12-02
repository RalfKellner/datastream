"""Diagnostic (December 2026): is Datastream volume (VO) adjusted for capital events like the price P?

Split events are days on which UP/P (unadjusted / adjusted close) jumps. With a 2:1 split, unadjusted volume
doubles at the split; volume adjusted to the current share basis does not jump. The script regresses the change in
log median volume (20 trading days after vs. before) on the log split factor:

    slope ~ 1  -> VO is unadjusted: turnover = VO / (MV/UP), dollar volume = UP * VO   (--volume-basis unadjusted)
    slope ~ 0  -> VO is adjusted:   turnover = VO / (MV/P),  dollar volume = P * VO    (--volume-basis adjusted)

    uv run python scripts/diagnostics/check_volume_adjustment.py --penny 0.25_flag
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.feather as feather


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-path", default="D:/Datastream/PriceData/US/processed")
    ap.add_argument("--penny", default="0.25_flag")
    ap.add_argument("--window", type=int, default=20)
    args = ap.parse_args()

    f = Path(args.data_path) / f"US_data_panel_filtered_{args.penny}.feather"
    cols = ["Stock", "Date", "Close", "UnadjClose", "Volume", "IsFilled"]
    d = feather.read_table(f, columns=cols, memory_map=True).to_pandas()
    d = d.sort_values(["Stock", "Date"]).reset_index(drop=True)
    ok = ~d["IsFilled"].astype(bool) & (d["Close"] > 0) & (d["UnadjClose"] > 0)
    q = np.log(d["UnadjClose"] / d["Close"]).where(ok)
    g = d["Stock"]
    jump = q.groupby(g).shift(1) - q                     # log split factor (2:1 split -> log 2)
    w = args.window
    ev = d.index[(jump.abs() > np.log(1.2)) & jump.notna()]
    lv = np.log(d["Volume"].where((d["Volume"] > 0) & ok))
    first = d.groupby("Stock").cumcount()
    size = d.groupby("Stock")["Stock"].transform("size")
    rows = []
    ev_set = set(ev)
    for i in ev:
        if first[i] < w or first[i] + w > size[i]:
            continue
        if any(j in ev_set for j in range(i - w, i + w) if j != i):      # no second event in the window
            continue
        before = lv.iloc[i - w:i].median()
        after = lv.iloc[i:i + w].median()
        if np.isfinite(before) and np.isfinite(after):
            rows.append({"Stock": d.at[i, "Stock"], "Date": d.at[i, "Date"], "log_split": jump[i],
                         "dlog_volume": after - before})
    r = pd.DataFrame(rows)
    if r.empty:
        print("No usable split events found.")
        return
    x, y = r["log_split"].to_numpy(), r["dlog_volume"].to_numpy()
    slope = float(np.sum(x * y) / np.sum(x * x))          # through the origin (no split -> no volume change)
    fwd = r[r["log_split"] > 0]
    print(f"Split events used: {len(r):,} (forward splits: {len(fwd):,})")
    print(f"Slope of dlog(volume) on log(split factor), through the origin: {slope:.3f}")
    print(f"Forward splits: median log split factor {fwd['log_split'].median():.3f}, "
          f"median dlog(volume) {fwd['dlog_volume'].median():.3f}")
    print("By decade (median dlog volume / median log split, forward splits):")
    print(fwd.assign(decade=fwd["Date"].dt.year // 10 * 10).groupby("decade")[["dlog_volume", "log_split"]]
          .median().round(3).to_string())
    if slope > 0.6:
        print("\n=> VO behaves like UNADJUSTED volume: keep --volume-basis unadjusted.")
    elif slope < 0.4:
        print("\n=> VO behaves like ADJUSTED volume: rerun 45 with --volume-basis adjusted.")
    else:
        print("\n=> Inconclusive; please send this output.")
    out = Path(args.data_path) / "checks"
    out.mkdir(exist_ok=True)
    r.to_csv(out / "volume_split_events.csv", index=False)


if __name__ == "__main__":
    main()
