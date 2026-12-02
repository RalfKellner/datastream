"""Diagnostic (December 2026): delisting dates and types from the ENAME status text (CHANGES_delisting.md).

Reads statics.csv of a region (output of 21_load_price_panels.py), optionally restricted to the lines that pass
the static filters, and reports
  1. dead lines by delisting type and date source, before (old regex "DELIST.dd/mm/yy") and after the change,
  2. the most frequent status texts (digits masked) per type and among lines without a date,
  3. the delisting type by five-year period of the text date (Datastream's wording changed over time),
  4. with --panels: the fallback date (last non-zero return) for dead lines without a text date, and the gap
     between the text date and the last non-zero return for lines with one.

    uv run python scripts/diagnostics/check_delisting_dates.py --region US
    uv run python scripts/diagnostics/check_delisting_dates.py --region US --panels      # reads panel_<nn>.feather
    uv run python scripts/diagnostics/check_delisting_dates.py --region EU --statics-filtered

Writes <data-path>/checks/delisting/ (csv tables and delisting_report.md).
"""
import argparse
import os
import re
from pathlib import Path

import pandas as pd

from datastream.preprocessing import delisting as dl

DEFAULT_PATH = {"US": "D:/Datastream/PriceData/US/processed", "EU": "D:/Datastream/PriceData/EU/processed"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--region", default="US", choices=["US", "EU"])
    ap.add_argument("--data-path", default=None)
    ap.add_argument("--statics-filtered", action="store_true",
                    help="Use statics_filtered_<penny>.csv (final universe) instead of statics.csv")
    ap.add_argument("--penny", default="0.25")
    ap.add_argument("--panels", action="store_true", help="Read the raw daily panels for the fallback dates")
    args = ap.parse_args()

    data_path = Path(args.data_path or DEFAULT_PATH[args.region])
    name = f"statics_filtered_{args.penny}.csv" if args.statics_filtered else "statics.csv"
    st = pd.read_csv(data_path / name, low_memory=False)
    st["DSCD"] = st["DSCD"].astype(str).str.strip()
    st = st.drop_duplicates("DSCD")
    st = dl.parse_delisting_info(st)
    out_dir = data_path / "checks" / "delisting"
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"# Delisting dates and types ({args.region}, {name})", ""]

    old = pd.to_datetime(st["ENAME"].astype(str).str.extract(r"DELIST\.(\d{2}/\d{2}/\d{2})")[0],
                         format="%d/%m/%y", errors="coerce")
    dead = st[st["IsDead"]]
    lines += [f"Lines: {len(st)}, dead (DEAD/EXPIRED in ENAME): {len(dead)}",
              f"Dead lines with a date, old regex: {int(old[st['IsDead']].notna().sum())}",
              f"Dead lines with a date in the status text, new parser: {int(dead['DelistingDateText'].notna().sum())}",
              ""]

    if args.panels:
        files = sorted(f for f in os.listdir(data_path) if re.fullmatch(r"panel_\d+\.feather", f))
        need = set(dead["DSCD"])
        parts = []
        for f in files:
            p = pd.read_feather(data_path / f, columns=["DSCD", "Date", "ReturnIndex"])
            p["DSCD"] = p["DSCD"].astype(str).str.strip()
            p = p[p["DSCD"].isin(need)].sort_values(["DSCD", "Date"])
            p["Return"] = p.groupby("DSCD")["ReturnIndex"].pct_change(fill_method=None)
            parts.append(dl.last_return_dates(p, stock_col="DSCD").rename("last_return_date"))
        last = pd.concat(parts).groupby(level=0).max()
        st = dl.fill_missing_delisting_dates(st, pd.DataFrame(
            {"Stock": last.index, "Date": last.values, "Return": 1.0}))
        st["last_return_date"] = st["DSCD"].map(last)
        dead = st[st["IsDead"]]
        gap = (dead["DelistingDateText"] - dead["last_return_date"]).dt.days
        g = gap.describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).round(1)
        g.to_csv(out_dir / "gap_text_date_minus_last_return_days.csv")
        lines += ["## Text date minus last non-zero return (calendar days)", "", "```", g.to_string(), "```",
                  f"Text date more than 31 days BEFORE the last non-zero return: {int((gap < -31).sum())}",
                  f"Text date more than 365 days AFTER the last non-zero return: {int((gap > 365).sum())}", ""]

    summ = dl.summarize(st)
    summ.to_csv(out_dir / "summary_type_by_source.csv")
    lines += ["## Dead lines by delisting type and date source", "", "```", summ.to_string(), "```", ""]

    d = dead.copy()
    d["pattern"] = d["StatusText"].str.replace(r"\d", "9", regex=True).str.replace(
        r"\b(?=[0-9A-Z]*9)[9A-Z]{6}\b", "<C>", regex=True).str.slice(0, 30)
    top = d.groupby(["DelistingType", "pattern"]).size().rename("n").reset_index() \
        .sort_values(["DelistingType", "n"], ascending=[True, False]).groupby("DelistingType").head(15)
    top.to_csv(out_dir / "top_status_texts.csv", index=False)
    nodate = d.loc[d["DelistingDate"].isna(), "StatusText"].value_counts().head(20)
    lines += ["## Most frequent status texts per type (digits as 9, 6-character codes as <C>)", "", "```",
              top.to_string(index=False), "```", "", "## Dead lines still without a date", "", "```",
              nodate.to_string(), "```", ""]

    d["period"] = (d["DelistingDateText"].dt.year // 5 * 5).astype("Int64")
    word = d["StatusText"].str.extract(r"^(?:DEAD|EXPIRED)\s*-?\s*([A-Z/'.]+)")[0].fillna("(date/none)")
    d["wording"] = word.where(word.isin(["DELIST.", "DELIST", "EXPD", "EXPD.", "LASD"]), d["DelistingType"])
    per = pd.crosstab(d["period"], d["wording"])
    per.to_csv(out_dir / "wording_by_period.csv")
    lines += ["## Wording of the status text by five-year period of the text date", "", "```", per.to_string(),
              "```", ""]

    st.to_csv(out_dir / "statics_with_delisting.csv", index=False)
    (out_dir / "delisting_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Written to {out_dir}")


if __name__ == "__main__":
    main()
