"""Delisting date and delisting type of dead Datastream lines (see CHANGES_delisting.md).

Datastream gives no delisting date or reason as a static field. It appends a status text to the name
(ENAME) of dead or expired lines, for example

    "... DEAD - DELIST.01/02/05"      "... DEAD - DELIST 01/02/05"     "... DEAD - LASD 17/04/96"
    "... DEAD - EXPD.25/06/98"        "... DEAD - 12/03/98"            "... DEAD - MERGER 13/11/96"
    "... DEAD - MERGER 696065"        "... DEAD - ACQUEDOTTO BY 982275" "... DEAD - T/OVER 23/07/03"
    "... DEAD - DEAD"                 "... DEAD - BANKRUPT MAY 97"     "... EXPIRED 01/07/91"

Until December 2026 only the first form ("DELIST." followed by dd/mm/yy) was parsed. About half of the dead
US lines in the universe had no delisting date: they were not truncated by filter (13) and received no
delisting return.

parse_delisting_info(statics)
    IsDead              ENAME carries a DEAD or EXPIRED status text
    DelistingType       reason given in the status text: "merger" (merger, acquisition, takeover, exchange or
                        reorganisation into another line), "performance" (bankruptcy, Chapter 11, liquidation)
                        or "unknown" (DELIST, EXPD/EXPIRED, LASD, date only, DEAD, ...).
                        CAUTION: Datastream's wording changed over time. Until about 2005 takeovers are mostly
                        written as "MERGER ...", from about 2008 on every dead line reads "DELIST.dd/mm/yy",
                        takeovers included. The type is therefore NOT a time-consistent delisting reason and
                        is only reported (see CHANGES_delisting.md).
    DelistingDateText   first date in the status text (dd/mm/yy, d/m/yy, dd/mm/yyyy, dd.mm.yy; mm/dd/yyyy only
                        where dd/mm is impossible; a month and
                        year such as "04/94" or "MAY 97" -> last day of the month)
    DelistingDate       = DelistingDateText (filled by fill_missing_delisting_dates where missing)
    DelistingDateSource "ename" | "last_return" | missing

fill_missing_delisting_dates(statics, panel)
    For dead lines without a date in the status text: the last day with a non-zero return in the raw daily
    panel (the last day the return index changed). Truncating there removes the padded tail.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# status text: first DEAD / EXPIRED (as a word) and everything after it
STATUS_REGEX = re.compile(r"\b(DEAD|EXPIRED)\b(.*)$")

# merger / acquisition / takeover / exchange into another line (no performance-related delisting)
MERGER_REGEX = re.compile(
    r"MERG|MERRG|ACQ|AQD|AQCD|AQRD|ACCRED|T/OVER|TAKE ?OVER|TKOVR|EXCH|\bSEE\b|CONV|AMALG|REORG"
    r"|\bT/O\b|\bUSE\s+[0-9A-Z]{6}\b|\bBY\s+[0-9A-Z]{6}\b|\bW/\s*[0-9A-Z]{6}\b",
)
# explicit performance-related reason (bankruptcy, liquidation)
PERFORMANCE_REGEX = re.compile(r"BANKR|B'RUPT|BKRPT|CHAP\.?\s*11|CHAPTER|LIQUID|\bLUIQ|\bLIQ\b|RECEIVER|INSOLV")

DATE_REGEX = re.compile(r"(?<!\d)(\d{1,2})[/.](\d{1,2})[/.](\d{2}|\d{4})(?!\d)")
MM_YY_REGEX = re.compile(r"(?<![\d/.])(\d{1,2})/(\d{2})(?![\d/.])")
MONTH_YEAR_REGEX = re.compile(r"\b(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\.?\s*/?\s*(\d{2}|\d{4})\b")
MONTHS = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
                                      "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], start=1)}

MERGER, PERFORMANCE, UNKNOWN = "merger", "performance", "unknown"


def _year(y: str) -> int:
    y = int(y)
    if y >= 100:
        return y
    return 2000 + y if y <= 68 else 1900 + y      # same pivot as pandas/strptime %y


def parse_status_date(text: str) -> pd.Timestamp:
    """First valid date in a status text, NaT if none."""
    for d, m, y in DATE_REGEX.findall(text):
        d, m = int(d), int(m)
        if m > 12 and d <= 12:      # US order mm/dd/yyyy (only where dd/mm is impossible, e.g. 10/16/2003)
            d, m = m, d
        try:
            return pd.Timestamp(year=_year(y), month=m, day=d)
        except ValueError:
            continue
    for mo, y in MM_YY_REGEX.findall(text):          # "BANKRUPT 04/94" -> end of April 1994
        if 1 <= int(mo) <= 12:
            return pd.Timestamp(year=_year(y), month=int(mo), day=1) + pd.offsets.MonthEnd(0)
    mm = MONTH_YEAR_REGEX.search(text)
    if mm:
        start = pd.Timestamp(year=_year(mm.group(2)), month=MONTHS[mm.group(1)[:3]], day=1)
        return start + pd.offsets.MonthEnd(0)
    return pd.NaT


def classify_status(ename: str) -> tuple[bool, str | None, pd.Timestamp, str]:
    """(is_dead, delisting type, date from the text, status text) for one ENAME."""
    m = STATUS_REGEX.search(str(ename))
    if m is None:
        return False, None, pd.NaT, ""
    status = (m.group(1) + m.group(2)).strip()
    rest = m.group(2)
    if PERFORMANCE_REGEX.search(rest):
        dtype = PERFORMANCE
    elif MERGER_REGEX.search(rest):
        dtype = MERGER
    else:
        dtype = UNKNOWN
    return True, dtype, parse_status_date(rest), status


def parse_delisting_info(statics: pd.DataFrame, ename_col: str = "ENAME") -> pd.DataFrame:
    """Add IsDead, DelistingType, DelistingDateText, DelistingDate, DelistingDateSource, StatusText."""
    out = statics.copy()
    parsed = [classify_status(e) for e in out[ename_col].astype(str)]
    out["IsDead"] = [p[0] for p in parsed]
    out["DelistingType"] = pd.Series([p[1] for p in parsed], index=out.index, dtype="object")
    out["DelistingDateText"] = pd.to_datetime(pd.Series([p[2] for p in parsed], index=out.index))
    out["StatusText"] = [p[3] for p in parsed]
    out["DelistingDate"] = out["DelistingDateText"]
    out["DelistingDateSource"] = pd.Series(np.where(out["DelistingDate"].notna(), "ename", None),
                                           index=out.index, dtype="object")
    return out


def last_return_dates(panel: pd.DataFrame, stock_col: str = "Stock", ret_col: str = "Return") -> pd.Series:
    """Last date with a non-zero, non-missing return per stock."""
    r = panel[ret_col]
    moved = panel.loc[r.notna() & (r != 0), [stock_col, "Date"]]
    return moved.groupby(stock_col)["Date"].max()


def fill_missing_delisting_dates(statics: pd.DataFrame, panel: pd.DataFrame,
                                 stock_col: str = "Stock", ret_col: str = "Return") -> pd.DataFrame:
    """Dead lines without a date in the status text: DelistingDate = last day with a non-zero return.

    `panel` is the raw daily panel (before filter 13) with the columns Stock, Date and Return. Lines without
    any non-zero return keep a missing date (filter 11/12 remove them anyway)."""
    out = statics.copy()
    if "IsDead" not in out.columns:
        out = parse_delisting_info(out)
    need = out["IsDead"] & out["DelistingDate"].isna()
    if not need.any():
        return out
    last = last_return_dates(panel[panel[stock_col].isin(set(out.loc[need, "DSCD"]))], stock_col, ret_col)
    fill = out.loc[need, "DSCD"].map(last)
    ok = fill.notna()
    idx = fill[ok].index
    out.loc[idx, "DelistingDate"] = fill[ok].values
    out.loc[idx, "DelistingDateSource"] = "last_return"
    return out


def summarize(statics: pd.DataFrame) -> pd.DataFrame:
    """Dead lines by delisting type and date source (for logs and the diagnostic)."""
    dead = statics[statics["IsDead"]]
    src = dead["DelistingDateSource"].fillna("none")
    return pd.crosstab(dead["DelistingType"], src, margins=True, margins_name="total")
