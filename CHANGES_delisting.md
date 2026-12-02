# Delisting dates and delisting types (December 2026, branch `fix/delisting-dates`)

Affects `scripts/22_filter_prices_us.py`, `scripts/22_filter_prices_eu.py`, filter (13) and the delisting
return (`DSPreprocess.filter_padded_values_delistings`, `DSPreprocess.adjust_for_delisting`).
New module `src/datastream/preprocessing/delisting.py`, tests `tests/test_delisting.py`, diagnostic
`scripts/diagnostics/check_delisting_dates.py`.

## Problem

Datastream has no static field for the delisting date or the delisting reason. It appends a status text to
the name (ENAME) of dead lines. Both filter scripts only read one form of it:

```python
statics["ENAME"].str.extract(r"DELIST\.(\d{2}/\d{2}/\d{2})")
```

Every other form was ignored: `DELIST dd/mm/yy` (space instead of dot), `EXPD`, `EXPIRED`, `LASD`, date only,
`MERGER dd/mm/yy`, `MERGER <code>`, `ACQUEDOTTO BY <code>`, `T/OVER`, `B'RUPT`, `DEAD - DEAD`, ... A dead line
without a parsed date

* was not truncated by filter (13): its padded tail stayed in the panel until the staleness filter (14) cut it
  after 30 identical return-index values, so up to 30 trading days with 0% return remained;
* received no delisting return.

US statics (December 2026), lines passing the static filters (1)–(5): 19,992 lines, 12,307 dead.
6,511 had a parsed date; about 5,800 had none (≈ 4,700 merger/acquisition texts, ≈ 1,100 other texts).
In the September review this showed up as the filter (13) warning for ≈ 7,800 dead lines (all US statics).

## Change

1. **Delisting date from all status text forms** (`delisting.parse_delisting_info`): first date after
   `DEAD`/`EXPIRED` in ENAME (`dd/mm/yy`, `d/m/yy`, `dd/mm/yyyy`, `dd.mm.yy`; month and year such as `04/94`
   or `MAY 97` → last day of that month). Dates in the company name before the status text are ignored.
   Lines with the old pattern get exactly the same date as before (6,511 of 6,511 checked).
2. **Fallback for dead lines without a date in the text** (`delisting.fill_missing_delisting_dates`):
   delisting date = last day with a non-zero return in the raw daily panel (the last day the return index
   changed), computed before filter (13). Filter (13) truncates there, so no padded day is kept for these
   lines (L&S keep up to nine padded days before Datastream's delisting date; with the last trading day as the
   date there is no padded day left to keep). `DelistingDateSource` = `ename` | `last_return`.
3. **Delisting type** from the status text: `merger` (merger, acquisition, takeover, exchange or
   reorganisation into another line), `performance` (bankruptcy, Chapter 11, liquidation), `unknown`
   (DELIST, EXPD/EXPIRED, LASD, date only, DEAD, ...). The columns `IsDead`, `DelistingType`,
   `DelistingDateText`, `DelistingDate`, `DelistingDateSource`, `StatusText` are written to
   `statics_filtered_<penny>.csv`; `DelistingType` and `DelistingDateSource` are also carried in the filtered
   panel.
4. **Delisting return by type (optional):** `adjust_for_delisting(..., apply_to_types=...)`. All delisted
   stocks are truncated; only the listed types receive the delisting return. US: `DELISTING_RETURN_TYPES`
   at the top of the script; Europe: `--delisting-return-types` (default: all types).
5. **Default delisting return switched off (decision 2 December 2026).** Main version without delisting
   return, as in Landis & Skouras (2021): US `DELISTING_RETURN = None`, Europe `--delisting-return` default
   `nan`. Robustness check: US `DELISTING_RETURN = -0.35`, Europe `--delisting-return -0.35` (all types).
   Delisted stocks are truncated at their delisting date in both versions.

Result for the US statics above (static-filter universe): 12,361 dead lines (EXPIRED now counted as dead as
well); 9,570 with a date in the text, the remaining ≈ 2,800 get the fallback date where the panel has a
non-zero return.

## Important caveat: the delisting type is not time-consistent

Datastream's wording changed over time (text dates of dead lines in the US static-filter universe):

| Period | `DELIST.` | merger texts | other |
|---|---|---|---|
| 1985–89 | 1,014 | 36 | 22 |
| 1990–94 | 1,117 | 224 | 226 |
| 1995–99 | 228 | 1,061 | 257 |
| 2000–04 | 321 | 629 | 236 |
| 2005–09 | 888 | 128 | 188 |
| 2010–14 | 637 | 2 | 7 |
| 2015–19 | 880 | 0 | 2 |
| 2020–26 | 1,170 | 0 | 4 |

From about 2008 on every dead line reads `DELIST.dd/mm/yy`, takeovers included (e.g. Hess, Ansys, Juniper
Networks, Walgreens Boots Alliance, Kellanova in 2025). Before about 2005 most takeovers are written as
`MERGER ...`. A rule "no delisting return for mergers" would therefore exempt takeovers in the 1990s but not
in the 2010s. Consequences:

* The type is reported, but it should **not** be used to switch the delisting return on and off in research
  results without a time-consistent rule.
* With −35% for all types (robustness check), the uniform −35% reaches about twice as many stocks as before (the
  previous code reached only the `DELIST.` lines, so none of the 1995–2004 takeovers written as
  `MERGER ...`, but all post-2008 takeovers). The uniform −35% treats takeovers (typically positive announcement returns) like
  performance-related delistings (Shumway, 1997: ≈ −30% for performance-related NYSE/AMEX delistings).
* The delisting return is not part of Landis & Skouras (2021); it is therefore switched off by default (point 5)
  and kept as a robustness check. A time-consistent alternative would be a price-based rule (e.g. delisting
  return only if the stock lost a large part of its value before delisting or traded below a price threshold).

## US diagnostic (2 December 2026, all 38,888 US lines, `--panels`)

* Text date minus last non-zero return (10,911 dead lines with both): median 1 day, 25%–75%: 0–5 days,
  5%–95%: −1 to 52 days. The text date is essentially the last trading day, so the fallback (last non-zero
  return) is consistent with it.
* 125 lines with the text date more than 31 days before the last non-zero return, 147 more than 365 days after
  it (≈ 2.5%; partly non-common lines removed by filter 1).
* Fallback date for 2,840 dead lines (2,698 merger texts); 222 remain without a date (mostly `DEAD - DEAD`,
  `EXPIRED`); they have no non-zero return and are removed by filter (11).

## EU diagnostic (2 December 2026, all 35,616 European lines, `--panels`)

* 23,433 dead lines; with a date in the text: 10,466 (old regex) → 21,905. Frequent European forms:
  `DEAD - dd/mm/yy` (8,528), `DEAD - DELIST dd/mm/yy` (1,239), `DEAD - DEAD dd/mm/yy` (842), takeovers as
  `T/O BY <code>`, `T/O <code>`, `T/O CASH`, `EXCHANGE INTO`, `CONVERSION`, replacements as `dd/mm/yy USE <code>`.
  Added after this check: `T/O` and `USE <code>` as merger texts, `LIQ`/`LUIQ` as performance, US date order
  (`10/16/2003`) where dd/mm is impossible.
* Text date minus last non-zero return (15,148 lines): median 8 days, 25%–75%: 1–64 days, 95%: 641 days;
  1,228 lines more than a year after the last price change, 105 more than a month before it. European lines
  often stop trading (suspension, no price changes) long before Datastream's delisting date; filter (13) keeps
  at most nine padded days before the text date, so these frozen tails are removed in either case.
* Fallback date for 1,271 lines (935 takeover texts, which in Europe rarely carry a date); 257 remain without a
  date (mostly `DEAD - DEAD`, `DEAD`; no non-zero return, removed by filter (11)).
* Wording over time: takeover texts hardly ever carry a date; `DELIST.` dominates from 2015 on. The type is even
  less usable as a delisting reason than in the US.

## How to check

```
uv run python scripts/diagnostics/check_delisting_dates.py --region US --panels
uv run python scripts/diagnostics/check_delisting_dates.py --region EU --panels
```

Report in `<data-path>/checks/delisting/delisting_report.md`: counts before/after, frequent status texts per
type, lines still without a date, wording by period, gap between the text date and the last non-zero return.
After rerunning 22: compare `filter_report_0.25.csv` and the market sanity checks (VW market vs. Fama-French,
cumulative drift) with the previous run.
