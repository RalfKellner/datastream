"""Portfolio panel (US): monthly panel for sparse portfolio policies (CHANGES_portfolio_panel.md).

Inputs: baseline panel built on the penny-flagged universe (``41_build_baseline_panel.py --penny 0.25_flag``),
monthly daily-panel features (``45_build_portfolio_daily_features.py``), statics, monthly Fama-French factors.

One row per stock and month end t; every feature uses information available at the end of t. Monthly
return-based features are computed on a complete monthly grid per stock (months without a row count as missing),
so that a window never spans a gap.

Identifiers and universe
    id, wc_id, date, me (firm market value, USD m), size_group (micro / small / big: NYSE 20th / 50th percentile
    of firm me), is_micro, in_universe (= 1 - low_price), low_price (penny stock-month), exchange, trbc_*,
    ret, retx, ret_fwd, rf_fwd, exret_fwd, delist_fwd, ret_fwd_dl30, edge_t

Baseline characteristics (definitions of validation.characteristics / sustainability_dataset.add_controls, with
firm-level market value)
    log_me     log firm market value (USD m)
    log_bm     log(book equity / firm market value), positive book equity  (baseline ``bm``)
    ep         net income / firm market value                               (baseline ``ep``)
    mom_12_2   cumulative return t-11 .. t-1 (all 11 months)
    str_1      return of t
    op         operating income / book equity, positive book equity
    ag         total assets / previous-report total assets - 1
    leverage   total debt / total assets;   invest_ta  capex / total assets
    roe        net income / book equity (positive);   sales_growth  sales / previous-year sales - 1
    vol_12m    std of monthly returns t-11 .. t (all 12)
    dy_12m     dividends of the last 12 months / price (baseline)

Monthly return features
    mom_6          cumulative return t-5 .. t-1 (all 5)
    intmom         cumulative return t-11 .. t-6 (all 6)
    mrrev          cumulative return t-17 .. t-12 (all 6)
    momseas_short  return of t-11
    momseas_2_5    mean return of t-23, t-35, t-47, t-59 (>= 2 of 4)
    beta           slope of monthly excess returns on Mkt-RF, t-59 .. t (>= 24)
    coskew         mean(e_i e_m^2) / (sqrt(mean(e_i^2)) mean(e_m^2)), demeaned excess returns, t-59 .. t (>= 24)
    indmom         (robustness only) value-weighted return of the stock's TRBC industry group over t-5 .. t,
                   excluding the stock (weights: line market value at the end of the previous month), all 6 months

Daily features (portfolio_features): maxret, idiovol, betavix, high52, turnover, amihud, edge_12m, edge_t.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from datastream.panel_builder import WS_UNIT

logger = logging.getLogger(__name__)

NYSE_CODES = {"NYS"}
DAILY_FEATURES = ["maxret", "idiovol", "betavix", "high52", "turnover", "amihud", "edge_12m"]
BASELINE_FEATURES = ["log_me", "log_bm", "ep", "mom_12_2", "str_1", "op", "ag", "leverage", "invest_ta", "roe",
                     "sales_growth", "vol_12m", "dy_12m"]
MONTHLY_FEATURES = ["mom_6", "intmom", "mrrev", "momseas_short", "momseas_2_5", "beta", "coskew"]
OPTIONAL_FEATURES = ["indmom"]
FEATURES = BASELINE_FEATURES + MONTHLY_FEATURES + DAILY_FEATURES
ID_COLUMNS = ["id", "wc_id", "date", "me", "size_group", "is_micro", "in_universe", "low_price", "exchange",
              "trbc_economic_sector", "trbc_business_sector", "trbc_industry_group", "ret", "retx",
              "ret_fwd", "rf_fwd", "exret_fwd", "delist_fwd", "ret_fwd_dl30", "edge_t"]
DELISTING_RETURN_ALT = -0.30


# ---------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------

def _add_months(s: pd.Series, n: int) -> pd.Series:
    return (pd.to_datetime(s).dt.to_period("M") + n).dt.to_timestamp(how="end").dt.normalize()


def monthly_grid(d: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Complete monthly grid per stock (first to last month); added months have missing values."""
    span = d.groupby("DSCD")["Date"].agg(["min", "max"])
    p0 = span["min"].dt.to_period("M")
    n = pd.Series([x.n for x in (span["max"].dt.to_period("M") - p0)], index=span.index) + 1
    ids = np.repeat(span.index.to_numpy(), n.to_numpy())
    offs = np.concatenate([np.arange(k) for k in n.to_numpy()])
    months = (np.repeat(p0.to_numpy(), n.to_numpy()) + offs)
    grid = pd.DataFrame({"DSCD": ids, "Date": pd.PeriodIndex(months, freq="M").to_timestamp(how="end").normalize()})
    return grid.merge(d[["DSCD", "Date"] + cols], on=["DSCD", "Date"], how="left")


def _roll(s: pd.Series, by: pd.Series, window: int, min_periods: int, how: str = "sum") -> pd.Series:
    r = getattr(s.groupby(by).rolling(window, min_periods=min_periods), how)()
    return r.reset_index(level=0, drop=True).reindex(s.index)


def _cum(lr: pd.Series, by: pd.Series, first_lag: int, n: int) -> pd.Series:
    """Cumulative return over months t-first_lag-n+1 .. t-first_lag (all n required); lr = log(1 + r)."""
    return np.expm1(_roll(lr, by, n, n).groupby(by).shift(first_lag))


# ---------------------------------------------------------------------------------------------------------
# monthly return features
# ---------------------------------------------------------------------------------------------------------

def return_features(b: pd.DataFrame, ff_monthly: pd.DataFrame) -> pd.DataFrame:
    """mom_12_2, vol_12m, mom_6, intmom, mrrev, momseas_*, beta, coskew per DSCD/Date of ``b`` (columns DSCD,
    Date, ret). ``ff_monthly``: index month end, columns Mkt-RF, RF (decimals)."""
    g = monthly_grid(b, ["ret"]).sort_values(["DSCD", "Date"]).reset_index(drop=True)
    by = g["DSCD"]
    r = g["ret"]
    lr = np.log1p(r)
    out = g[["DSCD", "Date"]].copy()
    out["mom_12_2"] = _cum(lr, by, 1, 11)
    out["mom_6"] = _cum(lr, by, 1, 5)
    out["intmom"] = _cum(lr, by, 6, 6)
    out["mrrev"] = _cum(lr, by, 12, 6)
    out["vol_12m"] = _roll(r, by, 12, 12, "std")
    out["momseas_short"] = r.groupby(by).shift(11)
    lags = pd.concat([r.groupby(by).shift(k) for k in (23, 35, 47, 59)], axis=1)
    out["momseas_2_5"] = lags.mean(axis=1).where(lags.notna().sum(axis=1) >= 2)

    ff = ff_monthly.reindex(g["Date"].to_numpy())
    x = pd.Series(ff["Mkt-RF"].to_numpy(), index=g.index)
    y = r - ff["RF"].to_numpy()
    ok = y.notna() & x.notna()
    xs, ys = x.where(ok), y.where(ok)
    s = {k: _roll(v.fillna(0.0), by, 60, 1) for k, v in
         {"n": ok.astype(float), "x": xs, "y": ys, "xx": xs * xs, "xy": xs * ys, "yy": ys * ys,
          "xxy": xs * xs * ys}.items()}
    n = s["n"]
    mx, my, mxx, mxy, myy, mxxy = (s[k] / n for k in ["x", "y", "xx", "xy", "yy", "xxy"])
    var_x = mxx - mx ** 2
    var_y = myy - my ** 2
    enough = n >= 24
    out["beta"] = ((mxy - mx * my) / var_x).where(enough & (var_x > 0))
    m3 = mxxy - 2 * mx * mxy - my * mxx + 2 * mx ** 2 * my          # mean((y - my)(x - mx)^2)
    out["coskew"] = (m3 / (np.sqrt(var_y.clip(lower=0)) * var_x)).where(enough & (var_x > 0) & (var_y > 0))
    return b[["DSCD", "Date"]].merge(out, on=["DSCD", "Date"], how="left")


def industry_momentum(b: pd.DataFrame, industry: str = "trbc_industry_group") -> pd.Series:
    """Leave-one-out VW industry return, compounded over t-5 .. t (weights: market value at t-1)."""
    g = monthly_grid(b, ["ret", "market_cap", industry]).sort_values(["DSCD", "Date"]).reset_index(drop=True)
    g[industry] = g.groupby("DSCD")[industry].transform(lambda s: s.ffill().bfill())
    w = g.groupby("DSCD")["market_cap"].shift(1)
    ok = g["ret"].notna() & (w > 0) & g[industry].notna()
    wr = (w * g["ret"]).where(ok, 0.0)
    ww = w.where(ok, 0.0)
    keys = [g["Date"], g[industry]]
    num = wr.groupby(keys).transform("sum") - wr
    den = ww.groupby(keys).transform("sum") - ww
    loo = (num / den).where((den > 0) & g[industry].notna())
    g["indmom"] = _cum(np.log1p(loo), g["DSCD"], 0, 6)
    return b[["DSCD", "Date"]].merge(g[["DSCD", "Date", "indmom"]], on=["DSCD", "Date"], how="left")["indmom"]


# ---------------------------------------------------------------------------------------------------------
# universe, size groups, targets
# ---------------------------------------------------------------------------------------------------------

def nyse_size_groups(d: pd.DataFrame) -> pd.DataFrame:
    """20th / 50th percentile of firm market value over NYSE firms (one value per firm and month)."""
    nyse = d[d["exchange"].isin(NYSE_CODES) & (d["me"] > 0)]
    firm = nyse.assign(fid=nyse["wc_id"].fillna(nyse["id"])).drop_duplicates(["date", "fid"])
    bp = firm.groupby("date")["me"].quantile([0.2, 0.5]).unstack()
    bp.columns = ["nyse_p20", "nyse_p50"]
    out = d[["date"]].join(bp, on="date")
    me = d["me"]
    grp = np.select([me < out["nyse_p20"], me < out["nyse_p50"], me >= out["nyse_p50"]], ["micro", "small", "big"],
                    default=None)
    res = pd.DataFrame({"size_group": pd.Series(grp, index=d.index).where(me.notna() & out["nyse_p20"].notna())},
                       index=d.index)
    res["is_micro"] = np.where(res["size_group"].isna(), np.nan, (res["size_group"] == "micro").astype(float))
    return pd.concat([res, out[["nyse_p20", "nyse_p50"]]], axis=1)


def targets(d: pd.DataFrame, rf_monthly: pd.Series) -> pd.DataFrame:
    """ret_fwd, rf_fwd, exret_fwd, delist_fwd, ret_fwd_dl30 (rows sorted by id, date; ``ret`` consecutive)."""
    d = d.sort_values(["id", "date"])
    g = d.groupby("id")
    nxt = _add_months(d["date"], 1)
    consecutive = g["date"].shift(-1) == nxt
    out = pd.DataFrame(index=d.index)
    out["ret_fwd"] = g["ret"].shift(-1).where(consecutive)
    out["rf_fwd"] = rf_monthly.reindex(nxt.to_numpy()).to_numpy()
    out["exret_fwd"] = out["ret_fwd"] - out["rf_fwd"]
    # exit month of dead stocks: delisting month if the stock trades in it, else the month after its last row
    last = g["date"].transform("max")
    dl = pd.to_datetime(d["delisting_date"])
    dl_month = _add_months(dl, 0)
    exit_month = pd.Series(np.where(dl_month == last, last, _add_months(last, 1)), index=d.index)
    exit_month = exit_month.where(dl.notna())
    out["delist_fwd"] = (nxt == exit_month).astype("int8")
    base = out["ret_fwd"].where(out["ret_fwd"].notna(), 0.0)
    out["ret_fwd_dl30"] = np.where(out["delist_fwd"] == 1, (1 + base) * (1 + DELISTING_RETURN_ALT) - 1,
                                   out["ret_fwd"])
    return out


# ---------------------------------------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------------------------------------

def _clean_str(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip()
    return s.where(~s.str.upper().isin({"", "NA", "N/A", "#N/A", "NAN", "NONE", "NULL"}))


def build_portfolio_panel(baseline: pd.DataFrame, daily: pd.DataFrame, ff_monthly: pd.DataFrame,
                          statics: pd.DataFrame | None = None, with_indmom: bool = True) -> pd.DataFrame:
    """Assemble the portfolio panel (see module docstring). ``ff_monthly`` index: month-end timestamps."""
    b = baseline.copy()
    b["DSCD"] = b["DSCD"].astype(str).str.strip()
    b["Date"] = pd.to_datetime(b["Date"])
    b = b.sort_values(["DSCD", "Date"]).reset_index(drop=True)
    if statics is not None:
        st = statics.copy()
        st["DSCD"] = st["DSCD"].astype(str).str.strip()
        st = st.drop_duplicates("DSCD").set_index("DSCD")
        for src, dst in [("EXMNEM", "exchange"), ("TR1N", "trbc_economic_sector"), ("TR2N", "trbc_business_sector"),
                         ("TR3N", "trbc_industry_group")]:
            if dst not in b.columns and src in st.columns:
                b[dst] = b["DSCD"].map(_clean_str(st[src]))
    for c in ["exchange", "trbc_economic_sector", "trbc_business_sector", "trbc_industry_group"]:
        b[c] = _clean_str(b[c]) if c in b.columns else pd.NA

    factor = b["firm_mcap_factor"].fillna(1.0) if "firm_mcap_factor" in b.columns else 1.0
    d = pd.DataFrame({"id": b["DSCD"], "date": b["Date"]})
    d["wc_id"] = _clean_str(b["firm_id"]) if "firm_id" in b.columns else pd.NA
    d["me"] = b["market_cap"].where(b["market_cap"] > 0) * factor
    d["exchange"] = b["exchange"]
    for c in ["trbc_economic_sector", "trbc_business_sector", "trbc_industry_group"]:
        d[c] = b[c]
    d["low_price"] = b["IsPenny"].fillna(0).astype("int8") if "IsPenny" in b.columns else np.int8(0)
    d["in_universe"] = (1 - d["low_price"]).astype("int8")
    d["ret"] = b["ret"]
    d["retx"] = b["retx"] if "retx" in b.columns else np.nan
    d["delisting_date"] = b["delisting_date"] if "delisting_date" in b.columns else pd.NaT

    # baseline characteristics (firm-level market value)
    be = b["common_equity"].where(b["common_equity"] > 0) if "common_equity" in b.columns else np.nan
    ta = b["total_assets"].where(b["total_assets"] > 0) if "total_assets" in b.columns else np.nan
    d["log_me"] = np.log(d["me"])
    d["log_bm"] = np.log(b["bm"].where(b["bm"] > 0)) if "bm" in b.columns else np.log(be / (d["me"] * WS_UNIT))
    d["ep"] = b["ep"] if "ep" in b.columns else b["net_income"] / (d["me"] * WS_UNIT)
    d["str_1"] = d["ret"]
    d["op"] = b["operating_income"] / be if "operating_income" in b.columns else np.nan
    d["ag"] = (b["total_assets"] / b["total_assets_prev"].where(b["total_assets_prev"] > 0) - 1
               if {"total_assets", "total_assets_prev"} <= set(b.columns) else np.nan)
    d["leverage"] = b["total_debt"] / ta if "total_debt" in b.columns else np.nan
    d["invest_ta"] = b["capex"] / ta if "capex" in b.columns else np.nan
    d["roe"] = b["net_income"] / be if "net_income" in b.columns else np.nan
    d["sales_growth"] = (b["sales"] / b["sales_prev"].where(b["sales_prev"] > 0) - 1
                         if {"sales", "sales_prev"} <= set(b.columns) else np.nan)
    d["dy_12m"] = b["dy_12m"] if "dy_12m" in b.columns else np.nan

    rf = return_features(b[["DSCD", "Date", "ret"]], ff_monthly)
    for c in ["mom_12_2", "vol_12m"] + MONTHLY_FEATURES:
        d[c] = rf[c].to_numpy()
    if with_indmom:
        d["indmom"] = industry_momentum(b[["DSCD", "Date", "ret", "market_cap", "trbc_industry_group"]]).to_numpy()

    dd = daily.rename(columns={"Stock": "id", "Date": "date"}).copy()
    dd["id"] = dd["id"].astype(str).str.strip()
    dd["date"] = pd.to_datetime(dd["date"])
    keep = [c for c in DAILY_FEATURES + ["edge_t"] if c in dd.columns]
    d = d.merge(dd[["id", "date"] + keep], on=["id", "date"], how="left", validate="one_to_one")

    d = pd.concat([d, nyse_size_groups(d)], axis=1)
    d = pd.concat([d, targets(d, ff_monthly["RF"])], axis=1)

    cols = ID_COLUMNS + FEATURES + (OPTIONAL_FEATURES if with_indmom else []) + ["nyse_p20", "nyse_p50"]
    return d[cols].sort_values(["date", "id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------
# checks (spec section 6)
# ---------------------------------------------------------------------------------------------------------

EXPECTED_SIGNS = {
    "mom_12_2": "+", "mom_6": "+", "intmom": "+", "high52": "+", "momseas_short": "+", "momseas_2_5": "+",
    "op": "+", "log_bm": "+", "str_1": "-", "maxret": "-", "idiovol": "-", "ag": "-", "mrrev": "-",
    "turnover": "-", "beta": "?", "coskew": "?", "betavix": "?", "amihud": "?",
}


def check_lookahead(d: pd.DataFrame) -> dict:
    """ret_fwd at t equals ret at t+1 of the same stock (where both exist)."""
    d = d.sort_values(["id", "date"])
    g = d.groupby("id")
    nxt_ret = g["ret"].shift(-1).where(g["date"].shift(-1) == _add_months(d["date"], 1))
    both = d["ret_fwd"].notna() & nxt_ret.notna()
    diff = (d["ret_fwd"] - nxt_ret).abs()[both]
    return {"pairs": int(both.sum()), "max_abs_diff": float(diff.max()) if len(diff) else 0.0,
            "ret_fwd_without_next_row": int((d["ret_fwd"].notna() & nxt_ret.isna()).sum())}


def coverage(d: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Share of non-missing values per feature and year: (a) in_universe, (b) in_universe and not micro."""
    u = d[d["in_universe"] == 1]
    year = u["date"].dt.year
    a = u[features].notna().groupby(year).mean().add_prefix("all_")
    nm = u[u["is_micro"] == 0]
    b = nm[features].notna().groupby(nm["date"].dt.year).mean().add_prefix("nonmicro_")
    return pd.concat([a, b], axis=1)


def low_coverage(cov: pd.DataFrame, features: list[str], start_year: int = 1999, threshold: float = 0.8) -> dict:
    """Features with < threshold coverage of non-micro firm-months from start_year on (windows filled)."""
    res = {}
    for f in features:
        c = cov.loc[cov.index >= start_year, f"nonmicro_{f}"]
        if len(c) and c.mean() < threshold:
            res[f] = round(float(c.mean()), 3)
    return res


def decile_check(d: pd.DataFrame, features: list[str], min_stocks: int = 100) -> pd.DataFrame:
    """Monthly decile sorts of non-micro in_universe stocks; EW and VW high-minus-low exret_fwd."""
    u = d[(d["in_universe"] == 1) & (d["is_micro"] == 0) & d["exret_fwd"].notna() & (d["me"] > 0)]
    rows = []
    for f in features:
        x = u[["date", f, "exret_fwd", "me"]].dropna()
        x = x[x.groupby("date")[f].transform("count") >= min_stocks]
        if x.empty:
            continue
        x["dec"] = x.groupby("date")[f].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
        x["wr"] = x["exret_fwd"] * x["me"]
        gr = x.groupby(["date", "dec"])
        ew = gr["exret_fwd"].mean().unstack()
        vw = (gr["wr"].sum() / gr["me"].sum()).unstack()
        for name, p in [("EW", ew), ("VW", vw)]:
            hml = (p[9] - p[0]).dropna()
            t = hml.mean() / (hml.std(ddof=1) / np.sqrt(len(hml))) if len(hml) > 1 else np.nan
            rows.append({"feature": f, "weighting": name, "months": len(hml), "mean_hml": hml.mean(),
                         "t_stat": t, "expected_sign": EXPECTED_SIGNS.get(f, "?"),
                         "sign_ok": (np.nan if EXPECTED_SIGNS.get(f, "?") == "?" else
                                     float(np.sign(hml.mean()) == (1 if EXPECTED_SIGNS[f] == "+" else -1)))})
    return pd.DataFrame(rows, columns=["feature", "weighting", "months", "mean_hml", "t_stat", "expected_sign",
                                       "sign_ok"])


def market_check(d: pd.DataFrame, ff_monthly: pd.DataFrame) -> dict:
    """VW mean of ret_fwd (non-micro, in universe; weights me at t) vs. Mkt-RF + RF of t+1."""
    u = d[(d["in_universe"] == 1) & (d["is_micro"] == 0) & d["ret_fwd"].notna() & (d["me"] > 0)]
    vw = (u["ret_fwd"] * u["me"]).groupby(u["date"]).sum() / u["me"].groupby(u["date"]).sum()
    vw.index = _add_months(pd.Series(vw.index), 1).to_numpy()
    mkt = (ff_monthly["Mkt-RF"] + ff_monthly["RF"]).reindex(vw.index)
    both = pd.concat([vw.rename("panel"), mkt.rename("ff")], axis=1).dropna()
    te = (both["panel"] - both["ff"]).std() * np.sqrt(12)
    return {"months": int(len(both)), "corr": float(both.corr().iloc[0, 1]),
            "mean_diff_pa": float((both["panel"] - both["ff"]).mean() * 12), "tracking_error_pa": float(te)}


def delisting_check(d: pd.DataFrame) -> dict:
    dl = d[d["delist_fwd"] == 1]
    return {"delist_fwd_rows": int(len(dl)),
            "with_partial_month_return": int(dl["ret_fwd"].notna().sum()),
            "without_return_in_exit_month": int(dl["ret_fwd"].isna().sum())}
