"""Features of the portfolio panel computed from the filtered daily price panel (CHANGES_portfolio_panel.md).

Input: the US daily panel filtered with ``22_filter_prices_us.py --penny-mode flag`` (columns Stock, Date,
Return, Open, High, Low, Close, UnadjClose, MarketCAP, Volume, IsFilled, BidAsk_Spread), daily Fama-French
factors (decimals) and the daily VIX level.

Output (``daily_features``): one row per stock and month end t, using only days up to the last trading day of t.

    maxret     maximum daily return in t                                                  (>= 15 valid days)
    idiovol    std. dev. (ddof = 1) of the residuals of r - rf = a + b1 Mkt-RF + b2 SMB + b3 HML, days of t
                                                                                          (>= 15 valid days)
    betavix    c in r - rf = a + b Mkt-RF + c dVIX, days of t; dVIX = daily change of the VIX level in index
               points (FRED VIXCLS; change between consecutive VIX observations)          (>= 15 valid days)
    high52     Close at the last trading day of t / max of the daily Close over the last 252 trading days
               (adjusted prices)                                                          (>= 200 valid days)
    turnover   mean daily turnover over the months t-11 .. t: volume / shares outstanding, shares = MV / price
               (VO in thousands of shares, MV in millions; price = UP or adjusted P, matching the share basis of
               VO, ``volume_basis``); NASDAQ volume divided by the Gao & Ritter (2010)
               factor (2.0 before Feb 2001, 1.8 Feb-Dec 2001, 1.6 2002-2003, 1.0 from 2004) (>= 200 valid days)
    amihud     mean of |r_d| / (price_d * shares traded_d) over t-11 .. t, USD, x 1e6; days with zero volume
               are excluded (ratio undefined); same NASDAQ adjustment                      (>= 200 valid days)
    edge_12m   EDGE spread (Ardia, Guidotti & Kroencke, 2024) over the last 252 trading days from daily
               adjusted OHLC, signed estimate clipped to [0, 0.25] as in the 21-day estimate (>= 200 valid days)
    edge_t     21-day EDGE estimate of the filter script (BidAsk_Spread) at the last trading day of t
    n_valid    valid days in t

A day is valid if its return is not missing and no price was forward-filled (``IsFilled``). Filled days count
as missing in every window; their prices are not used.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DAILY_COLUMNS = ["Stock", "Date", "Return", "Open", "High", "Low", "Close", "UnadjClose", "MarketCAP", "Volume",
                 "IsFilled", "BidAsk_Spread"]
NASDAQ_CODES = {"NAS", "NMS"}
MIN_DAYS_MONTH = 15
MIN_DAYS_YEAR = 200
WINDOW_DAYS = 252
WINDOW_MONTHS = 12


# ---------------------------------------------------------------------------------------------------------
# external series
# ---------------------------------------------------------------------------------------------------------

def load_vix(path) -> pd.Series:
    """Daily VIX level from a FRED csv (observation_date, VIXCLS; missing values as '.' or empty)."""
    v = pd.read_csv(path, na_values=[".", ""])
    date_col = "observation_date" if "observation_date" in v.columns else v.columns[0]
    val_col = "VIXCLS" if "VIXCLS" in v.columns else v.columns[1]
    s = pd.Series(pd.to_numeric(v[val_col], errors="coerce").values, index=pd.to_datetime(v[date_col]),
                  name="vix").dropna().sort_index()
    return s


def vix_changes(vix: pd.Series) -> pd.Series:
    """Change between consecutive VIX observations (index points), dated at the later observation."""
    return vix.diff().dropna().rename("dvix")


def gao_ritter_factor(dates: pd.Series) -> np.ndarray:
    """Divisor for NASDAQ volume (Gao & Ritter, 2010, JFE)."""
    d = pd.to_datetime(dates).to_numpy()
    f = np.ones(len(d))
    f[d < np.datetime64("2004-01-01")] = 1.6
    f[d < np.datetime64("2002-01-01")] = 1.8
    f[d < np.datetime64("2001-02-01")] = 2.0
    return f


# ---------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------

def month_end(d: pd.Series) -> pd.Series:
    return pd.to_datetime(d).dt.to_period("M").dt.to_timestamp("M")


def _ols_by_group(keys: pd.DataFrame, y: np.ndarray, X: np.ndarray, min_obs: int):
    """OLS per group from summed cross products. Returns (group index, coefficients, residual SS, n)."""
    k = X.shape[1]
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    keys, y, X = keys[ok], y[ok], X[ok]
    cols = {"n": np.ones(len(y)), "yy": y * y}
    for i in range(k):
        cols[f"xy{i}"] = X[:, i] * y
        for j in range(i, k):
            cols[f"xx{i}{j}"] = X[:, i] * X[:, j]
    s = pd.DataFrame(cols, index=keys.index).groupby([keys.iloc[:, 0], keys.iloc[:, 1]]).sum()
    s = s[s["n"] >= min_obs]
    if s.empty:
        return s.index, np.empty((0, k)), np.empty(0), np.empty(0)
    XX = np.empty((len(s), k, k))
    for i in range(k):
        for j in range(i, k):
            XX[:, i, j] = XX[:, j, i] = s[f"xx{i}{j}"].to_numpy()
    Xy = np.stack([s[f"xy{i}"].to_numpy() for i in range(k)], axis=1)
    beta = np.einsum("gij,gj->gi", np.linalg.pinv(XX), Xy)
    ssr = np.clip(s["yy"].to_numpy() - np.einsum("gi,gi->g", beta, Xy), 0, None)
    return s.index, beta, ssr, s["n"].to_numpy()


def _rolling_months(m: pd.DataFrame, sum_cols: list[str], window: int) -> pd.DataFrame:
    """Rolling sums over calendar months per stock (months without rows count as zero)."""
    out = []
    for stock, g in m.groupby("Stock", sort=False):
        g = g.set_index("Date")[sum_cols]
        full = pd.date_range(g.index.min(), g.index.max(), freq="ME")
        r = g.reindex(full, fill_value=0).rolling(window, min_periods=1).sum().reindex(g.index)
        r["Stock"] = stock
        out.append(r.reset_index(names="Date"))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["Date"] + sum_cols + ["Stock"])


def _edge_rolling(g: pd.DataFrame) -> pd.Series:
    from bidask import edge_rolling
    return edge_rolling(g[["Open", "High", "Low", "Close"]], window=WINDOW_DAYS, sign=True,
                        min_periods=MIN_DAYS_YEAR)


# ---------------------------------------------------------------------------------------------------------
# main computation
# ---------------------------------------------------------------------------------------------------------

def daily_features(df: pd.DataFrame, ff_daily: pd.DataFrame, dvix: pd.Series,
                   nasdaq_stocks: set | None = None, volume_basis: str = "adjusted") -> pd.DataFrame:
    """Monthly features from daily data of a set of stocks (see module docstring).

    ``ff_daily``: index = date, columns Mkt-RF, SMB, HML, RF in decimals. ``dvix``: daily VIX change.
    ``nasdaq_stocks``: Datastream codes with a NASDAQ exchange code (current EXMNEM) for the volume adjustment.
    ``volume_basis``: "adjusted" (default: Datastream VO is adjusted for later capital events like P, checked
    with scripts/diagnostics/check_volume_adjustment.py on the US panel: shares = MV / P, dollar volume = P * VO)
    or "unadjusted" (VO in historical shares: shares = MV / UP, dollar volume = UP * VO)."""
    if volume_basis not in ("unadjusted", "adjusted"):
        raise ValueError(f"volume_basis must be 'unadjusted' or 'adjusted', not {volume_basis!r}")
    d = df[[c for c in DAILY_COLUMNS if c in df.columns]].copy()
    d["Date"] = pd.to_datetime(d["Date"])
    d = d.sort_values(["Stock", "Date"]).reset_index(drop=True)
    filled = d["IsFilled"].astype(bool) if "IsFilled" in d.columns else pd.Series(False, index=d.index)
    d["valid"] = d["Return"].notna() & ~filled & np.isfinite(d["Return"])
    for c in ["Open", "High", "Low", "Close"]:              # prices of filled days are not used
        d.loc[filled | (d[c] <= 0), c] = np.nan
    d["Month"] = month_end(d["Date"])
    r = d["Return"].where(d["valid"])
    keys = d[["Stock", "Month"]]

    # month level: last day, valid days, maxret, edge_t
    g = d.groupby(["Stock", "Month"], sort=False)
    m = pd.DataFrame({"last_day": g["Date"].max(), "n_valid": d["valid"].groupby([d["Stock"], d["Month"]]).sum()})
    m["maxret"] = r.groupby([d["Stock"], d["Month"]]).max().where(m["n_valid"] >= MIN_DAYS_MONTH)
    if "BidAsk_Spread" in d.columns:
        m["edge_t"] = g["BidAsk_Spread"].last()

    # daily regressions within the month
    f = ff_daily.reindex(d["Date"]).to_numpy()
    fcols = list(ff_daily.columns)
    mkt, smb, hml, rf = (f[:, fcols.index(c)] for c in ["Mkt-RF", "SMB", "HML", "RF"])
    y = (r - rf).to_numpy()
    one = np.ones(len(d))
    idx, beta, ssr, n = _ols_by_group(keys, y, np.column_stack([one, mkt, smb, hml]), MIN_DAYS_MONTH)
    m["idiovol"] = pd.Series(np.sqrt(ssr / np.maximum(n - 1, 1)), index=idx)
    dv = dvix.reindex(d["Date"]).to_numpy()
    idx, beta, _, _ = _ols_by_group(keys, y, np.column_stack([one, mkt, dv]), MIN_DAYS_MONTH)
    m["betavix"] = pd.Series(beta[:, 2], index=idx)

    # turnover and Amihud over the months t-11 .. t
    vol = d["Volume"].to_numpy(dtype=float) * 1e3
    if nasdaq_stocks:
        nas = d["Stock"].isin(nasdaq_stocks).to_numpy()
        vol = np.where(nas, vol / gao_ritter_factor(d["Date"]), vol)
    # price on the same share basis as VO (adjusted P: filled days already set to missing above)
    px = (d["UnadjClose"] if volume_basis == "unadjusted" else d["Close"]).to_numpy(dtype=float)
    px = np.where(px > 0, px, np.nan)
    shares = d["MarketCAP"].to_numpy(dtype=float) * 1e6 / px
    to = np.where(d["valid"] & (shares > 0) & np.isfinite(vol), vol / shares, np.nan)
    dollar = px * vol
    ami = np.where(d["valid"] & (dollar > 0), np.abs(r.to_numpy()) / dollar * 1e6, np.nan)
    mm = pd.DataFrame({"Stock": d["Stock"], "Date": d["Month"], "to_s": np.nan_to_num(to), "to_n": np.isfinite(to),
                       "am_s": np.nan_to_num(ami), "am_n": np.isfinite(ami)})
    mm = mm.groupby(["Stock", "Date"], sort=False).sum().reset_index()
    roll = _rolling_months(mm, ["to_s", "to_n", "am_s", "am_n"], WINDOW_MONTHS).set_index(["Stock", "Date"])
    roll.index.names = ["Stock", "Month"]
    m["turnover"] = (roll["to_s"] / roll["to_n"]).where(roll["to_n"] >= MIN_DAYS_YEAR)
    m["amihud"] = (roll["am_s"] / roll["am_n"]).where(roll["am_n"] >= MIN_DAYS_YEAR)

    # rolling windows over the last 252 trading days (rows), value at the last trading day of t
    roll_max = d.groupby("Stock", sort=False)["Close"].transform(
        lambda s: s.rolling(WINDOW_DAYS, min_periods=MIN_DAYS_YEAR).max())
    d["high52"] = d["Close"] / roll_max
    edge = pd.Series(np.nan, index=d.index)
    for _, gi in d.groupby("Stock", sort=False).groups.items():
        edge.loc[gi] = _edge_rolling(d.loc[gi]).to_numpy()
    d["edge_12m"] = edge.clip(lower=0.0, upper=0.25)
    last = d.groupby(["Stock", "Month"], sort=False)[["high52", "edge_12m"]].last()
    m = m.join(last)

    m = m.reset_index().rename(columns={"Month": "Date"})
    cols = ["Stock", "Date", "last_day", "n_valid", "maxret", "idiovol", "betavix", "high52", "turnover",
            "amihud", "edge_12m", "edge_t"]
    return m[[c for c in cols if c in m.columns]]


def daily_features_in_chunks(df: pd.DataFrame, ff_daily, dvix, nasdaq_stocks=None, chunk_size=500,
                             volume_basis: str = "adjusted") -> pd.DataFrame:
    """daily_features over chunks of stocks (limits memory of the intermediate arrays)."""
    stocks = df["Stock"].drop_duplicates().to_list()
    df = df.set_index("Stock", drop=False).sort_index()
    out = []
    for i in range(0, len(stocks), chunk_size):
        part = df.loc[stocks[i:i + chunk_size]].reset_index(drop=True)
        out.append(daily_features(part, ff_daily, dvix, nasdaq_stocks, volume_basis=volume_basis))
        logger.info(f"daily features: {min(i + chunk_size, len(stocks)):,} of {len(stocks):,} stocks")
    return pd.concat(out, ignore_index=True)
