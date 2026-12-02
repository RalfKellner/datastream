import numpy as np
import pandas as pd
import pytest

from datastream import portfolio_panel as pp


def _months(start, n):
    return pd.period_range(start, periods=n, freq="M").to_timestamp(how="end").normalize()


def _baseline(n=80, seed=0, stocks=("A", "B", "C")):
    rng = np.random.default_rng(seed)
    rows = []
    for k, s in enumerate(stocks):
        dates = _months("2000-01", n)
        ret = 0.01 + 0.05 * rng.standard_normal(n)
        ri = 100 * np.cumprod(1 + ret)
        rows.append(pd.DataFrame({
            "DSCD": s, "Date": dates, "ret": np.r_[np.nan, ret[1:]], "retx": np.r_[np.nan, ret[1:] - 0.001],
            "market_cap": 100.0 * (k + 1) * ri / 100, "firm_mcap_factor": 1.0, "firm_id": f"W{k}",
            "IsPenny": 0, "delisting_date": pd.NaT, "common_equity": 50e3, "total_assets": 200e3,
            "total_assets_prev": 180e3, "operating_income": 10e3, "net_income": 5e3, "total_debt": 40e3,
            "capex": 8e3, "sales": 120e3, "sales_prev": 100e3, "bm": 0.5, "ep": 0.05, "dy_12m": 0.01,
            "exchange": "NYS", "trbc_economic_sector": "Tech", "trbc_business_sector": "Tech",
            "trbc_industry_group": "Software"}))
    return pd.concat(rows, ignore_index=True)


def _ff(start="1999-01", n=120, seed=1):
    rng = np.random.default_rng(seed)
    idx = _months(start, n)
    return pd.DataFrame({"Mkt-RF": 0.04 * rng.standard_normal(n), "RF": 0.002}, index=idx)


def _daily(b):
    return pd.DataFrame({"Stock": b["DSCD"], "Date": b["Date"], "maxret": 0.05, "idiovol": 0.02, "betavix": 0.0,
                         "high52": 0.8, "turnover": 0.005, "amihud": 0.01, "edge_12m": 0.01, "edge_t": 0.01})


def test_momentum_windows_and_seasonality():
    b = _baseline()
    rf = pp.return_features(b[["DSCD", "Date", "ret"]], _ff()).set_index(["DSCD", "Date"])
    a = b[b.DSCD == "A"].set_index("Date")["ret"]
    t = a.index[70]
    lag = lambda k: a.iloc[70 - k]
    assert rf.loc[("A", t), "mom_6"] == pytest.approx(np.prod([1 + lag(k) for k in range(1, 6)]) - 1)
    assert rf.loc[("A", t), "intmom"] == pytest.approx(np.prod([1 + lag(k) for k in range(6, 12)]) - 1)
    assert rf.loc[("A", t), "mrrev"] == pytest.approx(np.prod([1 + lag(k) for k in range(12, 18)]) - 1)
    assert rf.loc[("A", t), "mom_12_2"] == pytest.approx(np.prod([1 + lag(k) for k in range(1, 12)]) - 1)
    assert rf.loc[("A", t), "momseas_short"] == pytest.approx(lag(11))
    assert rf.loc[("A", t), "momseas_2_5"] == pytest.approx(np.mean([lag(23), lag(35), lag(47), lag(59)]))
    assert rf.loc[("A", t), "vol_12m"] == pytest.approx(np.std([lag(k) for k in range(0, 12)], ddof=1))


def test_gap_breaks_windows():
    b = _baseline()
    b = b[~((b.DSCD == "A") & (b.Date == _months("2003-01", 1)[0]))]   # remove one month
    rf = pp.return_features(b[["DSCD", "Date", "ret"]], _ff()).set_index(["DSCD", "Date"])
    t = _months("2003-03", 1)[0]        # mom_6 window t-5..t-1 contains the missing month
    assert np.isnan(rf.loc[("A", t), "mom_6"])
    assert np.isnan(rf.loc[("A", t), "mom_12_2"])


def test_beta_and_coskew_match_direct():
    b = _baseline()
    ff = _ff()
    rf = pp.return_features(b[["DSCD", "Date", "ret"]], ff).set_index(["DSCD", "Date"])
    a = b[b.DSCD == "B"].set_index("Date")["ret"]
    t = a.index[75]
    w = a.iloc[16:76].dropna()                               # t-59 .. t
    y = w.to_numpy() - ff.loc[w.index, "RF"].to_numpy()
    x = ff.loc[w.index, "Mkt-RF"].to_numpy()
    beta = np.cov(y, x, ddof=0)[0, 1] / np.var(x)
    ei, em = y - y.mean(), x - x.mean()
    cosk = np.mean(ei * em ** 2) / (np.sqrt(np.mean(ei ** 2)) * np.mean(em ** 2))
    assert rf.loc[("B", t), "beta"] == pytest.approx(beta)
    assert rf.loc[("B", t), "coskew"] == pytest.approx(cosk)
    assert np.isnan(rf.loc[("B", a.index[20]), "beta"])       # < 24 monthly returns


def test_targets_and_delisting():
    b = _baseline()
    # C delists on 2005-06-14: its last row is 2005-06 (partial month)
    b = b[~((b.DSCD == "C") & (b.Date > "2005-06-30"))].copy()
    b.loc[b.DSCD == "C", "delisting_date"] = pd.Timestamp("2005-06-14")
    ff = _ff()
    d = pp.build_portfolio_panel(b, _daily(b), ff)
    chk = pp.check_lookahead(d)
    assert chk["max_abs_diff"] == 0 and chk["ret_fwd_without_next_row"] == 0
    c = d[d.id == "C"].set_index("date")
    may = pd.Timestamp("2005-05-31")
    assert c.loc[may, "delist_fwd"] == 1 and c["delist_fwd"].sum() == 1
    assert c.loc[may, "ret_fwd"] == pytest.approx(c.loc[pd.Timestamp("2005-06-30"), "ret"])
    assert c.loc[may, "ret_fwd_dl30"] == pytest.approx((1 + c.loc[may, "ret_fwd"]) * 0.7 - 1)
    assert c.loc[may, "rf_fwd"] == pytest.approx(0.002)
    assert c.loc[may, "exret_fwd"] == pytest.approx(c.loc[may, "ret_fwd"] - 0.002)
    assert d[d.id == "A"]["delist_fwd"].sum() == 0


def test_delisting_after_last_row():
    b = _baseline()
    b = b[~((b.DSCD == "C") & (b.Date > "2005-06-30"))].copy()
    b.loc[b.DSCD == "C", "delisting_date"] = pd.Timestamp("2005-07-02")   # no trading day in July
    d = pp.build_portfolio_panel(b, _daily(b), _ff())
    c = d[d.id == "C"].set_index("date")
    jun = pd.Timestamp("2005-06-30")
    assert c.loc[jun, "delist_fwd"] == 1 and c["delist_fwd"].sum() == 1
    assert np.isnan(c.loc[jun, "ret_fwd"])
    assert c.loc[jun, "ret_fwd_dl30"] == pytest.approx(-0.30)


def test_size_groups_and_flags():
    b = _baseline(stocks=tuple("ABCDEFGHIJ"))
    b.loc[(b.DSCD == "J") & (b.Date == "2004-03-31"), "IsPenny"] = 1
    d = pp.build_portfolio_panel(b, _daily(b), _ff())
    m = d[d.date == pd.Timestamp("2004-03-31")].set_index("id")
    assert m.loc["A", "size_group"] == "micro" and m.loc["A", "is_micro"] == 1
    assert m.loc["J", "size_group"] == "big"
    assert m.loc["J", "low_price"] == 1 and m.loc["J", "in_universe"] == 0
    assert m.loc["E", "size_group"] == "small"
    assert set(pp.ID_COLUMNS + pp.FEATURES) <= set(d.columns)


def test_indmom_leave_one_out():
    b = _baseline(stocks=("A", "B", "C"))
    d = pp.build_portfolio_panel(b, _daily(b), _ff()).set_index(["id", "date"])
    t = _months("2003-06", 1)[0]
    months = _months("2003-01", 6)
    bb = b.set_index(["DSCD", "Date"])
    prod = 1.0
    for m in months:
        prev = (m.to_period("M") - 1).to_timestamp(how="end").normalize()
        w = {s: bb.loc[(s, prev), "market_cap"] for s in ("B", "C")}
        r = {s: bb.loc[(s, m), "ret"] for s in ("B", "C")}
        prod *= 1 + sum(w[s] * r[s] for s in w) / sum(w.values())
    assert d.loc[("A", t), "indmom"] == pytest.approx(prod - 1)


def test_checks_run():
    b = _baseline(stocks=tuple(f"S{k}" for k in range(30)))
    d = pp.build_portfolio_panel(b, _daily(b), _ff())
    cov = pp.coverage(d, pp.FEATURES)
    assert "nonmicro_mom_6" in cov.columns
    dec = pp.decile_check(d, ["mom_6"], min_stocks=10)
    assert set(dec.weighting) == {"EW", "VW"}
    mk = pp.market_check(d, _ff())
    assert mk["months"] > 0
