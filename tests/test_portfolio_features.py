import numpy as np
import pandas as pd
import pytest
from bidask import edge

from datastream import portfolio_features as pf


def _synthetic(n_days=400, seed=0, stock="A", start="2000-01-03"):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    mkt = 0.01 * rng.standard_normal(n_days)
    smb = 0.005 * rng.standard_normal(n_days)
    hml = 0.005 * rng.standard_normal(n_days)
    rf = np.full(n_days, 0.0001)
    ff = pd.DataFrame({"Mkt-RF": mkt, "SMB": smb, "HML": hml, "RF": rf}, index=dates)
    vix = pd.Series(20 + np.cumsum(rng.standard_normal(n_days)), index=dates)
    eps = 0.02 * rng.standard_normal(n_days)
    ret = rf + 1.2 * mkt + 0.5 * smb - 0.3 * hml + eps
    close = 50 * np.cumprod(1 + ret)
    open_ = close * (1 + 0.003 * rng.standard_normal(n_days))
    high = np.maximum(open_, close) * (1 + 0.01 * rng.random(n_days))
    low = np.minimum(open_, close) * (1 - 0.01 * rng.random(n_days))
    df = pd.DataFrame({"Stock": stock, "Date": dates, "Return": np.r_[np.nan, ret[1:]], "Open": open_,
                       "High": high, "Low": low, "Close": close, "UnadjClose": close, "MarketCAP": close * 10.0,
                       "Volume": 50.0, "IsFilled": False, "BidAsk_Spread": 0.01})
    return df, ff, vix


def test_maxret_idiovol_betavix_match_direct_computation():
    df, ff, vix = _synthetic()
    out = pf.daily_features(df, ff, pf.vix_changes(vix)).set_index(["Stock", "Date"])
    month = pd.Timestamp("2000-06-30")
    sub = df[(df.Date.dt.to_period("M") == month.to_period("M"))]
    assert out.loc[("A", month), "maxret"] == pytest.approx(sub.Return.max())

    f = ff.loc[sub.Date]
    y = sub.Return.to_numpy() - f.RF.to_numpy()
    X = np.column_stack([np.ones(len(y)), f["Mkt-RF"], f.SMB, f.HML])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    assert out.loc[("A", month), "idiovol"] == pytest.approx(np.std(y - X @ b, ddof=1))

    dv = pf.vix_changes(vix).reindex(sub.Date).to_numpy()
    X2 = np.column_stack([np.ones(len(y)), f["Mkt-RF"], dv])
    b2, *_ = np.linalg.lstsq(X2, y, rcond=None)
    assert out.loc[("A", month), "betavix"] == pytest.approx(b2[2])


def test_min_observations_and_filled_days():
    df, ff, vix = _synthetic()
    jan = df.Date.dt.month.eq(3) & df.Date.dt.year.eq(2000)
    idx = df.index[jan][:10]                     # 10 filled days in March 2000 -> fewer than 15 valid days
    df.loc[idx, "IsFilled"] = True
    out = pf.daily_features(df, ff, pf.vix_changes(vix)).set_index("Date")
    mar = out.loc[pd.Timestamp("2000-03-31")]
    assert mar.n_valid == jan.sum() - 10
    assert np.isnan(mar.maxret) and np.isnan(mar.idiovol) and np.isnan(mar.betavix)
    # 12-month windows need 200 valid days
    assert out.loc[: pd.Timestamp("2000-09-30"), "turnover"].isna().all()
    assert out.loc[pd.Timestamp("2001-06-30"), "turnover"] > 0


def test_turnover_amihud_units_and_gao_ritter():
    df, ff, vix = _synthetic(start="2000-01-03")
    out = pf.daily_features(df, ff, pf.vix_changes(vix)).set_index("Date")
    out_nas = pf.daily_features(df, ff, pf.vix_changes(vix), nasdaq_stocks={"A"}).set_index("Date")
    m = pd.Timestamp("2001-04-30")
    # turnover = VO*1e3 / (MV*1e6/UP) = 50e3 / (10*close*1e6/close) = 0.005
    assert out.loc[m, "turnover"] == pytest.approx(0.005)
    # window 2000-05 .. 2001-04: NASDAQ divisor 2.0 before Feb 2001, 1.8 afterwards
    w = df[(df.Date > "2000-04-30") & (df.Date <= "2001-04-30")].iloc[0:]
    w = w[w.Return.notna()]
    fac = pf.gao_ritter_factor(w.Date)
    assert out_nas.loc[m, "turnover"] == pytest.approx(np.mean(0.005 / fac))
    ami = np.mean(np.abs(w.Return) / (w.UnadjClose * 50e3) * 1e6)
    assert out.loc[m, "amihud"] == pytest.approx(ami)


def test_gao_ritter_factor():
    f = pf.gao_ritter_factor(pd.Series(pd.to_datetime(["2000-12-29", "2001-02-01", "2001-12-31", "2002-01-02",
                                                       "2003-12-31", "2004-01-02"])))
    assert list(f) == [2.0, 1.8, 1.8, 1.6, 1.6, 1.0]


def test_high52_and_edge_12m_use_trailing_252_days():
    df, ff, vix = _synthetic()
    out = pf.daily_features(df, ff, pf.vix_changes(vix)).set_index("Date")
    m = pd.Timestamp("2001-03-30") if pd.Timestamp("2001-03-30") in out.index else out.index[14]
    last = df[df.Date <= out.loc[m, "last_day"]].tail(252)
    assert out.loc[m, "high52"] == pytest.approx(last.Close.iloc[-1] / last.Close.max())
    e = edge(last.Open.to_numpy(), last.High.to_numpy(), last.Low.to_numpy(), last.Close.to_numpy(), sign=True)
    assert out.loc[m, "edge_12m"] == pytest.approx(min(max(e, 0.0), 0.25), abs=1e-10)
    assert out.loc[m, "edge_t"] == 0.01


def test_no_future_data_used():
    df, ff, vix = _synthetic()
    full = pf.daily_features(df, ff, pf.vix_changes(vix)).set_index("Date")
    cut = pd.Timestamp("2000-09-30")
    trunc = pf.daily_features(df[df.Date <= cut], ff, pf.vix_changes(vix)).set_index("Date")
    cols = ["maxret", "idiovol", "betavix", "high52", "turnover", "amihud", "edge_12m"]
    pd.testing.assert_frame_equal(full.loc[:cut, cols], trunc.loc[:cut, cols])


def test_chunks_equal_single_run():
    a, ff, vix = _synthetic(seed=1, stock="A")
    b, _, _ = _synthetic(seed=2, stock="B")
    b[["Return", "Close", "Open", "High", "Low", "UnadjClose"]] *= 1.0
    both = pd.concat([a, b])
    one = pf.daily_features(both, ff, pf.vix_changes(vix))
    ch = pf.daily_features_in_chunks(both, ff, pf.vix_changes(vix), chunk_size=1)
    pd.testing.assert_frame_equal(one.sort_values(["Stock", "Date"]).reset_index(drop=True),
                                  ch.sort_values(["Stock", "Date"]).reset_index(drop=True))


def test_load_vix_fred_format(tmp_path):
    p = tmp_path / "VIXCLS.csv"
    p.write_text("observation_date,VIXCLS\n2020-01-02,12.47\n2020-01-03,.\n2020-01-06,13.85\n2020-01-07,\n")
    v = pf.load_vix(p)
    assert len(v) == 2 and v.iloc[-1] == 13.85
    assert pf.vix_changes(v).iloc[0] == pytest.approx(13.85 - 12.47)


def test_volume_basis_adjusted_uses_adjusted_price():
    df, ff, vix = _synthetic()
    df["UnadjClose"] = df["Close"] * 2.0          # e.g. a later 2:1 split: unadjusted price twice the adjusted one
    unadj = pf.daily_features(df, ff, pf.vix_changes(vix), volume_basis="unadjusted").set_index("Date")
    adj = pf.daily_features(df, ff, pf.vix_changes(vix)).set_index("Date")
    m = pd.Timestamp("2001-04-30")
    # shares = MV/UP is half of MV/P -> turnover twice as high with the unadjusted basis
    assert unadj.loc[m, "turnover"] == pytest.approx(2 * adj.loc[m, "turnover"])
    assert adj.loc[m, "amihud"] == pytest.approx(2 * unadj.loc[m, "amihud"])
    with pytest.raises(ValueError):
        pf.daily_features(df, ff, pf.vix_changes(vix), volume_basis="other")
