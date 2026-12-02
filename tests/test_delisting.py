import numpy as np
import pandas as pd
import pytest

from datastream.preprocessing import delisting as dl
from datastream.preprocessing.filter import DSPreprocess


@pytest.mark.parametrize("ename, dead, dtype, date", [
    ("ALPHA DEAD - DELIST.01/02/05", True, "unknown", "2005-02-01"),
    ("ALPHA DEAD - DELIST 01/02/05", True, "unknown", "2005-02-01"),
    ("ALPHA DEAD - LASD 17/04/96", True, "unknown", "1996-04-17"),
    ("ALPHA DEAD - EXPD.25/06/98", True, "unknown", "1998-06-25"),
    ("ALPHA DEAD - 12/03/98", True, "unknown", "1998-03-12"),
    ("ALPHA DEAD - EXPIRED20/07/95", True, "unknown", "1995-07-20"),
    ("ALPHA 1/7/91 EXPIRED 01/07/91", True, "unknown", "1991-07-01"),
    ("ALPHA DEAD - MERGER 13/11/96", True, "merger", "1996-11-13"),
    ("ALPHA DEAD - MERGER.01/06/07", True, "merger", "2007-06-01"),
    ("ALPHA DEAD - MERGER 696065", True, "merger", None),
    ("ALPHA DEAD - ACQUEDOTTO BY 982275", True, "merger", None),
    ("ALPHA DEAD - AQCD.BY 902317", True, "merger", None),
    ("ALPHA DEAD - T/OVER 23/07/03", True, "merger", "2003-07-23"),
    ("ALPHA DEAD - MERGER W/741684", True, "merger", None),
    ("ALPHA DEAD - ACCREDITED BY 699885", True, "merger", None),
    ("ALPHA DEAD - B'RUPT.12/01/90", True, "performance", "1990-01-12"),
    ("ALPHA DEAD - BANKRUPT MAY 97", True, "performance", "1997-05-31"),
    ("ALPHA DEAD - BANKRUPT 04/94", True, "performance", "1994-04-30"),
    ("ALPHA DEAD - DEAD", True, "unknown", None),
    ("ALPHA DEAD - T/O 915580", True, "merger", None),
    ("ALPHA DEAD - T/O BY CASH", True, "merger", None),
    ("ALPHA DEAD 12/03/04 USE 93457K", True, "merger", "2004-03-12"),
    ("ALPHA DEAD - 10/16/2003", True, "unknown", "2003-10-16"),
    ("ALPHA DEAD - 21/0706", True, "unknown", None),
    ("ALPHA DEAD - COMPANY IN LUIQ", True, "performance", None),
    ("ALPHA DEAD - LIQUIDATED", True, "performance", None),
    ("ALPHA CORP", False, None, None),
    ("PNC WARRANTS 31/8/93 DEAD - DELIST 15/09/93", True, "unknown", "1993-09-15"),   # date in the name ignored
])
def test_classify_status(ename, dead, dtype, date):
    is_dead, t, d, _ = dl.classify_status(ename)
    assert is_dead == dead
    assert t == dtype
    if date is None:
        assert pd.isna(d)
    else:
        assert d == pd.Timestamp(date)


def test_old_pattern_unchanged():
    s = pd.DataFrame({"DSCD": ["A"], "ENAME": ["A DEAD - DELIST.28/02/20"]})
    out = dl.parse_delisting_info(s)
    assert out.DelistingDate.iloc[0] == pd.Timestamp("2020-02-28")
    assert out.DelistingDateSource.iloc[0] == "ename"


def _raw_panel(stock, returns, start="2020-01-01"):
    dates = pd.bdate_range(start, periods=len(returns))
    ri = 100 * np.cumprod(1 + np.nan_to_num(np.asarray(returns, dtype=float)))
    return pd.DataFrame({"Stock": stock, "Date": dates, "Return": returns, "ReturnIndex": ri})


def test_fallback_date_is_last_nonzero_return_and_filter13_truncates():
    rets = [np.nan] + [0.01] * 9 + [0.0] * 20      # 10 trading days, then 20 padded days
    panel = pd.concat([_raw_panel("A", rets), _raw_panel("B", [np.nan] + [0.01] * 29)])
    statics = pd.DataFrame({"DSCD": ["A", "B"], "ENAME": ["A DEAD - MERGER 696065", "B CORP"]})
    st = dl.fill_missing_delisting_dates(dl.parse_delisting_info(statics), panel)
    a = st.set_index("DSCD").loc["A"]
    assert a.DelistingDate == panel[panel.Stock == "A"].Date.iloc[9]
    assert a.DelistingDateSource == "last_return"
    assert pd.isna(st.set_index("DSCD").loc["B", "DelistingDate"])        # alive: untouched

    out = DSPreprocess.filter_padded_values_delistings(panel, st, keep_padded=9)
    assert (out.Stock == "A").sum() == 10      # padded tail removed
    assert (out.Stock == "B").sum() == 30
    assert set(out.loc[out.Stock == "A", "DelistingType"]) == {"merger"}


def test_text_date_has_priority_over_fallback():
    panel = _raw_panel("A", [np.nan] + [0.01] * 9 + [0.0] * 5)
    statics = pd.DataFrame({"DSCD": ["A"], "ENAME": ["A DEAD - DELIST.31/12/21"]})
    st = dl.fill_missing_delisting_dates(dl.parse_delisting_info(statics), panel)
    assert st.DelistingDate.iloc[0] == pd.Timestamp("2021-12-31")
    assert st.DelistingDateSource.iloc[0] == "ename"


def test_delisting_return_types():
    p = pd.concat([_raw_panel("A", [np.nan, 0.01, 0.02]), _raw_panel("B", [np.nan, 0.01, 0.02]),
                   _raw_panel("C", [np.nan, 0.01, 0.02])])
    p["DelistingDate"] = pd.Timestamp("2020-01-03")
    p.loc[p.Stock == "C", "DelistingDate"] = pd.NaT
    p["DelistingType"] = p.Stock.map({"A": "merger", "B": "unknown", "C": None})

    out = DSPreprocess.adjust_for_delisting(p, delisting_return=-0.35)
    assert out.groupby("Stock").DelistingReturnApplied.sum().to_dict() == {"A": 1, "B": 1, "C": 0}

    out = DSPreprocess.adjust_for_delisting(p, delisting_return=-0.35, apply_to_types={"performance", "unknown"})
    assert out.groupby("Stock").DelistingReturnApplied.sum().to_dict() == {"A": 0, "B": 1, "C": 0}
    last_b = out[out.Stock == "B"].iloc[-1]
    assert last_b.Return == pytest.approx(1.02 * 0.65 - 1)
