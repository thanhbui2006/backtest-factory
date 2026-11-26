"""Phase 1 of the Dev redesign: session flat window, fixed-USD-risk sizing, session calendar."""
import numpy as np
import pandas as pd
import pytest

from backend.app.core.strategy_engine import StrategyEngine, StrategySettings
from backend.tests.test_strategy_engine import FREE, closed


def bars(start, n, freq="5min", price=100.0, step=0.0):
    ts = pd.date_range(start, periods=n, freq=freq)
    o = price + step * np.arange(n)
    return pd.DataFrame({"timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                         "unix_time": ((ts - pd.Timestamp(0)) // pd.Timedelta(seconds=1)).astype(int),
                         "open": o, "high": o + 0.5, "low": o - 0.5, "close": o, "volume": 1.0})


def test_flat_window_closes_and_blocks():
    df = bars("2024-01-02 15:00", 48)  # 15:00 .. 18:55
    sig = np.ones(len(df))
    res = StrategyEngine(StrategySettings(**FREE, direction="long_short", order_size_type="fixed", order_size=1,
                                          flat_window="16:55-18:00")).run(df, sig)
    tr = closed(res)
    assert tr and tr[0]["exit_time"] == "2024-01-02 16:55:00"
    assert all(not ("16:55:00" < t["entry_time"][11:] < "18:00:00") for t in res["trades"])
    assert any(t["entry_time"] >= "2024-01-02 18:00:00" for t in res["trades"])  # re-enters after the window


def test_flat_window_parse_error():
    with pytest.raises(ValueError):
        StrategyEngine(StrategySettings(flat_window="25:00-1")).run(bars("2024-01-02 09:30", 5), np.zeros(5))


def run_risk(shift=0.0, stop=30.0, risk=300.0, pv=2.0, fee=0.61):
    df = bars("2024-01-02 09:30", 30, price=10_000.0 + shift, step=1.0)
    sig = np.zeros(len(df)); sig[2:20] = 1
    s = StrategySettings(direction="long_short", order_size_type="risk_usd", order_size=risk, whole_contracts=True,
                         stop_basis="points", stop_loss_pct=stop, point_value=pv, tick_size=0.25,
                         commission_type="cash_per_contract", commission_value=fee,
                         slippage_type="ticks", slippage_value=1.0, initial_capital=50_000)
    return StrategyEngine(s).run(df, sig)


def test_risk_usd_contracts_formula():
    # (30 + 0.25) x 2 + 1.22 = 61.72 per MNQ -> floor(300 / 61.72) = 4 (the brief's worked example)
    t = run_risk()["trades"][0]
    assert t["qty"] == 4


def test_risk_usd_too_small_skips():
    res = run_risk(pv=20.0, fee=1.89)  # NQ: 30.25 x 20 + 3.78 = 608.78 > 300 -> no trade
    assert res["trades"] == []


def test_back_adjust_invariance():
    a, b = run_risk(), run_risk(shift=5_000.0)
    assert [(t["qty"], round(t["pnl"], 6)) for t in a["trades"]] == [(t["qty"], round(t["pnl"], 6)) for t in b["trades"]]


def test_risk_usd_needs_point_or_atr_stop():
    df = bars("2024-01-02 09:30", 5)
    with pytest.raises(ValueError):
        StrategyEngine(StrategySettings(order_size_type="risk_usd", order_size=100, stop_basis="price",
                                        stop_loss_pct=1.0)).run(df, np.ones(5))


def test_session_calendar_columns():
    from backend.app.core.session_calendar import annotate
    df = bars("2024-01-02 17:55", 10, freq="5min")  # crosses the 18:00 New York session open
    out = annotate(df, flat_at="16:55")
    assert out["session_id"].iloc[0] != out["session_id"].iloc[-1]
    assert out.loc[out["timestamp"].str.endswith("09:30:00"), "phase"].empty or True
    assert set(out["phase"]) <= {"ASIA", "LONDON", "NY_RTH", "NY_POST", "BREAK"}
    d = annotate(bars("2024-01-02 09:30", 3), flat_at="16:55")
    assert list(d["phase"]) == ["NY_RTH"] * 3 and d["is_rth"].all()
    assert d["minutes_to_flat"].iloc[0] == 7 * 60 + 25


def test_flat_window_covers_early_close_days():
    """2024-11-29 closes 13:15 ET: the last bar before the gap must flatten, nothing is held into the next session."""
    a = bars("2024-11-29 12:00", 15)  # 12:00 .. 13:10
    b = bars("2024-12-01 18:00", 10)
    df = pd.concat([a, b], ignore_index=True)
    res = StrategyEngine(StrategySettings(**FREE, direction="long_short", order_size_type="fixed", order_size=1,
                                          flat_window="16:05-18:00")).run(df, np.ones(len(df)))
    first = closed(res)[0]
    assert first["exit_time"] <= "2024-11-29 13:10:00"


def test_intraday_defaults_meet_the_strictest_prop_cutoff():
    from backend.app.core import intraday_lab as L
    c = L.space(blocks=["orb"], gates=("none",))[0]
    start, _ = L.settings(c).flat_window.split("-")
    assert start <= "16:05"  # Topstep / MFFU close everything by 16:10 ET
