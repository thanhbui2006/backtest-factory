import numpy as np
import pandas as pd
import pytest

from backend.app.core.metrics import submission_checks, yearly_table


def _trade(side, entry_time, exit_time, entry, exit_, pnl, qty=1.0):
    return {"side": side, "entry_time": entry_time, "exit_time": exit_time, "entry_price": entry,
            "exit_price": exit_, "qty": qty, "pnl": pnl, "open": False}


def test_yearly_table_matches_hand_computation():
    # two years of daily bars; equity +1000 in 2023 (smooth), -500 in 2024
    t = pd.date_range("2023-01-02", "2024-12-31", freq="B")
    n23 = int((t.year == 2023).sum())
    pnl = np.where(t.year == 2023, 1000 / n23, -500 / (len(t) - n23))
    equity = 100_000 + np.cumsum(pnl)
    unix = (((t - pd.Timestamp(0)) // pd.Timedelta(seconds=1))).to_numpy()
    trades = [_trade("BUY", "2023-03-01 00:00:00", "2023-03-02 00:00:00", 100.0, 110.0, 1000.0, 2),
              _trade("SHORT", "2024-05-01 00:00:00", "2024-05-02 00:00:00", 100.0, 105.0, -500.0)]
    rows = {r["year"]: r for r in yearly_table(equity, unix, trades, 100_000, point_value=50)}
    y23, y24 = rows["2023"], rows["2024"]
    assert y23["returns_pct"] == pytest.approx(round((equity[t.year == 2023][-1] - 100_000) / 100_000 * 100, 2))
    assert (y23["long_trades"], y23["short_trades"], y24["long_trades"], y24["short_trades"]) == (1, 0, 0, 1)
    notional23 = 2 * 50 * (100 + 110)  # entry + exit notional
    assert y23["margin_bps"] == pytest.approx(round(1000 / notional23 * 1e4, 2))
    assert y23["turnover_pct"] == pytest.approx(round(notional23 / n23 / 100_000 * 100, 4))
    assert y24["returns_pct"] < 0 and y24["sharpe"] < 0 and y24["drawdown_pct"] > 0


def _metrics(**kw):
    base = {"sharpe_ratio": 1.5, "total_trades": 120, "profit_factor": 1.4, "max_drawdown_pct": 12.0,
            "net_profit": 10_000.0, "avg_trade_threshold_pass": True, "ruined_at": None,
            "fill_order_violations": 0, "fitness": 1.3}
    base.update(kw)
    return base


YEARS = [{"year": "2022", "net_profit": 4000.0}, {"year": "2023", "net_profit": 3000.0},
         {"year": "2024", "net_profit": 3000.0}]


def test_checks_pass_on_a_clean_result():
    res = {c["id"]: c["status"] for c in submission_checks(_metrics(), YEARS, [])}
    assert set(res.values()) == {"PASS"}


def test_checks_flag_each_problem():
    bad_years = [{"year": "2020", "net_profit": 9000.0}, {"year": "2021", "net_profit": -2000.0},
                 {"year": "2022", "net_profit": -1000.0}]
    res = {c["id"]: c["status"] for c in submission_checks(
        _metrics(sharpe_ratio=0.4, total_trades=12, profit_factor=0.9, avg_trade_threshold_pass=False, fitness=0.2),
        bad_years, ["LOOKAHEAD: signal at bar 5 changes"])}
    for key in ("sharpe", "trades", "profit_factor", "fitness", "costs", "lookahead", "concentration", "positive_years"):
        assert res[key] == "FAIL", key


def test_unknown_threshold_is_pending_not_pass():
    res = {c["id"]: c["status"] for c in submission_checks(_metrics(avg_trade_threshold_pass=None), YEARS, [])}
    assert res["costs"] == "PENDING"


def test_fitness_not_applicable_for_levered_turnover():
    years = [dict(y, turnover_pct=3000.0) for y in YEARS]
    res = {c["id"]: c["status"] for c in submission_checks(_metrics(fitness=0.1), years, [])}
    assert res["fitness"] == "PENDING"
