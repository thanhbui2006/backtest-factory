"""Performance breakdown by year, VIX regime, weekday and hour, computed from closed trades."""
import pandas as pd

from backend.app.core.metrics import breakdown


def trade(entry, pnl, side="BUY"):
    return {"entry_time": entry, "exit_time": entry, "pnl": float(pnl), "pnl_pct": 0.0, "duration_bars": 1,
            "commission": 0.0, "mae_pct": 0.0, "mfe_pct": 0.0, "qty": 1.0, "side": side, "open": False}


def test_groups_by_year_weekday_and_hour():
    trades = [trade("2023-12-29 10:00:00", 100), trade("2024-01-02 10:00:00", -50), trade("2024-01-05 15:00:00", 30)]
    b = breakdown(trades, 10_000)
    assert {g["group"]: g["net_profit"] for g in b["year"]} == {"2023": 100.0, "2024": -20.0}
    assert {g["group"]: g["total_trades"] for g in b["weekday"]} == {"Tue": 1, "Fri": 2}
    assert [g["group"] for g in b["hour"]] == ["10", "15"]


def test_vix_regime_uses_previous_close_only():
    vix = pd.DataFrame({"dt": pd.to_datetime(["2024-01-02", "2024-01-03"]), "close": [12.0, 31.0]})
    # Entered on Jan 3 before that day's close (31) existed: the known level is Jan 2's 12 -> low regime.
    b = breakdown([trade("2024-01-03 10:00:00", 50), trade("2024-01-04 10:00:00", -40)], 10_000, vix=vix)
    assert {g["group"]: g["net_profit"] for g in b["vix_regime"]} == {"VIX < 15": 50.0, "VIX > 25": -40.0}


def test_trades_before_any_vix_history_are_unknown():
    vix = pd.DataFrame({"dt": pd.to_datetime(["2024-01-02"]), "close": [20.0]})
    b = breakdown([trade("2024-01-02 09:00:00", 10)], 10_000, vix=vix)
    assert b["vix_regime"][0]["group"] == "unknown"


def test_open_trades_are_excluded():
    t = trade("2024-01-02 10:00:00", 999)
    t["open"] = True
    assert breakdown([t], 10_000)["year"] == []


def test_vix_regimes_are_ordered_low_to_high():
    vix = pd.DataFrame({"dt": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]), "close": [30.0, 20.0, 10.0]})
    trades = [trade("2024-01-02 10:00:00", 1), trade("2024-01-03 10:00:00", 1), trade("2024-01-04 10:00:00", 1)]
    assert [g["group"] for g in breakdown(trades, 10_000, vix=vix)["vix_regime"]] == ["VIX < 15", "VIX 15-25", "VIX > 25"]
