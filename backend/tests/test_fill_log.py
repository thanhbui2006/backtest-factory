"""Fill coverage tags on exits and the log of entry signals the engine refused."""
import numpy as np

from backend.app.core.strategy_engine import StrategyEngine, StrategySettings
from backend.tests.test_strategy_engine import FREE, closed, make_df

PTS = dict(FREE, stop_basis="points", order_size_type="fixed", order_size=1)


def test_ambiguous_bar_is_tagged_and_bounded():
    # entry at bar 1 open = 100; bar 2 range 97..103 touches both SL (98) and TP (102): OHLC guesses the order
    df = make_df([100, 100, 100, 100], highs=[100, 100, 103, 100], lows=[100, 100, 97, 100])
    r = StrategyEngine(StrategySettings(**PTS, stop_loss_pct=2, take_profit_pct=2)).run(df, np.array([1, 1, 1, 1.0]))
    t = closed(r)[0]
    assert t["exit_fill"] == "ohlc_ambiguous"
    fc = r["metrics"]["fill_coverage"]
    assert fc["ohlc_ambiguous"] == 1 and fc["protective_exits"] == 1
    # the other order would have hit the other level: bound = 4 points either way from this fill
    assert fc["ambiguous_pnl_low"] <= t["pnl"] <= fc["ambiguous_pnl_high"]
    assert fc["ambiguous_pnl_high"] - fc["ambiguous_pnl_low"] == 4.0


def test_clear_bar_and_gap_tags():
    # bar 2 only reaches the target: unambiguous; then a gap down through the stop on a new entry
    df = make_df([100, 100, 101, 100, 100, 90, 90], highs=[100, 100, 103, 100, 100, 90, 90],
                 lows=[100, 100, 100, 100, 100, 89, 90])
    r = StrategyEngine(StrategySettings(**PTS, stop_loss_pct=2, take_profit_pct=2)).run(
        df, np.array([1, 1, 0, 1, 1, 1, 1.0]))
    tags = [t["exit_fill"] for t in closed(r)]
    assert tags[0] == "ohlc_clear"
    assert "gap" in tags


def test_intrabar_path_tag():
    df = make_df([100, 100, 100, 100], highs=[100, 100, 103, 100], lows=[100, 100, 97, 100])
    prices = np.array([100.0] * 4 + [100, 97, 103, 100] + [100.0] * 8)  # 4 points per bar
    offsets = np.array([0, 4, 8, 12, 16])
    r = StrategyEngine(StrategySettings(**PTS, stop_loss_pct=2, take_profit_pct=2)).run(
        df, np.array([1, 1, 1, 1.0]), (prices, offsets))
    t = closed(r)[0]
    assert t["exit_fill"] == "intrabar" and t["exit_reason"] == "SL"
    assert r["metrics"]["fill_coverage"]["intrabar"] == 1


def test_signal_exit_tag():
    r = StrategyEngine(StrategySettings(**PTS)).run(make_df([100, 101, 102, 103]), np.array([1, 0, 0, 0.0]))
    assert closed(r)[0]["exit_fill"] == "order"


def test_refused_entries_are_logged_with_reason():
    df = make_df([100.0] * 6)
    s = StrategySettings(**dict(FREE, order_size_type="percent_of_equity", order_size=1, whole_contracts=True,
                                initial_capital=50))  # 1% of $50 buys no whole contract at 100
    r = StrategyEngine(s).run(df, np.array([1, 1, 1, 0, 0, 0.0]))
    log = r["metrics"]["entry_log"]
    assert log and log[0]["reason"] == "size below one contract" and log[0]["desired"] == 1
    assert r["metrics"]["skipped_entries"] == len([e for e in log if e["reason"] == "size below one contract"])
