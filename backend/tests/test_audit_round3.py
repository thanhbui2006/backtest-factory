"""Audit round 3: drawdown from starting capital in portfolios; impact slippage sized on the whole exit order."""
import numpy as np

from backend.app.core.portfolio import combine
from backend.app.core.strategy_engine import StrategyEngine, StrategySettings


def test_portfolio_drawdown_counts_the_start():
    a = {"name": "A", "initial_capital": 10000, "days": [20240102, 20240103], "equity": [9000, 9500]}
    b = {"name": "B", "initial_capital": 10000, "days": [20240102, 20240103], "equity": [10000, 10000]}
    out = combine([a, b], 10000)
    assert out["metrics"]["max_drawdown"] == 1000.0
    assert out["assets"][0]["max_drawdown"] == 1000.0


def test_impact_exit_sized_on_whole_order():
    from backend.tests.test_strategy_engine import make_df
    df = make_df([100.0] * 8)
    s = StrategySettings(slippage_type="impact", slippage_value=1.0, order_size_type="fixed", order_size=1,
                         pyramiding=3, commission_value=0.0, initial_capital=1e6)
    e = StrategyEngine(s)
    calls = []
    real = e._slip
    e._slip = lambda price, i=0, qty=0.0: calls.append(qty) or real(price, i, qty)
    e.run(df, np.array([0, 3, 3, 0, 0, 0, 0, 0], dtype=float))
    assert calls[0] == 3 and calls[-1] == 3 and len(calls) == 2, calls


def test_psr_matches_excess_sharpe():
    from backend.app.core.metrics import calculate_report
    rng = np.random.default_rng(1)
    r = rng.standard_normal(252) * 0.01
    r = r - r.mean() + 0.02 / 252
    eq = 1e5 * np.cumprod(1 + r)
    times = (np.arange(252) * 86400 * 365.25 / 251).astype(np.int64)
    m = calculate_report(eq, [], [], eq, times, 1e5, 0.0, 0.0, risk_free_rate=0.02)
    assert abs(m["psr_pct"] - 50.0) < 1.0, m["psr_pct"]


def test_cash_per_order_charged_once_per_order():
    from backend.tests.test_strategy_engine import make_df
    df = make_df([100.0] * 8)
    s = StrategySettings(commission_type="cash_per_order", commission_value=5.0, order_size_type="fixed",
                         order_size=1, pyramiding=3, slippage_value=0.0, initial_capital=1e6)
    out = StrategyEngine(s).run(df, np.array([0, 3, 3, 0, 0, 0, 0, 0], dtype=float))
    closed = [t for t in out["trades"] if not t["open"]]
    assert len(closed) == 3
    assert out["metrics"]["commission_paid"] == 10.0  # 5 on the entry order + 5 on the exit order
    assert abs(sum(t["commission"] for t in closed) - 10.0) < 1e-3  # each record rounds to 4 decimals
    assert abs(out["metrics"]["net_profit"] + 10.0) < 1e-9
