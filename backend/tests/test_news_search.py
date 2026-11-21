import pytest

from backend.app.core.optimizer import news_search
from backend.app.core.strategy_engine import StrategyEngine, StrategySettings
from backend.app.core.strategy_runner import compile_strategy
from backend.app.data.loader import economic_events, load_dataset

CODE = "def generate_signals(df, a=3, b=8):\n    c = df['close']\n    return np.where(c.rolling(a).mean() > c.rolling(b).mean(), 1.0, -1.0)"


def _events_available():
    try:
        return len(economic_events()) > 0
    except FileNotFoundError:
        return False


@pytest.mark.skipif(not _events_available(), reason="needs Economic_Events*.csv in the data folders")
def test_every_subset_matches_a_direct_backtest():
    ds = ("BTC_USDT_1h.csv", "raw", None, None)
    st = StrategySettings(order_size_type="fixed", order_size=1, direction="long_short", commission_value=0,
                          slippage_value=0)
    r = news_search(ds, CODE, st, events=["cpi", "fomc", "nonfarm_payrolls"], fitness="net_profit",
                    min_trades=0, holdout_pct=30, workers=1)
    assert r["subsets"] == 8 and len(r["results"]) == 8
    df = load_dataset(*ds)
    split = r["in_sample_bars"]
    sig = compile_strategy(CODE)[0](df.copy())
    for row in r["results"]:
        s = StrategySettings(**dict(st.to_dict(), skip_event_days=",".join(row["skip"])))
        direct = StrategyEngine(s).run(df.iloc[:split].reset_index(drop=True), sig[:split])["metrics"]
        assert row["metrics"]["net_profit"] == direct["net_profit"]
        assert row["metrics"]["total_trades"] == direct["total_trades"]
    total = next(a for a in r["attribution"] if a["event"] == "(all trades)")
    full = StrategyEngine(st).run(df, sig)["trades"]
    assert total["trades"] == sum(not t["open"] for t in full)
