"""exits(stop, target, basis=...) in the code must trade exactly like the same Properties stop / target."""
import json

import numpy as np
import pytest

from backend.app.core.strategy_engine import StrategyEngine, StrategySettings
from backend.app.core.strategy_runner import compile_strategy
from backend.app.data.loader import load_dataset

BASE = '''
import numpy as np
def generate_signals(df, fast=10, slow=30):
{exits}    c = df["close"]
    return np.where(c.rolling(fast).mean() > c.rolling(slow).mean(), 1, -1)
'''
CASES = [("points", 400.0, 900.0), ("price", 1.2, 2.5), ("capital", 0.8, 1.6), ("price", 1.5, 0.0), ("capital", 0.0, 2.0)]


@pytest.mark.parametrize("basis,stop,target", CASES)
@pytest.mark.parametrize("size", [("fixed", 1.0), ("percent_of_equity", 50.0)])
def test_code_exits_equal_properties(basis, stop, target, size):
    df = load_dataset("BTC_USDT_1h.csv")
    args = ", ".join(x for x in (f"stop={stop}" if stop else "", f"target={target}" if target else "") if x)
    code_fn, err = compile_strategy(BASE.format(exits=f"    exits({args}, basis=\"{basis}\")\n"))
    assert err is None
    props_fn, _ = compile_strategy(BASE.format(exits=""))
    common = dict(direction="long_short", order_size_type=size[0], order_size=size[1], tick_size=0.01,
                  commission_type="percent", commission_value=0.05, slippage_type="ticks", slippage_value=2)
    a = StrategyEngine(StrategySettings(**common)).run(df, code_fn(df.copy()))
    b = StrategyEngine(StrategySettings(**common, stop_basis=basis, stop_loss_pct=stop, take_profit_pct=target)).run(
        df, props_fn(df.copy()))
    assert json.dumps(a["trades"]) == json.dumps(b["trades"])
    assert np.array_equal(a["equity"], b["equity"])
    assert {t["exit_reason"] for t in a["trades"]} & {"SL", "TP"}  # the levels are actually hit


def test_exits_rejects_unknown_basis():
    fn, _ = compile_strategy(BASE.format(exits='    exits(stop=1, basis="percent")\n'))
    with pytest.raises(ValueError, match="basis"):
        fn(load_dataset("BTC_USDT_1h.csv"))
