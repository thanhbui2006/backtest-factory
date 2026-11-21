"""Stop / target in multiples of ATR."""
import json

import numpy as np
import pytest

from backend.app.core.strategy_engine import StrategyEngine, StrategySettings, wilder_atr
from backend.app.core.strategy_runner import compile_strategy
from backend.app.data.loader import load_dataset

CODE = '''
import numpy as np
def generate_signals(df, fast=10, slow=30):
{exits}    c = df["close"]
    return np.where(c.rolling(fast).mean() > c.rolling(slow).mean(), 1, -1)
'''


def test_wilder_atr_by_hand():
    h = np.array([10.0, 11.0, 12.0, 11.5, 13.0])
    l = np.array([9.0, 9.5, 10.5, 10.0, 11.0])
    c = np.array([9.5, 10.5, 11.0, 10.5, 12.5])
    a = wilder_atr(h, l, c, 3)
    # TR: 1.0, max(1.5, 1.5, 0) = 1.5, max(1.5, 1.5, 0) = 1.5, max(1.5, 0.5, 1.0) = 1.5, max(2.0, 2.5, 0.5) = 2.5
    assert np.isnan(a[:2]).all()
    assert a[2] == pytest.approx((1.0 + 1.5 + 1.5) / 3)
    assert a[3] == pytest.approx((a[2] * 2 + 1.5) / 3)
    assert a[4] == pytest.approx((a[3] * 2 + 2.5) / 3)


@pytest.mark.parametrize("on_close", [False, True])
def test_atr_levels_use_only_the_bar_before_the_order_and_match_exits(on_close):
    df = load_dataset("BTC_USDT_1h.csv")
    common = dict(direction="long_short", order_size_type="fixed", order_size=1, tick_size=0.01,
                  process_orders_on_close=on_close, atr_period=14, slippage_value=0.0, bar_magnifier=False)
    props_fn, _ = compile_strategy(CODE.format(exits=""))
    out = StrategyEngine(StrategySettings(**common, stop_basis="atr", stop_loss_pct=1.5, take_profit_pct=3.0)).run(
        df, props_fn(df.copy()))
    code_fn, _ = compile_strategy(CODE.format(exits='    exits(stop=1.5, target=3.0, basis="atr")\n'))
    via_code = StrategyEngine(StrategySettings(**common)).run(df, code_fn(df.copy()))
    assert json.dumps(out["trades"]) == json.dumps(via_code["trades"])
    reasons = {t["exit_reason"] for t in out["trades"]}
    assert {"SL", "TP"} <= reasons
    # the stop of each SL exit sits 1.5 ATR of the right bar away from the entry (before slippage/gaps)
    atr = wilder_atr(*(df[k].to_numpy(float) for k in ("high", "low", "close")), 14)
    t_index = {t: i for i, t in enumerate(df["unix_time"])}
    opens = df["open"].to_numpy(float)
    checked = 0
    for t in out["trades"]:
        if t["exit_reason"] not in ("SL", "TP"):
            continue
        i = t_index[t["entry_unix"]]
        k = i if on_close else i - 1
        if not np.isfinite(atr[k]):
            continue  # entered during ATR warm-up: the level comes from the first ATR known later
        side = 1 if t["side"] == "BUY" else -1
        mult = -1.5 if t["exit_reason"] == "SL" else 3.0
        level = round(round((t["entry_price"] + side * mult * atr[k]) / 0.01) * 0.01, 10)
        gap_open = opens[t_index[t["exit_unix"]]]
        assert t["exit_price"] == pytest.approx(level, abs=1e-6) or t["exit_price"] == pytest.approx(gap_open, abs=1e-6)
        checked += 1
    assert checked > 5


def test_atr_levels_do_not_look_ahead():
    df = load_dataset("BTC_USDT_1h.csv")
    fn, _ = compile_strategy(CODE.format(exits='    exits(stop=1.0, target=2.0, basis="atr")\n'))
    s = StrategySettings(direction="long_short", order_size_type="fixed", order_size=1, tick_size=0.01)
    full = StrategyEngine(s).run(df, fn(df.copy()))["trades"]
    cut = df.iloc[:900].reset_index(drop=True)
    part = StrategyEngine(s).run(cut, fn(cut.copy()))["trades"]
    last = int(cut["unix_time"].iloc[-1])
    closed = lambda ts: [t for t in ts if not t["open"] and t["exit_unix"] < last]
    assert json.dumps(closed(part)) == json.dumps(closed(full)[:len(closed(part))]) and closed(part)
