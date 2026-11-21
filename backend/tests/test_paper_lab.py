import numpy as np
import pytest

from backend.app.core import paper_lab as pl

GOOD = '''import numpy as np
import pandas as pd

def generate_signals(df: pd.DataFrame, lookback=60, z=2.0) -> np.ndarray:
    c = df["close"]
    t = (c - c.shift(lookback)) / (c.diff().rolling(lookback).std() * np.sqrt(lookback))
    return (t / z).clip(-1, 1).to_numpy()
'''


@pytest.mark.parametrize("bad, why", [
    ("import os\ndef generate_signals(df, a=1):\n    return os.system('x')", "import"),
    ("def generate_signals(df, a=1):\n    return open('x').read()", "open"),
    ("def generate_signals(df, a=1):\n    return df.__class__", "dunder"),
    ("def generate_signals(df, a=1):\n    df.to_csv('x'); return df['close']", "to_"),
    ("import pandas as pd\ndef generate_signals(df, a=1):\n    return pd.read_csv('x')", "read_"),
    ("def generate_signals(df, a='x'):\n    return df['close']", "string default"),
    ("def generate_signals(df, a):\n    return df['close']", "no default"),
    ("def f(df):\n    return 1", "missing function"),
    ("def generate_signals(df, a=1):\n    return eval('1')", "eval"),
])
def test_static_check_rejects(bad, why):
    assert pl.static_check(bad), why


def test_good_code_passes_every_check():
    v = pl.verify_source(GOOD)
    assert v["pass"], v


def test_lookahead_is_caught():
    peek = GOOD.replace('c.shift(lookback)', 'c.shift(-5)')
    v = pl.verify_source(peek)
    assert not v["pass"]
    assert any("tương lai" in c["name"] and not c["pass"] for c in v["checks"])


def test_out_of_range_and_runtime_error_are_caught():
    assert not pl.verify_source(GOOD.replace("(t / z).clip(-1, 1)", "(t * 10)"))["pass"]
    v = pl.verify_source(GOOD.replace('df["close"]', 'df["nope"]'))
    assert not v["pass"] and any(c["name"].startswith("Chạy") and not c["pass"] for c in v["checks"])


def test_sandbox_never_unpickles_child_output():
    out = pl.sandbox_run(GOOD, [pl._synthetic(300)])
    assert isinstance(out[0], np.ndarray) and out[0].dtype == np.float64


def test_analysis_requires_schema_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(pl, "ROOT", str(tmp_path))
    pid = "abcdef123456"
    pl._write(pid, "meta.json", {"id": pid, "status": "ingested", "added": 0, "filename": "x.pdf"})
    with pytest.raises(ValueError):
        pl.set_analysis(pid, {"title": "x"})
    a = {k: ([] if pl.SCHEMA["properties"][k]["type"] == "array" else {} if pl.SCHEMA["properties"][k]["type"] == "object"
             else True if pl.SCHEMA["properties"][k]["type"] == "boolean" else "x") for k in pl.SCHEMA["required"]}
    a["code"] = GOOD
    pl.set_analysis(pid, a)
    assert pl.get(pid)["verify"]["pass"] and pl.get(pid)["meta"]["status"] == "read"


def test_bad_paper_id_rejected():
    with pytest.raises(ValueError):
        pl._dir("../../etc")


def test_code_params_and_param_passing():
    assert pl.code_params(GOOD) == {"lookback": 60, "z": 2.0}
    df = pl._synthetic(400)
    a = pl.sandbox_run(GOOD, [df])[0]
    b = pl.sandbox_run(GOOD, [df], params={"lookback": 30})[0]
    assert not np.allclose(np.nan_to_num(a), np.nan_to_num(b))
