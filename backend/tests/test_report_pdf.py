import numpy as np
import pandas as pd
import pymupdf

from backend.app.core.analytics import tear_sheet
from backend.app.core.report_pdf import build_report
from backend.app.core.verdict import verdict

SECRET_CODE = "def generate_signals(df, secret_len=37):\n    return np.ones(len(df))"


def _payload():
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2022-01-03", periods=700)
    eq = 100_000 * np.cumprod(1 + rng.normal(0.0006, 0.01, 700))
    close = 4000 * np.cumprod(1 + rng.normal(0.0003, 0.011, 700))
    trades = [{"pnl": float(p), "commission": 2.5, "entry_unix": int(days[i].timestamp()), "exit_unix": int(days[i].timestamp()) + 3600,
               "qty": 1, "entry_price": 4000.0, "mae": -50.0, "mfe": 80.0, "return_on_equity_pct": float(p) / 1000}
              for i, p in enumerate(rng.normal(40, 300, 150))]
    a = tear_sheet([int(d.strftime("%Y%m%d")) for d in days], eq, close, trades, 100_000, 50.0)
    metrics = {"total_return_pct": 51.23, "cagr_pct": 16.1, "benchmark_return_pct": 9.8, "net_profit": 51230.0, "sharpe_ratio": 1.42,
               "sortino_ratio": 2.01, "max_drawdown_pct": 12.4, "calmar_ratio": 1.3, "profit_factor": 1.35, "win_rate_pct": 54.0,
               "total_trades": 150, "avg_trade": 341.5, "psr_pct": 97.1, "largest_win_pct_of_gross": 4.2,
               "max_consecutive_wins": 7, "max_consecutive_losses": 5}
    v = verdict({"trades": 150, "net_profit": 51230.0, "sharpe": 1.42, "years": 2.7, "psr_pct": 97.1, "max_dd_pct": 12.4})
    return {"label": "Báo cáo chiến lược", "dataset": {"instrument": "ES_1m.csv", "timeframe": "15m", "start": "2022-01-03",
            "end": "2024-09-06", "bars": 42000}, "metrics": metrics, "verdict": v, "analytics": a,
            "confidence": {"sharpe": 1.4, "sharpe_ci95": [0.3, 2.5], "years": 2.7, "min_track_record_years": 1.9, "haircut_sharpe": 0.9},
            "montecarlo": _mc(rng),
            # things a careless caller might pass: the builder must ignore them
            "strategy_code": SECRET_CODE, "parameters": {"secret_len": 37}, "run": {"run_id": "abc123def", "code_sha256": "f00dbabe"}}


def _mc(rng):
    """Shape of a real /api/backtest/montecarlo trade_bootstrap result."""
    paths = 100_000 + np.cumsum(rng.normal(40, 300, (200, 150)), axis=1)
    x = np.arange(150)
    bands = {f"p{q}": np.percentile(paths, q, axis=0).round(2).tolist() for q in (5, 25, 50, 75, 95)}
    dds = rng.uniform(4, 20, 200)
    cnt, edges = np.histogram(dds, bins=30)
    return {"method": "trade_bootstrap", "n_sims": 200, "x_axis": "trade", "prob_loss_pct": 6.0, "risk_of_ruin_pct": 0.4,
            "total_return_pct": {"p5": -3.0, "p25": 20.0, "p50": 40.0, "p75": 60.0, "p95": 90.0},
            "max_drawdown_pct": {"p5": 8.0, "p25": 11.0, "p50": 14.0, "p75": 18.0, "p95": 25.0},
            "fan": {"x": x.tolist(), "bands": bands},
            "dd_hist": {"counts": cnt.tolist(), "edges": edges.round(3).tolist(), "real": 12.4, "pct_worse_than_real": 41.5}}


def _text(pdf: bytes) -> str:
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    return "\n".join(p.get_text() for p in doc).replace("\xa0", " ")


def test_pdf_is_valid_and_shows_results():
    pdf = build_report(_payload())
    assert pdf[:5] == b"%PDF-"
    t = _text(pdf)
    for s in ("+51.23%", "1.42", "-12.40%", "150", "MONTHLY RETURNS", "MONTE CARLO", "EQUITY VS BUY & HOLD", "2022-01-03", "ANALYTICS",
              "EQUITY PATHS: PERCENTILE FAN", "Fewer than 1 in 100 simulations hit the ruin drawdown.", "About 42 in 100 simulations had a deeper"):
        assert s in t, s


def test_pdf_never_leaks_strategy_logic():
    t = _text(build_report(_payload()))
    for leak in ("generate_signals", "secret_len", "37", "abc123def", "f00dbabe", "def "):
        assert leak not in t, leak


def test_vietnamese_text_survives():
    t = _text(build_report(_payload()))
    assert "BÁO CÁO CHIẾN LƯỢC" in t and "ĐIỂM SÁNG" in t  # headings are set in caps; diacritics must survive


def test_minimal_payload_does_not_crash():
    assert build_report({"metrics": {}})[:5] == b"%PDF-"


def test_natural_frequency_rounding_is_honest():
    from backend.app.core.report_pdf import _in100
    assert _in100(0) == "None of the" and _in100(0.4) == "Fewer than 1 in 100" and _in100(23.4) == "About 23 in 100"
    assert _in100(100) == "All of the" and _in100(99.5) == "More than 99 in 100" and _in100(99.0) == "About 99 in 100"
