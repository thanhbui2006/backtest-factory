# Backtest Factory

A research workbench for CME futures strategies, in two parts that share one engine.

**Test** — backtest and validate a strategy written as `generate_signals(df)`:
bar-by-bar engine (next-open or on-close fills, ticks/percent/impact slippage, stops in points/ATR/%),
intrabar fill resolution from 1-minute paths, Monte Carlo (trade resampling, synthetic markets, GARCH-FHS),
grid / walk-forward / walk-forward-matrix optimization, robustness scorecard, prop-firm simulation,
portfolio combination, and a plain-language verdict.

**Dev** — develop strategies the way a systematic desk does: pre-registered hypotheses, a strategy workshop
with gated validation, automatic search over every combination of signal blocks, filters and rebalancing,
paper-to-strategy pipeline (local PDF reading, formulas and tables from character positions),
classic ML models under purged walk-forward, and data-level studies from MBO order books.

## What makes the numbers trustworthy
- **Multiple testing is always counted**: Deflated Sharpe with the effective number of trials, PBO (CSCV),
  Hansen SPA, White Reality Check, Romano-Wolf stepM, Holm / Benjamini-Hochberg / Benjamini-Yekutieli,
  Harvey-Liu haircut, minimum track record and minimum backtest length.
- **Two engines, one answer**: the Dev vectorized backtest and the Test bar-by-bar engine reproduce each
  other's net P&L to the cent (tested).
- **No look-ahead**: an automatic detector re-runs signals on truncated data; ML features are causal and
  validation is purged.
- **~1,500 automated tests**, many reproducing published numerical examples (Bailey & López de Prado,
  Ledoit-Wolf, Moskowitz-Ooi-Pedersen, Corsi HAR-RV, Hansen-Huang-Shek Realized GARCH, Cont-Kukanov-Stoikov OFI).

## Run
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python run.py            # http://localhost:8000  (TEST / DEV launcher)
.venv/bin/python -m pytest backend/tests -q
```
Market data is not included. Put 1-minute OHLCV CSV files under `data/` (see `backend/app/data/loader.py`);
the tests use small synthetic files in `backend/tests/fixtures`.

## Layout
```
backend/app/core/   engine, metrics, statistics, optimizer, Monte Carlo, Dev lab modules
backend/app/main.py FastAPI routes
backend/tests/      test suite
frontend/           Test app (index.html) and Dev lab (lab.html)
atas_orderflow/     order-flow views (footprint, profile, delta)
docs/               Dev lab guide and audit notes
```

## License
All rights reserved. Published for viewing and evaluation only; see [LICENSE](LICENSE).
