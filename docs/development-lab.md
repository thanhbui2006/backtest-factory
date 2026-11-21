# Development Lab · what exists and how to use it

Open `http://127.0.0.1:8000/` → **DEV** (`/dev`). Everything below is tested against its source paper
(`/dev` → Kiểm chứng lists each check and its test name).

## The process (rail order = desk order)
01 **Ý tưởng · Paper**: drop a PDF. "Đọc nội bộ" runs `paper_local.read` (rules, 0 tokens): idea families with the
   sentences that say so, lookbacks, reported Sharpe/t-stats, period, assets, formula lines, ideas with no block yet.
   Claude reading is optional (deeper, costs tokens). "Phát triển ý" seeds Discovery with the paper's parameters.
02 **Khám phá** (11 blocks: + ewmac, high52, rsi_rev, vol_managed, clv_flow; buy-and-hold benchmark, ρ > 0.7 = beta) (`discovery.py`, `POST /api/discovery/run`): the space (block x grid x regime filter x rebalance + pairs
   of different families, ~270-300 variants) is hashed and registered before any run; all variants run in-sample after
   costs; N_eff from the P&L correlation gives sr0 and DSR per variant; PBO over the space; Hansen SPA (best vs cash).
   Ranked by **Robust Sharpe** RS = min(Sharpe at 2x costs, median Sharpe of the variant and its one-step neighbours),
   diversified (corr <= 0.7, one per block+filter), frozen on the first run of that space. Out-of-sample only for the
   frozen list, every look counted. Verdict A (DSR >= 95%, plateau, break-even >= 2x costs, >= 60% profitable years) /
   B (watch) / C (drop). The map is drawn from that run's results.
03 **Tinh chỉnh**: "Tinh chỉnh" on a short-list row loads it into the workshop form below.
RS check (test_discovery.py, 300 simulations): picks the true edge 60.7% vs 53.7% for raw Sharpe; cost trap 0% vs 8.3%.
First real run (ES/NQ/GC 1D, IS to 2020): 0 A, 11 B; PBO 54%, SPA p 0.15, N_eff ~49 -> no variant beats the search noise yet.

## How to develop a strategy by hand (Tinh chỉnh)
1. **Giả thuyết**: mechanism, measurable prediction, what would falsify it. Locked with a timestamp on the
   first run under that strategy name (pre-registration, as desks and journals require).
2. **Dữ liệu**: instruments, timeframe (1D…15m), in-sample end date. Bars = Level-1 candles from the
   continuous back-adjusted files, so whatever passes runs on a plain L1/candle feed.
3. **Tín hiệu**: blocks (TSMOM, MA cross, Donchian breakout, z-score reversal, vol-scaled trend, bar order-flow
   proxy BVC), each with parameters and a weight; combine by weighted mean or sign vote.
4. **Vốn & thực thi**: vol target (MOP EWMA estimator) or fixed contracts; monthly/weekly/each bar; commission and
   slippage in ticks; 0.1-contract rounding (micros).
5. **Độ bền**: optional sweep of one parameter (each value is a trial).
6. **Gates**: G1 pre-registered · G2 in-sample PSR ≥ 95% · G3 PBO < 20% and stability ≥ 0.5 · G4 DSR ≥ 95% with N =
   every distinct design ever run under the name · G5 Sharpe > 0 at 2× costs · G6 out-of-sample Sharpe > 0 and
   ≥ 50% of in-sample; out-of-sample views are counted and shown.
7. **Triển khai**: the exact `generate_signals()` source that was tested; "Gửi sang Test" saves it in the Test
   app's strategy library. The engine runs that same source, so export = tested code.
Ledger: `data/workshop/<name>.json`.

## Data levels: develop high, run low
Same MBO messages → L2 (5-level OFI), L1 (best-quote OFI, aggressor tape), candles (BVC, CLV). `/dev` → Hạ cấp
dữ liệu shows how much explanatory power survives each step (H5) and whether any level predicts the next minute
beyond one tick of cost (H6). Rule of thumb from the results there: build the signal where it lives, then keep the
cheapest level that holds ≥ 90% of it; workshop blocks are all candle-level so they deploy anywhere.

## Research components (all verified)
| Area | Pieces |
|---|---|
| Signals | MOP 2012 TSMOM (+ points version for back-adjusted futures), HOP 2017 blend |
| Volatility | Corsi 2009 HAR-RV, Hansen-Huang-Shek 2012 Realized GARCH, GJR-GARCH + FHS, MOP EWMA |
| Portfolio | Markowitz/Merton frontier, tangency, long-only max Sharpe (Schaible), ERC, Ledoit-Wolf 2004 |
| Validation | PSR, DSR, MinTRL (Bailey & López de Prado), PBO/CSCV, Holm, Newey-West, cluster SE, stationary bootstrap, QLIKE + Diebold-Mariano |
| Microstructure | CKS 2014 OFI from rebuilt MBO books, Xu-Gould-Howison multi-level OFI, BVC |

## Findings so far (pre-registered, Holm-corrected)
- TSMOM core on ES/NQ/GC is real (DSR 97.7%); refinements (HAR sizing, ERC+LW, 1/3/12 blend) are noise (PBO 43.5%).
- Trend convexity (H1), tail cut from max(EWMA,HAR) sizing (H2a), Gao intraday momentum on ES/NQ 2017-26 (H3a/b): not supported.
- max(EWMA,HAR) sizing does not hurt Sharpe (H2b); CKS OFI replicates on ZN 2025 (R² 54%, λ 0.91) (H4a).
- Biggest lever left: more uncorrelated markets with multi-year history (rates, FX, energy).
