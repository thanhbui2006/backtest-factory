# Dev redesign: intraday / swing futures and prop firms (plan, 2026-11-24)

Source: "Tái thiết kế phân hệ Dev cho giao dịch Intraday/Swing Futures và Prop Firm" (user brief). This plan keeps
its goal (Dev produces discrete futures strategies scored on the same engine and prop rules as Test) and corrects
the parts the code or the maths do not support.

## What the brief gets right
- Dev blocks are weekly/monthly CTA weights; intraday needs SL/TP/trailing, session flat and intrabar risk.
- Paper code, Discovery, ML and Workshop do not feed each other.
- Percent returns on a back-adjusted series are distorted; points and USD are shift-invariant.
- Prop rules change often: they belong in dated data files, not code.
- Eval and Funded want opposite risk per trade, so one score cannot serve both.

## Corrections after checking the code and the maths
1. **No new "run_core_engine".** StrategyEngine already runs headless with the Numba fast path, tick rounding,
   points/ATR stops, cash-per-contract fees, the 1m bar magnifier, the post-stop lock and news blackout+flatten.
   Dev simply calls it. Missing pieces are small: a session flat window and fixed-USD-risk sizing.
2. **Session flat reuses the blackout mechanism.** A flat window (e.g. 16:55–18:00 New York) is a forced
   blackout with flatten: entries refused, positions closed at the first bar inside. The fast path already stops
   on blackout bars, so the brief's FF_MIN_RUN worry is handled without touching fastpath.py.
3. **Back-adjustment:** unadjusted NQ/ES front-month files exist (data/market/futures_1m_unadj). Blocks use
   points and ATR only; an invariance test (+5,000 points on OHLC changes nothing) guards it.
4. **Eval gate.** The brief asks for pass ≥ 60% within ≤ 20 days, but its own table shows ≥ 60% pass only at
   low risk taking ~30 days. Its life-cycle section is the right objective: **net EV per attempt**
   (P(pass) × expected payouts − fees). The Eval-Sprint gate scores that, not two conflicting thresholds.
5. **The brief's Monte Carlo numbers are not taken on trust.** prop_firm.py reproduces them (same assumptions)
   in a test; the design follows what our simulation shows.
6. **ML features:** VIX and an HMM state are not in OHLCV data; dropped (realized-vol regime replaces them).
   Meta-labeling runs on a few hundred to a few thousand trades: shallow models (logistic, small gradient
   boosting), purged + embargoed walk-forward, AUC with a permutation p-value; no RF/SVM on 100 weeks.
7. **Fees and prop rules** in the brief are 2026 claims I cannot verify; they go into JSON with
   `effective_date` and `source`, editable, never hard-coded.

## Phases (each ends with tests passing)
1. **Session + sizing core** – `session_calendar.py` (session_id from 18:00 NY, phase ASIA/LONDON/NY_RTH/POST,
   minutes_to_flat, roll window). Engine: `flat_window`, `order_size_type="risk_usd"`
   (contracts = floor(risk / ((stop_pts + slip_pts) × point_value + round-turn fee))).
   Tests: no intraday trade open across the cutoff; back-adjust invariance; Dev = Test parity.
2. **Intraday blocks + two-stage Discovery** – `intraday_blocks.py`: ORB, IB extension, VWAP trend, VWAP
   reversion, liquidity sweep, gap fill, vol squeeze, time-of-day, swing ATR pullback (NQ–ES divergence needs two
   files: later). Space = entry × regime gate × exit geometry. Stage 1: 5m engine runs, reject ambiguous_pnl_low
   ≤ 0 or Sharpe at 2× cost ≤ 0, robust (neighbour) Sharpe. Stage 2: shortlist with pairwise P&L corr ≤ 0.7,
   1m magnifier retention, prop simulation. Family-scoped N_eff.
3. **Prop profiles + dual gates** – `data/prop_profiles/*.json` with effective_date; Workshop gates G1–G6 in
   two modes (Eval-Sprint: net EV per attempt; Funded-Harvest: 60-day survival, magnifier retention ≥ 85%).
   Portfolio: concurrent-contract cap, no opposite positions, session-overlap ruin.
4. **Triple-barrier meta-labeling + UI** – labels from the engine's own trades; qty_mult export; lab.html as
   6 production steps + one archive drawer; one-click export to Test.

## 2026-11-25: Dev follows the 8-step process, adapted to prop accounts

| Step | Process | Dev implementation | Prop adaptation |
|---|---|---|---|
| 1 | Hypothesis with a market-structure reason | each block carries its mechanism + source; the user writes why + what would falsify it before running (saved) | intraday mechanisms only for intraday plans; swing blocks flagged as overnight |
| 2 | Split data, seal OOS | IS = start..is_end, OOS = is_end..end sealed; every opening is counted in a ledger | unadjusted contracts, NY time, per-contract fees + 1 tick slippage built in |
| 3 | Raw edge, 2–3 lines | `edge_scan`: hold one bar, no stop/target, mean move in points per time-of-day / weekday / volatility bucket; t-stat, Benjamini-Hochberg across buckets; must beat round-trip cost in points | kill before any optimisation if nothing survives |
| 4 | Parameterised rules | block params + gate + exit geometry + long/short toggle; whole contracts | $ risk per trade, flat before 16:55 ET |
| 5 | IS + plateau | stage 1: robust Sharpe (min of 2× cost and neighbour median), noise Sharpe from N_eff, 1m magnifier | no real money |
| 6 | OOS once | `oos_check`: OOS net > 0, avg trade ≥ 50% of IS and > cost, PF ≥ 1 and ≥ 80% of IS, win rate drop ≤ 10 pp; result frozen with the peek count | fail = discarded, no re-tuning |
| 7 | Uncorrelated portfolio + Monte Carlo | `portfolio_risk`: daily P&L correlation (keep < 0.3), combined book, risk-per-trade sweep through the prop simulator: Eval pass %, days, Funded 60-day survival, p95 drawdown | pick the risk that maximises pass rate with survival ≥ 85% |
| 8 | Automate + loop | export to Test (identical P&L), then back to step 1 | — |
