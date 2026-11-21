# System audit and roadmap · 2026-11-20

## How the audit was done (reasoning-model habits applied to code)
1. **Two independent implementations, one answer.** The strongest correctness check is not reading code but making two
   engines that share nothing agree. Dev (vectorized pandas) and Test (bar-by-bar engine) now reproduce each other's
   net P&L to the cent (test_workshop.py::test_exported_code_reproduces_dev_pnl_in_test_engine, 3 strategies; on real
   ES 2010–2026: $345,855.00 vs $345,855.00 and $34,230.00 vs $34,230.00).
2. **Falsify before believing.** Every ranking is run against a null: N_eff-deflated Sharpe, PBO, SPA vs cash and vs
   buy-and-hold, and a simulation where the true answer is known (Robust Sharpe test).
3. **One source of truth.** The position rule is a single text (`workshop.POSITION_SRC`) that Dev executes and the
   export embeds, so the two apps cannot drift apart silently.
4. **Report nulls as nulls.** No variant passes on ES/NQ/GC; buy-and-hold (Sharpe 0.93) wins in-sample.

## Found and fixed this round
| Issue | Effect | Fix |
|---|---|---|
| Dev exported fractional signals in [-1, 1]; the Test engine only accepts whole entries | "Gửi sang Test" code from ewmac/rsi/high52/pairs/papers failed in Test | `export_for_test`: same signal + same sizing, whole contracts; Test settings stated in the code |
| Dev sizing (vol target, monthly rebalance, fill at close) was not what Test did with the raw signal | "export = tested code" was not true | identical P&L verified, see above |
| Bad paper id → HTTP 500 | crash | 404 |

## Knowledge exchanged between the apps
- Test → Dev: bootstrap Sharpe interval, Lo (2002) autocorrelation-adjusted Sharpe, Harvey-Liu haircut (with Dev's
  N_eff), minimum track record, CUSUM edge break → "Chi tiết" panel of each short-list candidate, with equity,
  drawdown, rolling Sharpe and yearly bars.
- Dev → Test: the exact Dev position rule as Test code; next candidates below.

## Next, by expected value
1. **Data breadth** (biggest lever): multi-year CL, ZN, 6E, ZC… daily. With 3 instruments (ES/NQ ρ≈0.9) no search can
   beat noise; the arithmetic of DSR says more independent bets beat more rules.
2. **Dev → Test:** Robust Sharpe and N_eff into Test's Optimize grid/WFM (they rank by raw metric today).
3. **Test → Dev:** CPCV (Test has `cpcv.py`) on the short list instead of a single IS/OOS split; walk-forward of the
   Discovery selection itself (re-run the search per window, measure the OOS of what it picks).
4. **Paper reader:** formula reconstruction from PDF glyph positions (pdfplumber chars) for papers with broken text
   layers; table extraction for reported results.
5. **Execution realism:** intraday blocks run on 1h/30m bars with the Test engine's intrabar fills and impact model.
