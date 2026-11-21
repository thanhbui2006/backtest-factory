"""Deterministic plain-language verdict of a backtest (Verdict tab).

Design (reports/Backtest verdict summary design.md):
- Every rule turns ONE measured number into a finding: polarity (strength / weakness / red flag / blocker), severity,
  the evidence (number + threshold), why it matters, and what to do. No free text is invented: same inputs, same words.
- Verdict = weakest link (gating), not an average: a blocker makes the test invalid, a red flag caps the verdict,
  two red flags reject it. Highly correlated metrics (the Sharpe family) cannot outvote a fatal flaw.
  Harvey & Liu (2015), Bailey & Lopez de Prado (PSR/DSR/PBO), Basel traffic light; thresholds marked [C] are
  practitioner conventions, [D] derived from a stated statistical rule.
- Uncertainty in words with the number beside it (IPCC-style fixed bands), probabilities as natural frequencies
  ("x of 100 simulations") (Gigerenzer & Edwards 2003; Spiegelhalter 2017).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

LEVELS = [  # (key, label, colour) worst -> best
    ("invalid", "Không hợp lệ", "neg"),
    ("reject", "Không đạt", "neg"),
    ("high_risk", "Rủi ro cao", "warn"),
    ("unproven", "Chưa đủ bằng chứng", "warn"),
    ("promising", "Có triển vọng", "pos"),
    ("strong", "Mạnh", "pos"),
]
SEV = {"blocker": 4, "red": 3, "weak": 2, "minor": 1, "strength": 0, "info": 0}


def likelihood_word(p: float) -> str:
    """Fixed, non-overlapping bands (IPCC AR5 style); always shown with the number."""
    if p >= 0.99:
        return "gần như chắc chắn"
    if p >= 0.90:
        return "rất có khả năng"
    if p >= 0.66:
        return "có khả năng"
    if p >= 0.33:
        return "khả năng ngang nhau"
    if p >= 0.10:
        return "ít khả năng"
    return "rất ít khả năng"


def per100(p: float) -> str:
    """Natural frequency: 0.234 -> 'khoảng 23 trên 100'."""
    k = p * 100
    return f"khoảng {k:.0f} trên 100" if k >= 1 or k == 0 else "dưới 1 trên 100"


def _g(d: Optional[Dict[str, Any]], *path, default=None):
    for p in path:
        if not isinstance(d, dict) or d.get(p) is None:
            return default
        d = d[p]
    return d


def verdict_inputs(results: Dict[str, Any]) -> Dict[str, Any]:
    """The scalar facts the verdict reads (small enough to send back with a Monte Carlo result)."""
    m, c, a = results.get("metrics", {}), results.get("confidence") or {}, results.get("analytics") or {}
    checks = {x["id"]: x for x in results.get("checks", [])}
    ts, sr = a.get("trade_stats") or {}, a.get("strategy_risk") or {}
    oos = results.get("oos")
    fail1 = next((t["p_failure"] for t in sr.get("targets", []) if t.get("target_sr") == 1.0), None)
    return {
        "failed_checks": [x["label"] for x in results.get("checks", []) if x.get("status") == "FAIL"],
        "lookahead": any(str(w).startswith("LOOKAHEAD") for w in results.get("warnings", [])),
        "ruined_at": m.get("ruined_at"), "fill_violations": m.get("fill_order_violations") or 0,
        "trades": m.get("total_trades") or 0, "net_profit": m.get("net_profit"), "return_pct": m.get("total_return_pct"),
        "cagr_pct": m.get("cagr_pct"), "max_dd_pct": m.get("max_drawdown_pct"), "profit_factor": m.get("profit_factor"),
        "psr_pct": m.get("psr_pct"), "largest_win_share": m.get("largest_win_pct_of_gross"),
        "benchmark_pct": m.get("benchmark_return_pct"),
        "sharpe": c.get("sharpe"), "sharpe_ci": c.get("sharpe_ci95"), "years": c.get("years"),
        "haircut": c.get("haircut_sharpe"), "n_trials": c.get("n_trials"), "enough_data": c.get("enough_data"),
        "mintrl_years": c.get("min_track_record_years"),
        "declining": _g(c, "trend", "declining"), "trend_slope": _g(c, "trend", "slope_per_year"),
        "oos": None if not oos else {"is_profit": _g(oos, "is", "net_profit"), "oos_profit": _g(oos, "oos", "net_profit"),
                                     "is_bars": _g(oos, "is", "bars"), "oos_bars": _g(oos, "oos", "bars"),
                                     "oos_trades": _g(oos, "oos", "total_trades")},
        "year_share": _g(checks, "concentration", "value"), "positive_years": _g(checks, "positive_years", "value"),
        "cost_per_trade": ts.get("cost_per_trade"), "gross_per_trade": ts.get("gross_per_trade"),
        "impact_share": _g(a, "impact", "share_of_gross"),
        "win_ci_lo": (_g(a, "win_ci", "wilson") or [None])[0], "breakeven_hit": sr.get("breakeven_hit_rate"),
        "hit_rate": sr.get("hit_rate"), "p_fail_sr1": fail1,
        "basel_zone": _g(a, "basel", "zone"), "basel_count": _g(a, "basel", "current"),
        "beta": _g(a, "regression", "beta"), "beta_t": _g(a, "regression", "beta_t"),
        "alpha_t": _g(a, "regression", "alpha_t"), "alpha_ann": _g(a, "regression", "alpha_ann"),
        "turb_sharpe": _g(a, "hmm_conditional", "Turbulent", "sharpe"), "calm_sharpe": _g(a, "hmm_conditional", "Calm", "sharpe"),
        "turb_days": _g(a, "hmm_conditional", "Turbulent", "days"),
        "kelly_f": _g(a, "kelly", "f"), "lb_p": _g(a, "serial", "returns", "p"),
        "mdd_pctile": _g(a, "drawdown_metrics", "mdd_percentile"),
        "ml_timing_gamma": _g(a, "ml", "attribution", "timing_gamma"), "ml_timing_t": _g(a, "ml", "attribution", "timing_t"),
        "ml_regime_flips": sum(1 for g in (_g(a, "ml", "regimes") or []) if g.get("test_days", 0) >= 30
                               and g.get("train_sharpe") is not None and g.get("test_sharpe") is not None
                               and (g["train_sharpe"] > 0) != (g["test_sharpe"] > 0)) if _g(a, "ml", "regimes") else None,
        "ml_day_signal": (any(c.get("auc_p_holm", 1) < 0.05 for c in _g(a, "ml", "classifiers"))
                          if _g(a, "ml", "classifiers") else None),
    }


def _f(fid, pol, title, evidence, why="", fix="", family="", source=""):
    return {"id": fid, "polarity": pol, "severity": SEV[pol], "title": title, "evidence": evidence,
            "why": why, "fix": fix, "family": family, "source": source}


def _money(v):
    return "–" if v is None else f"{'-' if v < 0 else ''}${abs(v):,.0f}"


def findings(x: Dict[str, Any], mc: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    add = out.append

    failed = x.get("failed_checks") or []
    if failed:  # a verdict can never read "strong" while a pass/fail check on the same run says fail
        add(_f("checks_failed", "weak", f"Trượt {len(failed)} kiểm định", "Trượt: " + "; ".join(failed) + ".",
               "Phán quyết và các trạm kiểm định phải nói cùng một điều.", "Xem cột Trạm kiểm định và xử lý từng mục trượt.",
               "checks", "derived"))

    # ---- 1. data / execution validity: any of these makes every other number meaningless
    if x.get("lookahead"):
        add(_f("lookahead", "blocker", "Code nhìn trước tương lai (lookahead)",
               "Kiểm tra lookahead phát hiện tín hiệu dùng dữ liệu chưa có tại thời điểm vào lệnh.",
               "Kết quả không thể tái tạo khi giao dịch thật.", "Sửa code để chỉ dùng dữ liệu đến nến hiện tại (shift tín hiệu 1 nến).",
               "validity"))
    if x.get("ruined_at"):
        add(_f("ruin", "blocker", "Tài khoản cháy trong backtest", f"Equity ≤ 0 vào {x['ruined_at']}.",
               "Sau thời điểm cháy, các chỉ số còn lại không còn ý nghĩa.", "Giảm khối lượng mỗi lệnh hoặc tăng vốn.", "validity"))
    if x.get("fill_violations"):
        add(_f("fills", "blocker", "Lệnh khớp không thể xảy ra",
               f"{x['fill_violations']} nến có thứ tự khớp lệnh trái với đường giá 1 phút.",
               "Lợi nhuận trên các lệnh đó là ảo.", "Sửa thứ tự fill() hoặc bật Bar magnifier.", "validity"))

    n = x.get("trades") or 0
    # ---- 2. is there an edge at all, and is it bigger than luck?
    if x.get("net_profit") is not None and x["net_profit"] <= 0:
        add(_f("loss", "red", "Chiến lược lỗ", f"Lãi ròng {_money(x['net_profit'])} sau phí.",
               "Không có lợi thế để đánh giá thêm.", "Xem lại logic vào lệnh; kiểm tra phí có ăn hết lợi nhuận gộp không.", "edge"))
    if n < 30:
        add(_f("few_trades", "red", "Quá ít lệnh để kết luận", f"{n} lệnh (< 30). [C]",
               "Với ít lệnh, một vài lệnh may mắn quyết định toàn bộ kết quả.", "Test trên giai đoạn dài hơn hoặc nhiều thị trường hơn.",
               "edge", "convention"))
    elif n < 100:
        add(_f("some_trades", "minor", "Số lệnh còn ít", f"{n} lệnh (30–99). [C]",
               "Sai số của tỉ lệ thắng và lãi trung bình còn rộng.", "Mở rộng dữ liệu để có ≥ 100 lệnh.", "edge", "convention"))
    else:
        add(_f("many_trades", "strength", "Đủ nhiều lệnh", f"{n} lệnh (≥ 100).", "Thống kê theo lệnh đáng tin hơn.", family="edge"))

    sr, yrs = x.get("sharpe"), x.get("years")
    if sr is not None and yrs:
        t = sr * math.sqrt(yrs)  # t-stat of the mean daily return = annual SR * sqrt(years)
        if sr > 0 and t >= 3:
            add(_f("tstat", "strength", "Lợi thế vượt chuẩn khắt khe", f"t ≈ {t:.1f} (Sharpe {sr:.2f} × √{yrs:.1f} năm) ≥ 3.",
                   "Vượt ngưỡng t > 3 của Harvey, Liu & Zhu (2016) cho phát hiện mới.", family="edge", source="derived"))
        elif sr > 0 and t >= 2:
            add(_f("tstat", "minor", "Lợi thế chỉ đạt chuẩn thông thường", f"t ≈ {t:.1f} (2 ≤ t < 3).",
                   "Đủ cho một thử nghiệm duy nhất, chưa đủ nếu đã thử nhiều cấu hình (Harvey, Liu & Zhu 2016 đề xuất t > 3).",
                   "Thêm dữ liệu hoặc giảm số lần tối ưu.", "edge", "derived"))
        elif sr > 0:
            add(_f("tstat", "weak", "Lợi thế chưa phân biệt được với may mắn", f"t ≈ {t:.1f} < 2.",
                   "Một chiến lược không có lợi thế cũng dễ cho kết quả này.", "Cần thêm năm dữ liệu; MinTRL bên dưới cho biết bao nhiêu.",
                   "edge", "derived"))
    ci = x.get("sharpe_ci")
    if ci and ci[0] is not None:
        if ci[0] > 0:
            add(_f("sharpe_ci", "strength", "Sharpe dương kể cả ở cận dưới", f"Khoảng 95%: {ci[0]:.2f} … {ci[1]:.2f}.",
                   "Bootstrap giữ đuôi dày và tự tương quan.", family="edge", source="derived"))
        elif sr is not None and sr > 0:
            add(_f("sharpe_ci", "weak", "Khoảng tin cậy của Sharpe chứa 0", f"Khoảng 95%: {ci[0]:.2f} … {ci[1]:.2f}.",
                   "Không loại trừ được khả năng Sharpe thật bằng 0.", "Thêm dữ liệu.", "edge", "derived"))
    psr = x.get("psr_pct")
    if psr is not None and sr is not None and sr > 0:
        p = psr / 100
        pol = "strength" if p >= 0.95 else "minor" if p >= 0.80 else "weak"
        add(_f("psr", pol, f"Xác suất Sharpe thật > 0 là {psr:.0f}% ({likelihood_word(p)})", f"PSR = {psr:.1f}% (ngưỡng 95%).",
               "Bailey & López de Prado (2012): đã tính độ lệch và đuôi dày của lợi nhuận.",
               "" if pol == "strength" else "Thêm dữ liệu cho tới khi PSR ≥ 95%.", "edge", "derived"))
    hc, nt = x.get("haircut"), x.get("n_trials")
    if hc is not None and sr and sr > 0 and nt and nt > 1:
        if hc <= 0:
            add(_f("haircut", "red", "Hết lợi thế sau khi trừ may mắn của việc thử nhiều lần",
                   f"Sharpe {sr:.2f} → 0 sau hiệu chỉnh cho ≈{nt:.0f} lần thử độc lập.",
                   "Harvey & Liu (2015): kết quả tốt nhất trong nhiều lần thử thường chỉ là may mắn.",
                   "Ngừng tối ưu thêm; kiểm tra trên dữ liệu mới chưa từng dùng.", "overfit", "derived"))
        elif hc < 0.5 * sr:
            add(_f("haircut", "weak", "Hơn một nửa Sharpe có thể là may mắn", f"Sharpe {sr:.2f} → {hc:.2f} sau ≈{nt:.0f} lần thử.",
                   "Harvey & Liu (2015), hiệu chỉnh Bonferroni (khắt khe nhất).", "Giảm số cấu hình thử; dùng walk-forward.",
                   "overfit", "derived"))
    if x.get("enough_data") is False and x.get("mintrl_years"):
        add(_f("mintrl", "weak", "Lịch sử chưa đủ dài", f"Cần ≈ {x['mintrl_years']:.1f} năm, đang có {'?' if yrs is None else f'{yrs:.1f}'} năm.",
               "MinTRL (Bailey & López de Prado 2012) để PSR đạt 95%.", "Test trên dữ liệu dài hơn.", "edge", "derived"))

    # ---- 3. stability / overfitting
    o = x.get("oos")
    if o and o.get("is_bars") and o.get("oos_bars"):
        ipb, opb = (o["is_profit"] or 0) / o["is_bars"], (o["oos_profit"] or 0) / o["oos_bars"]
        if ipb > 0 and opb <= 0:
            add(_f("oos", "red", "Lỗ ở giai đoạn kiểm tra (out-of-sample)",
                   f"In-sample {_money(o['is_profit'])}, out-of-sample {_money(o['oos_profit'])}.",
                   "Dấu hiệu điển hình của overfit: hoạt động trên dữ liệu đã thấy, thất bại trên dữ liệu mới.",
                   "Đơn giản hoá luật, giảm tham số, kiểm tra walk-forward.", "overfit"))
        elif ipb > 0:
            eff = opb / ipb
            pol = "strength" if eff >= 0.6 else "minor" if eff >= 0.5 else "weak"
            add(_f("oos", pol, f"Out-of-sample giữ {eff * 100:.0f}% hiệu suất in-sample",
                   f"Lãi mỗi nến OOS / IS = {eff:.2f} (ngưỡng 0.5–0.6 theo Pardo). [C]",
                   "Hiệu suất giảm mạnh ngoài mẫu gợi ý một phần kết quả là overfit.",
                   "" if pol == "strength" else "Giảm số tham số tối ưu; ưu tiên vùng tham số ổn định (plateau).", "overfit", "convention"))
    if x.get("declining"):
        add(_f("decline", "weak", "Lợi thế đang giảm dần theo thời gian",
               f"Sharpe giảm ≈ {abs(x.get('trend_slope') or 0):.2f}/năm (Newey-West t < −1.96).",
               "Thị trường có thể đã thích nghi với tín hiệu này.", "So sánh các năm gần nhất; cân nhắc giảm vốn phân bổ.", "overfit", "derived"))
    ys = x.get("year_share")
    if ys is not None and ys > 50 and (yrs or 0) >= 2:
        add(_f("year_conc", "weak", "Lợi nhuận dồn vào một năm", f"Năm tốt nhất chiếm {ys:.0f}% tổng lãi (> 50%). [C]",
               "Kết quả phụ thuộc vào một giai đoạn có thể không lặp lại.", "Kiểm tra năm đó có sự kiện bất thường không.", "concentration",
               "convention"))
    pyrs = x.get("positive_years")
    if pyrs is not None and (yrs or 0) >= 3:  # a share of 1-2 calendar years says nothing
        if pyrs < 60:
            add(_f("pos_years", "weak", "Ít năm có lãi", f"{pyrs:.0f}% số năm có lãi (< 60%). [C]", "Lợi nhuận không đều qua các năm.",
                   "Xem các năm lỗ trùng với chế độ thị trường nào.", "concentration", "convention"))
        elif pyrs >= 80:
            add(_f("pos_years", "strength", "Có lãi đều qua các năm", f"{pyrs:.0f}% số năm có lãi.", "Ít phụ thuộc vào một giai đoạn.",
                   family="concentration"))
    lw = x.get("largest_win_share")
    if lw is not None and lw > 30:
        add(_f("top_trade", "weak", "Phụ thuộc vào một lệnh thắng lớn", f"Lệnh thắng lớn nhất = {lw:.0f}% tổng lãi gộp (> 30%). [C]",
               "Bỏ lệnh đó đi, kết quả có thể đổi hẳn.", "Kiểm tra kết quả khi loại lệnh lớn nhất.", "concentration", "convention"))

    # ---- 4. risk
    dd, cagr = x.get("max_dd_pct"), x.get("cagr_pct")
    if dd is not None:
        if dd > 50:
            add(_f("dd", "red", "Sụt giảm vốn quá sâu", f"Max drawdown {dd:.1f}% (> 50%). [C]",
                   "Cần lãi +100% chỉ để hoà vốn sau mức sụt 50%; rất khó chịu đựng khi giao dịch thật.", "Giảm khối lượng hoặc thêm cắt lỗ.",
                   "risk", "convention"))
        elif dd > 30:
            add(_f("dd", "weak", "Sụt giảm vốn lớn", f"Max drawdown {dd:.1f}% (> 30%). [C]", "Vượt mức chịu đựng của đa số nhà đầu tư/quỹ.",
                   "Giảm khối lượng.", "risk", "convention"))
        if cagr is not None and dd > 0 and (yrs or 0) >= 1:  # CAGR annualised from months is extrapolation
            cal = cagr / dd
            if cal >= 1:
                add(_f("calmar", "strength", "Lợi nhuận/năm lớn hơn mức sụt tối đa", f"Calmar = {cal:.2f} (CAGR {cagr:.1f}% / DD {dd:.1f}%).",
                       "Phần thưởng tương xứng với rủi ro sụt giảm.", family="risk"))
            elif 0 < cal < 0.5:
                add(_f("calmar", "weak", "Lợi nhuận nhỏ so với mức sụt giảm", f"Calmar = {cal:.2f} (< 0.5). [C]",
                       "Phải chịu sụt sâu cho một mức lãi khiêm tốn.", "Cải thiện thoát lệnh hoặc giảm rủi ro mỗi lệnh.", "risk", "convention"))
    if x.get("basel_zone") == "red":
        add(_f("basel", "weak", "Thua lỗ cực đoan xảy ra thường hơn dự báo",
               f"{x.get('basel_count')} lần vượt VaR 99% trong 250 ngày (vùng đỏ Basel ≥ 10, kỳ vọng 2.5).",
               "Rủi ro đuôi bị đánh giá thấp.", "Dùng VaR theo phân phối đuôi dày (Student-t/EVT) khi đặt khối lượng.", "risk", "derived"))
    kf = x.get("kelly_f")
    if kf is not None and kf > 0:
        if kf < 0.5:
            add(_f("kelly", "red", "Khối lượng hiện tại lớn hơn gấp đôi mức Kelly", f"Kelly f* = {kf:.2f}× khối lượng hiện tại.",
                   "Vượt 2× Kelly thì tăng trưởng dài hạn kỳ vọng âm dù lệnh có lợi thế (Thorp 2006).",
                   f"Giảm khối lượng xuống ≤ {kf / 2:.2f}× (half Kelly).", "risk", "derived"))
        elif kf < 1:
            add(_f("kelly", "weak", "Khối lượng hiện tại vượt mức Kelly", f"Kelly f* = {kf:.2f}× khối lượng hiện tại.",
                   "Tăng rủi ro mà không tăng lợi nhuận kỳ vọng dài hạn.", f"Giảm về ≈ {kf / 2:.2f}× (half Kelly).", "risk", "derived"))
    ts, tc, td = x.get("turb_sharpe"), x.get("calm_sharpe"), x.get("turb_days")
    if ts is not None and tc is not None and td and td >= 20 and tc > 0 and ts < 0:
        add(_f("regime", "weak", "Chỉ hiệu quả khi thị trường êm", f"Sharpe giai đoạn êm {tc:.2f}, giai đoạn biến động {ts:.2f} ({td} ngày).",
               "Dễ thua lỗ đúng lúc thị trường căng thẳng.", "Thêm bộ lọc biến động hoặc giảm khối lượng khi biến động cao.", "risk", "derived"))

    # ---- 5. implementability
    g, c = x.get("gross_per_trade"), x.get("cost_per_trade")
    if g is not None and c and c > 0 and g > 0:
        k = g / c
        if k < 1.25:
            add(_f("costs", "red", "Phí gần như ăn hết lợi nhuận", f"Lãi gộp/lệnh {_money(g)} chỉ gấp {k:.2f}× phí/lệnh {_money(c)}.",
                   "Chỉ cần phí hoặc trượt giá tăng 25% là chiến lược lỗ.", "Giảm tần suất giao dịch hoặc chọn thị trường phí thấp.", "costs", "derived"))
        elif k < 2:
            add(_f("costs", "weak", "Nhạy cảm với phí", f"Lãi gộp/lệnh gấp {k:.2f}× phí/lệnh (< 2×). [C]",
                   "Phí thật cao gấp đôi giả định là hết lãi.", "Kiểm tra lại phí và trượt giá thực tế.", "costs", "convention"))
        elif k >= 3:
            add(_f("costs", "strength", "Chịu được phí cao hơn", f"Lãi gộp/lệnh gấp {k:.1f}× phí/lệnh.", "Có biên an toàn trước chi phí giao dịch.",
                   family="costs"))
    imp = x.get("impact_share")
    if imp is not None and imp > 0.5:
        add(_f("impact", "weak", "Tác động thị trường ước tính lớn", f"Ước tính √-law ≈ {imp * 100:.0f}% lãi trước phí (Y=1).",
               "Khối lượng lớn so với thanh khoản sẽ làm giá xấu đi khi vào/ra lệnh.", "Bật impact slippage trong Properties hoặc giảm khối lượng.",
               "costs", "derived"))
    lo, be = x.get("win_ci_lo"), x.get("breakeven_hit")
    if lo is not None and be is not None and x.get("hit_rate") is not None:
        if lo > be:
            add(_f("hit", "strength", "Tỉ lệ thắng chắc chắn vượt mức hoà vốn",
                   f"Cận dưới 95% {lo * 100:.1f}% > hoà vốn {be * 100:.1f}% (với lãi/lỗ trung bình hiện tại).", "", family="edge", source="derived"))
        elif x["hit_rate"] > be:
            add(_f("hit", "minor", "Tỉ lệ thắng chưa chắc vượt mức hoà vốn",
                   f"Tỉ lệ thắng {x['hit_rate'] * 100:.1f}%, cận dưới 95% {lo * 100:.1f}% ≤ hoà vốn {be * 100:.1f}%.",
                   "Một chuỗi thua bình thường có thể kéo về hoà vốn.", "Thêm lệnh để thu hẹp khoảng tin cậy.", "edge", "derived"))
    pf1 = x.get("p_fail_sr1")
    if pf1 is not None and pf1 > 0.05 and x.get("hit_rate") is not None:
        add(_f("afml", "minor", "Mục tiêu Sharpe 1 còn mong manh",
               f"Xác suất tỉ lệ thắng thật thấp hơn mức cần cho Sharpe 1: {pf1 * 100:.0f}% (> 5%, López de Prado 2018).",
               "Tỉ lệ thắng chỉ cần thấp hơn một chút là không đạt mục tiêu.", "", "edge", "derived"))
    beta, at = x.get("beta"), x.get("alpha_t")
    if beta is not None and at is not None and beta > 0.8 and at < 2 and (x.get("beta_t") or 0) > 2:
        add(_f("beta", "weak", "Lợi nhuận chủ yếu đến từ việc thị trường đi lên",
               f"Beta {beta:.2f} so với mua & giữ; alpha t = {at:.2f} (< 2).",
               "Phần lớn kết quả giống việc nắm giữ tài sản, không phải kỹ năng chọn thời điểm.",
               "So sánh với mua & giữ cùng mức rủi ro; thêm điều kiện thoát lệnh khi thị trường giảm.", "edge", "derived"))
    elif at is not None and at >= 2:
        add(_f("alpha", "strength", "Có alpha có ý nghĩa thống kê so với mua & giữ", f"Alpha t = {at:.2f} (Newey-West).", "", family="edge",
               source="derived"))
    if x.get("lb_p") is not None and x["lb_p"] < 0.05:
        add(_f("autocorr", "info", "Lợi nhuận ngày có tự tương quan", f"Ljung-Box p = {x['lb_p']:.3f}.",
               "Sharpe nhân √T có thể lệch; khoảng tin cậy bootstrap đã tính tới điều này.", "", "edge", "derived"))

    # ---- 5b. machine-learning diagnostics (core/analytics_ml.py)
    tg, tt = x.get("ml_timing_gamma"), x.get("ml_timing_t")
    if tt is not None and tt <= -2:
        add(_f("ml_timing", "weak", "Hành vi như bán quyền chọn (market timing âm)",
               f"Treynor-Mazuy γ = {tg:.2f}, t = {tt:.2f}.",
               "Chiến lược thiệt khi thị trường biến động mạnh theo cả hai chiều: lãi đều lúc yên, lỗ nặng lúc sốc.",
               "Thêm giới hạn rủi ro khi vol tăng hoặc giảm size trong giai đoạn biến động.", "risk", "derived"))
    elif tt is not None and tt >= 2:
        add(_f("ml_timing", "strength", "Hành vi như mua quyền chọn (market timing dương)",
               f"Treynor-Mazuy γ = {tg:.2f}, t = {tt:.2f}.", "Lãi nhiều hơn khi thị trường biến động mạnh: bảo vệ danh mục lúc sốc.",
               family="risk", source="derived"))
    if x.get("ml_regime_flips"):
        add(_f("ml_regimes", "info", "Hiệu quả theo chế độ thị trường không ổn định",
               f"{x['ml_regime_flips']} chế độ (k-means) có Sharpe đổi dấu giữa 70% đầu và 30% cuối.",
               "Một quy tắc bật/tắt theo chế độ học từ quá khứ sẽ không còn đúng.", "", "edge", "derived"))
    if x.get("ml_day_signal"):
        add(_f("ml_signal", "info", "Thị trường hôm trước báo trước được ngày lãi",
               "Ít nhất một bộ phân loại có AUC vượt ngẫu nhiên sau Holm (ngày có vị thế, 30% cuối).",
               "Có thể thêm bộ lọc theo trạng thái thị trường; phải kiểm ngoài mẫu trước.", "", "edge", "derived"))

    # ---- 6. Monte Carlo (only when the user ran it)
    if mc:
        pl, rr, pv = mc.get("prob_loss_pct"), mc.get("risk_of_ruin_pct"), mc.get("p_value")
        lim = mc.get("ruin_dd_pct")
        where = f"mức sụt {lim:g}% (ngưỡng “cháy” bạn đặt)" if lim else "ngưỡng cháy"
        method = mc.get("method") or ""
        synthetic = pv is not None or method in ("random_walk", "normal_random_walk", "brownian", "gbm", "block_bootstrap")
        if rr is not None and rr > 5:
            add(_f("mc_ruin", "red", "Rủi ro cháy tài khoản đáng kể", f"{per100(rr / 100)} lần mô phỏng chạm {where}. [C: > 5 trên 100]",
                   "Trên thị trường giả lập cùng độ biến động, chiến lược thường sụt tới ngưỡng này." if synthetic else
                   "Thứ tự lệnh khác đi một chút cũng có thể dẫn tới cháy.", "Giảm khối lượng.", "risk", "convention"))
        # P(loss) is evidence only when trades are resampled WITH replacement. A shuffle keeps the same trades, so
        # every run ends at the same total (0% or 100% by construction); on synthetic markets it describes the
        # market model, not this strategy's real trades (the p-value below is the test there).
        if pl is not None and method == "trade_bootstrap":
            if pl > 20:
                add(_f("mc_loss", "weak", "Thường kết thúc lỗ khi lấy mẫu lại các lệnh",
                       f"{per100(pl / 100)} lần mô phỏng kết thúc lỗ.", "Lãi hiện tại phụ thuộc vào một số ít lệnh; bộ lệnh khác đi là lỗ.",
                       "Thêm dữ liệu / thêm lệnh.", "risk", "convention"))
            elif pl < 5:
                add(_f("mc_loss", "strength", "Hầu như luôn có lãi khi lấy mẫu lại các lệnh", f"Chỉ {per100(pl / 100)} lần mô phỏng kết thúc lỗ.",
                       "", family="risk"))
        ml = mc.get("ml") or {}
        ab = ml.get("already_bad_share")
        if ab is not None and ab > 0.10:
            add(_f("mc_early_dd", "weak", "Nhiều kịch bản sụt rất sâu ngay từ sớm",
                   f"{per100(ab)} lần mô phỏng đã sụt quá {ml.get('bad_threshold_dd', 0):.0f}% chỉ sau {ml.get('checkpoint_trades')} lệnh đầu.",
                   "Giai đoạn đầu chạy thật có thể đã chạm mức sụt tệ nhất.", "Giảm size lúc bắt đầu, tăng dần khi đã có lãi.", "risk", "derived"))
        good = [c for c in ml.get("classifiers") or [] if c.get("auc_p_holm", 1) < 0.05 and c.get("auc", 0) >= 0.7]
        if good:
            b = max(good, key=lambda c: c["auc"])
            add(_f("mc_warning", "info", "Có luật cảnh báo sớm dùng được khi chạy thật",
                   f"{b['name']} nhận ra kịch bản xấu sau {ml.get('checkpoint_trades')} lệnh với AUC {b['auc']:.2f}.",
                   "Xem luật dừng giao dịch ở tab Monte Carlo và đặt nó làm ngưỡng theo dõi.", "", "risk", "derived"))
        if pv is not None and pv > 0.05:
            add(_f("mc_p", "weak", "Kết quả không vượt trội so với thị trường ngẫu nhiên", f"p = {pv:.3f} (> 0.05).",
                   "Trên thị trường giả lập không có cấu trúc, chiến lược vẫn thường đạt Sharpe tương đương.", "Xem lại logic tín hiệu.",
                   "edge", "derived"))
    return out


def verdict(x: Dict[str, Any], mc: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    fs = findings(x, mc)
    blockers = [f for f in fs if f["polarity"] == "blocker"]
    reds = [f for f in fs if f["polarity"] == "red"]
    weaks = [f for f in fs if f["polarity"] == "weak"]
    strengths = [f for f in fs if f["polarity"] == "strength"]
    edge_ok = any(f["id"] in ("tstat", "psr") and f["polarity"] == "strength" for f in fs)
    if blockers:
        key, capped = "invalid", blockers[0]["id"]
    elif len(reds) >= 2:
        key, capped = "reject", reds[0]["id"]
    elif reds:
        key, capped = "high_risk", reds[0]["id"]
    elif not edge_ok or len(weaks) >= 3:
        key, capped = "unproven", (weaks[0]["id"] if weaks else "edge")
    elif weaks:
        key, capped = "promising", weaks[0]["id"]
    else:
        key, capped = "strong", None
    label, colour = next((lab, col) for k, lab, col in LEVELS if k == key)
    bad = sorted([f for f in fs if f["polarity"] in ("blocker", "red", "weak", "minor")], key=lambda f: -f["severity"])
    good = strengths
    head = {
        "invalid": "Kết quả không dùng được: {t}.",
        "reject": "Không nên giao dịch: có {n} vấn đề nghiêm trọng, nặng nhất là “{t}”.",
        "high_risk": "Có lợi thế nhưng rủi ro cao: “{t}”." if edge_ok else "Rủi ro cao và chưa chứng minh được lợi thế: “{t}”.",
        "unproven": "Chưa đủ bằng chứng để tin lợi thế này là thật.",
        "promising": "Có triển vọng, cần xử lý: “{t}”.",
        "strong": "Lợi thế mạnh và ổn định trên các kiểm tra hiện có.",
    }[key]
    worst = bad[0]["title"] if bad else ""
    sentence = head.format(t=worst[:1].lower() + worst[1:] if key == "invalid" else worst, n=len(reds))
    fixes = [{"for": f["title"], "do": f["fix"]} for f in bad if f["fix"]]
    return {"level": key, "label": label, "colour": colour, "sentence": sentence, "capped_by": capped,
            "strengths": good[:3], "weaknesses": bad[:3], "fixes": fixes[:5], "all": fs,
            "counts": {"blocker": len(blockers), "red": len(reds), "weak": len(weaks), "strength": len(strengths)},
            "mc_included": bool(mc)}
