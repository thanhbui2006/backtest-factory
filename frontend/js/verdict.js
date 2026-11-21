// Verdict tab: renders result.verdict (backend/app/core/verdict.py). Text comes from the backend rules only.
(function () {
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const TAG = { blocker: ["CHẶN", "neg"], red: ["NGHIÊM TRỌNG", "neg"], weak: ["YẾU", "warn"], minor: ["LƯU Ý", "warn"],
                strength: ["ĐIỂM SÁNG", "pos"], info: ["THÔNG TIN", "muted"] };
  const tag = (p) => `<span class="vd-tag vd-${TAG[p][1]}">${TAG[p][0]}</span>`;
  const item = (f) => `<li class="vd-item">${tag(f.polarity)} <b>${esc(f.title)}</b>
      <div class="vd-ev">${esc(f.evidence)}</div>${f.why ? `<div class="vd-why">Vì sao quan trọng: ${esc(f.why)}</div>` : ""}
      ${f.fix ? `<div class="vd-fix">Nên làm: ${esc(f.fix)}</div>` : ""}</li>`;

  window.renderVerdict = function (v, el) {
    if (!el) return;
    if (!v) { el.innerHTML = `<p class="an-empty">Chạy backtest để xem kết luận.</p>`; return; }
    if (v.error) { el.innerHTML = `<p class="an-empty">${esc(v.error)}</p>`; return; }
    const c = v.counts;
    el.innerHTML = `
      <div class="vd-head vd-bg-${v.colour}">
        <div class="vd-label">${esc(v.label)}</div>
        <div class="vd-sentence">${esc(v.sentence)}</div>
        <div class="vd-meta">${c.blocker} chặn · ${c.red} nghiêm trọng · ${c.weak} yếu · ${c.strength} điểm sáng${
          v.capped_by ? ` · mức kết luận bị giới hạn bởi: <b>${esc((v.all.find((f) => f.id === v.capped_by) || {}).title || v.capped_by)}</b>` : ""}${
          v.mc_included ? " · đã tính Monte Carlo" : " · chưa có Monte Carlo (chạy tab Monte Carlo để bổ sung)"}</div>
      </div>
      <div class="vd-cols">
        <section><h3>Điểm sáng</h3>${v.strengths.length ? `<ul>${v.strengths.map(item).join("")}</ul>` : `<p class="an-empty">Chưa có điểm sáng đạt ngưỡng.</p>`}</section>
        <section><h3>Điểm tối</h3>${v.weaknesses.length ? `<ul>${v.weaknesses.map(item).join("")}</ul>` : `<p class="an-empty">Không phát hiện điểm yếu theo các ngưỡng hiện có.</p>`}</section>
      </div>
      ${v.fixes.length ? `<section class="vd-fixes"><h3>Nên khắc phục (theo thứ tự ưu tiên)</h3><ol>${v.fixes.map((x) => `<li><b>${esc(x.do)}</b> <span class="vd-why">— vì: ${esc(x.for)}</span></li>`).join("")}</ol></section>` : ""}
      <details class="vd-all"><summary>Toàn bộ ${v.all.length} nhận định và bằng chứng</summary><ul>${
        [...v.all].sort((a, b) => b.severity - a.severity).map(item).join("")}</ul></details>
      <p class="an-note">Kết luận tạo tự động bằng luật cố định từ các con số (cùng dữ liệu → cùng câu chữ). Cách gộp: điểm yếu nhất quyết định —
        một lỗi chặn làm kết quả không hợp lệ, một vấn đề nghiêm trọng giới hạn mức kết luận, hai vấn đề nghiêm trọng là không đạt.
        Ngưỡng có [C] là quy ước thực hành, không phải định lý; các ngưỡng còn lại suy ra từ kiểm định thống kê (Harvey &amp; Liu 2015; Harvey, Liu &amp; Zhu 2016;
        Bailey &amp; López de Prado 2012). Backtest tốt không đảm bảo lợi nhuận tương lai.</p>`;
  };

  // After a Monte Carlo run: re-judge with its numbers (same rules, more evidence)
  window.refreshVerdictWithMC = async function (inputs, mc, el) {
    if (!inputs || !mc) return;
    try {
      const r = await fetch("/api/verdict", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ inputs, montecarlo: { method: mc.method, prob_loss_pct: mc.prob_loss_pct, risk_of_ruin_pct: mc.risk_of_ruin_pct, p_value: mc.p_value,
          ml: mc.ml && !mc.ml.error ? { already_bad_share: mc.ml.already_bad_share, bad_threshold_dd: mc.ml.bad_threshold_dd,
            checkpoint_trades: mc.ml.checkpoint_trades, classifiers: (mc.ml.classifiers || []).map((c) => ({ name: c.name, auc: c.auc, auc_p_holm: c.auc_p_holm })) } : null,
          ruin_dd_pct: parseFloat((document.getElementById("mc-ruin") || {}).value) || null } }) });
      if (r.ok) { window.lastVerdict = await r.json(); window.renderVerdict(window.lastVerdict, el); }
    } catch (e) { /* keep the verdict without Monte Carlo */ }
  };
})();
