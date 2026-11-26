// Dev step 02-03: two-stage intraday discovery + meta-label, on the Test engine. Uses helpers from lab.js ($, esc, fmt, getJSON, tone).
(function () {
  const BLOCK = { orb: "Phá biên mở cửa (ORB / IB)", vwap_trend: "Theo dốc VWAP phiên", vwap_revert: "Hồi về VWAP", sweep: "Quét đỉnh/đáy phiên trước rồi đảo",
    gap_fill: "Lấp gap mở cửa", squeeze: "Nén rồi nở biến động", last_half_hour: "30 phút cuối (Gao et al. 2018)", swing_pullback: "Swing: hồi về EMA (giữ qua đêm)" };
  const GATE = { none: "mọi lúc", rth: "chỉ vào lệnh trong RTH", high_vol: "vol cao", low_vol: "vol thấp" };
  $("#id-blocks").innerHTML = Object.entries(BLOCK).map(([k, v]) => `<label><input type="checkbox" value="${k}" checked> ${esc(v)}</label>`).join("");
  getJSON("/api/propfirm/plans").then(({ plans }) => {
    $("#id-plan").innerHTML = plans.map((p) => `<option value="${esc(p.id)}" ${p.id === "topstep_50k" ? "selected" : ""}>${esc(p.name)}</option>`).join("");
  }).catch(() => {});
  let req = null, last = null;
  const body = () => ({ timeframe: $("#id-tf").value, symbol: $("#id-sym").value, start: $("#id-start").value, is_end: $("#id-isend").value,
    risk_usd: +$("#id-risk").value, funded_risk_usd: +$("#id-frisk").value, eval_plan: $("#id-plan").value || "topstep_50k",
    blocks: [...document.querySelectorAll("#id-blocks input:checked")].map((i) => i.value),
    hypothesis: $("#id-hypo").value, oos_end: $("#id-oosend").value || null });
  const mark = (n, ok) => { const li = document.querySelector(`#id-steps li[data-s="${n}"]`); if (li) li.className = ok ? "done" : "fail"; };
  const DIM = { hour: "Giờ (NY)", weekday: "Thứ", vol: "Biến động nến trước" };
  const WD = ["T2", "T3", "T4", "T5", "T6", "T7", "CN"];
  $("#id-edge").onclick = async () => {
    const el = $("#id-edge-out");
    el.innerHTML = `<div class="card"><p class="empty">Đo lợi thế thô: mua ở giá mở nến, đóng ở giá đóng nến, không stop/target…</p></div>`;
    try {
      const e = await post("/api/intraday/edge", body());
      mark(3, e.verdict === "edge");
      const cell = (r) => `<td class="n ${r.significant ? (r.mean_pts > 0 ? "pos" : "neg") : ""}" title="n ${r.n} · t ${r.t} · p ${r.p.toExponential(1)}">${fmt(r.mean_pts, 3)}${r.significant ? (r.beats_cost ? "**" : "*") : ""}</td>`;
      el.innerHTML = `<div class="card"><div class="card-head"><h3>Bước 3 · Lợi thế thô (trong mẫu)</h3><span>điểm trung bình mỗi nến · * có ý nghĩa sau Benjamini-Hochberg (${e.tests} phép thử) · ** còn vượt phí khứ hồi ${fmt(e.cost_pts, 2)} điểm</span></div>
        ${Object.entries(e.by).map(([d, rows]) => `<div class="tscroll"><table class="t"><thead><tr><th>${DIM[d]}</th>${rows.map((r) => `<th class="n">${d === "weekday" ? WD[r.bucket] : esc(r.bucket)}</th>`).join("")}</tr></thead><tbody><tr><td>điểm/nến</td>${rows.map(cell).join("")}</tr></tbody></table></div>`).join("")}
        <div class="finding"><b>Kết luận</b><ol><li>${e.verdict === "edge" ? `${e.hits.length} vùng có lợi thế thô vượt phí: ${e.hits.map((h) => `${DIM[h.dim]} ${h.dim === "weekday" ? WD[h.bucket] : h.bucket} (${fmt(h.mean_pts, 2)} điểm)`).join(", ")}. Đi tiếp bước 4.` : "Không vùng nào vừa có ý nghĩa thống kê vừa vượt phí. Theo quy trình: loại giả thuyết này hoặc đổi khung nến, không tối ưu tiếp."}</li></ol></div></div>`;
    } catch (err) { el.innerHTML = `<div class="card"><p class="neg">${esc(err.message)}</p></div>`; }
  };
  const post = (url, b) => getJSON(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) });

  $("#id-form").onsubmit = async (e) => {
    e.preventDefault();
    req = body();
    if (!req.blocks.length) return;
    if (req.hypothesis.trim().length < 20) { mark(1, false); $("#id-hypo").focus(); return; }
    mark(1, true); mark(2, true);
    try {
      const { job_id } = await post("/api/intraday/run", req);
      poll(job_id);
    } catch (err) { $("#id-out").innerHTML = `<div class="card"><p class="neg">${esc(err.message)}</p></div>`; }
  };
  async function poll(id) {
    const j = await getJSON(`/api/intraday/job/${id}`).catch((e) => ({ status: "error", error: e.message }));
    if (j.status === "running") {
      const p = j.total ? Math.round((j.done / j.total) * 100) : 0;
      $("#id-out").innerHTML = `<div class="card"><p>Tầng ${esc(j.stage)} · ${j.done}/${j.total || "…"} · ${Math.round((Date.now() / 1000) - j.started)} giây</p><div class="progress"><i style="width:${p}%"></i></div></div>`;
      return setTimeout(() => poll(id), 1500);
    }
    if (j.status === "error") { $("#id-out").innerHTML = `<div class="card"><p class="neg">${esc(j.error)}</p></div>`; return; }
    last = j.result; render(last); mark(4, true);
    mark(5, last.rows.some((r) => !r.rejected.length && r.beats_noise));
  }
  const ok = (g) => g.every((x) => x.pass);
  function render(d) {
    const s2 = d.stage2 || [];
    const evalOk = s2.filter((r) => ok(r.gates_eval)).length, fundOk = s2.filter((r) => ok(r.gates_funded)).length;
    const fam = Object.entries(d.families).map(([f, v]) => `${esc(f)} ${v.variants} → N_eff ${fmt(v.n_eff, 1)}`).join(" · ");
    const rej = d.rows.filter((r) => r.rejected.length);
    const reasons = {};
    rej.forEach((r) => r.rejected.forEach((w) => (reasons[w] = (reasons[w] || 0) + 1)));
    $("#id-out").innerHTML = `
      <div class="kpis">${[["Biến thể", d.candidates, `trong mẫu ${d.is[0]} → ${d.is[1]}`, ""], ["Qua tầng 1", d.survivors, "đủ lệnh, không nhờ nến mơ hồ, lãi ở phí ×2", d.survivors ? "pos" : "neg"],
        ["Danh sách ngắn", s2.length, "tương quan P&L ngày ≤ 0.7", ""], ["Đạt Eval", evalOk, "giữ ≥ 75% trên 1m, đậu ≥ 50%", evalOk ? "pos" : "neg"], ["Đạt Funded", fundOk, "giữ ≥ 85% trên 1m, sống 60 ngày ≥ 85%", fundOk ? "pos" : "neg"]]
        .map(([a, b, c, t]) => `<div class="kpi"><span>${a}</span><b class="${t}">${b}</b><small>${esc(c)}</small></div>`).join("")}</div>
      <div class="finding"><b>Kết luận</b><ol>
        <li>${d.survivors ? `${d.survivors}/${d.candidates} biến thể qua tầng 1.` : `Không biến thể nào qua tầng 1 trên dữ liệu này. Đây là kết quả thật: sau phí ×2 và giả định bất lợi trong nến, không khối nào còn lãi.`}</li>
        <li>Lý do loại: ${Object.entries(reasons).map(([w, n]) => `${esc(w)} (${n})`).join(" · ") || "không có"}.</li>
        <li>Mức nhiễu: ${d.candidates} biến thể ≈ ${fmt(d.n_eff, 0)} lần thử độc lập; chiến lược không có lợi thế nào cũng có thể đạt Sharpe ≈ <b>${fmt(d.noise_sharpe)}</b> chỉ nhờ may. ${d.rows.filter((r) => r.beats_noise && !r.rejected.length).length} biến thể qua tầng 1 có Sharpe bền vượt mức đó.</li>
        <li>Số lần thử độc lập thực tế theo họ: ${fam}. Họ có N_eff nhỏ thì các biến thể gần như cùng một chiến lược, nên chọn theo họ, không theo đỉnh.</li>
        <li>Năm sau ${esc(d.is[1])} chưa được mở (lockbox). Chỉ mở cho ứng viên đã đạt hết cổng.</li></ol></div>
      ${s2.length ? `<div class="card"><div class="card-head"><h3>Tầng 2: nến 1m + mô phỏng quỹ</h3><span>MFE trước MAE trong mỗi nến (bi quan cho trailing intraday)</span></div><div class="tscroll"><table class="t"><thead><tr>
        <th>Biến thể</th><th class="n">Lãi 5m</th><th class="n">Lãi 1m</th><th class="n">Giữ lại</th><th class="n">Sharpe 1m</th><th class="n">Lệnh</th><th class="n">Đậu Eval</th><th class="n">Ngày đậu</th><th class="n">Sống 60 ngày</th><th>Eval</th><th>Funded</th><th></th></tr></thead><tbody>
        ${s2.map((r) => `<tr><td><code>${esc(r.label)}</code></td><td class="n ${tone(r.net_5m)}">${money(r.net_5m)}</td><td class="n ${tone(r.net_1m)}">${money(r.net_1m)}</td>
          <td class="n">${r.retention == null ? "–" : fmt(r.retention * 100, 0) + "%"}</td><td class="n ${tone(r.sharpe_1m)}">${fmt(r.sharpe_1m)}</td><td class="n">${r.trades}</td>
          <td class="n">${fmt(r.eval_pass_pct, 1)}%</td><td class="n">${r.eval_days ?? "–"}</td><td class="n">${fmt(r.funded_60d_survival_pct, 1)}%</td>
          <td><span class="tagx ${ok(r.gates_eval) ? "g" : "r"}">${ok(r.gates_eval) ? "đạt" : "chưa"}</span></td><td><span class="tagx ${ok(r.gates_funded) ? "g" : "r"}">${ok(r.gates_funded) ? "đạt" : "chưa"}</span></td>
          <td><div class="acts"><label class="chk"><input type="checkbox" data-pick="${r.id}"> danh mục</label><button type="button" data-oos="${r.id}">Bước 6 · Mở ngoài mẫu</button><button type="button" data-meta="${r.id}">Meta-label</button><button type="button" data-send="${r.id}">Bước 8 · Gửi sang Test</button></div></td></tr>`).join("")}</tbody></table></div>
        <div class="form" style="margin-top:10px"><button type="button" id="id-port-go">Bước 7 · Ghép danh mục đã chọn + Monte Carlo quỹ</button></div><div id="id-oos-out"></div><p class="note" id="id-msg"></p></div>` : ""}
      <div class="card"><div class="card-head"><h3>Tầng 1: mọi biến thể</h3><span>xếp theo Sharpe bền = min(Sharpe ở phí ×2, trung vị Sharpe của nó và lân cận)</span></div><div class="tscroll" style="max-height:420px"><table class="t"><thead><tr>
        <th>Biến thể</th><th class="n">Lãi</th><th class="n">Lệnh</th><th class="n">Sharpe</th><th class="n">Phí ×2</th><th class="n">Sharpe bền</th><th class="n">Lãi nếu nến mơ hồ đi ngược</th><th>Loại vì</th></tr></thead><tbody>
        ${d.rows.map((r) => `<tr><td><code>${esc(r.label)}</code></td><td class="n ${tone(r.net)}">${money(r.net)}</td><td class="n">${r.trades}</td><td class="n ${tone(r.sharpe)}">${fmt(r.sharpe)}</td>
          <td class="n ${tone(r.sharpe_2x)}">${fmt(r.sharpe_2x)}</td><td class="n ${r.beats_noise ? "pos" : ""}"><b>${fmt(r.robust_sharpe)}</b></td><td class="n ${tone(r.ambiguous_low)}">${money(r.ambiguous_low ?? 0)}</td>
          <td class="why">${r.rejected.map(esc).join(" · ") || '<span class="pos">qua</span>'}</td></tr>`).join("")}</tbody></table></div></div>`;
    const t2 = $("#id-out table");
    if (t2 && s2.length) t2.onclick = async (e) => {
      const b = e.target.closest("button"); if (!b) return;
      const r = s2.find((x) => String(x.id) === (b.dataset.meta ?? b.dataset.send ?? b.dataset.oos));
      if (b.dataset.oos != null) {
        if (!confirm("Ngoài mẫu chỉ được mở một lần cho biến thể này; kết quả sẽ bị khóa. Mở?")) return;
        const o = await post(`/api/intraday/oos?candidate_id=${r.id}`, req).catch((err) => ({ error: err.message }));
        if (o.error) { $("#id-oos-out").innerHTML = `<p class="neg">${esc(o.error)}</p>`; return; }
        mark(6, o.pass);
        $("#id-oos-out").innerHTML = `<div class="finding"><b>Bước 6 · ${esc(o.label)}: ${o.pass ? "ĐẠT" : "LOẠI"}</b> (mở lần ${o.peeks}${o.peeks > 1 ? ", kết quả lần đầu đã khóa" : ""})
          <ol>${o.criteria.map((c) => `<li class="${c.pass ? "pos" : "neg"}">${esc(c.name)}: ${esc(c.detail)}</li>`).join("")}</ol>
          <p class="note">Trong mẫu: ${o.is.trades} lệnh, ${money(o.is.net)} · Ngoài mẫu: ${o.oos.trades} lệnh, ${money(o.oos.net)}. ${o.pass ? "" : "Theo quy trình: loại, không quay lại chỉnh tham số."}</p></div>`;
        return;
      }
      if (b.dataset.send != null) {
        const s = r.export.settings, head = `# Properties cần đặt trong Test (Dev đã chạy đúng các giá trị này):\n# ${JSON.stringify(s)}\n`;
        try { await post("/api/strategy/saved", { name: "Intraday · " + r.label, code: head + r.export.code });
          mark(8, true); $("#id-msg").innerHTML = `Đã lưu vào thư viện Test. Đặt Properties theo dòng chú thích đầu code (rủi ro $ mỗi lệnh, MNQ $2/điểm, tick 0.25, phí theo hợp đồng, trượt 1 tick, đóng phẳng 16:05–18:00) thì Test ra đúng số của Dev. <a href="/test">Mở Test →</a>`;
        } catch (err) { $("#id-msg").textContent = err.message; }
      }
      if (b.dataset.meta != null) meta(r);
    };
    const pg = $("#id-port-go");
    if (pg) pg.onclick = portfolio;
  }
  async function portfolio() {
    const ids = [...document.querySelectorAll("[data-pick]:checked")].map((i) => +i.dataset.pick);
    const el = $("#id-port");
    if (!ids.length) { el.innerHTML = `<div class="card"><p class="neg">Chọn ít nhất một chiến lược (ô “danh mục”), tốt nhất là những cái đã đạt bước 6.</p></div>`; return; }
    el.innerHTML = `<div class="card"><p class="empty">Ghép ${ids.length} chiến lược, quét rủi ro mỗi lệnh qua mô phỏng quỹ…</p><div class="bar-ind"></div></div>`;
    try {
      const d = await post("/api/intraday/portfolio", { ...req, candidate_ids: ids });
      const pk = d.pick;
      mark(7, !!pk && d.max_abs_corr < 0.3);
      el.innerHTML = `<div class="card"><div class="card-head"><h3>Bước 7 · Danh mục + Monte Carlo quỹ</h3><span>tương quan P&amp;L ngày trong mẫu · mô phỏng ngày theo khối (không có đường đi trong ngày)</span></div>
        ${d.names.length > 1 ? `<div class="tscroll"><table class="t"><thead><tr><th></th>${d.names.map((n, i) => `<th class="n">${i + 1}</th>`).join("")}</tr></thead><tbody>${d.corr.map((row, i) => `<tr><td>${i + 1}. <code>${esc(d.names[i])}</code></td>${row.map((v, j) => `<td class="n ${i !== j && Math.abs(v) >= 0.3 ? "neg" : ""}">${fmt(v)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>` : ""}
        <div class="tscroll"><table class="t"><thead><tr><th class="n">$ rủi ro / lệnh</th><th class="n">Đậu Eval</th><th class="n">Ngày đậu</th><th class="n">Sống 60 ngày Funded</th><th class="n">Sụt giảm p95 (60 ngày)</th></tr></thead><tbody>
        ${d.sweep.map((r) => `<tr class="${pk && r.risk_usd === pk.risk_usd ? "pos" : ""}"><td class="n">${money(r.risk_usd)}</td><td class="n">${fmt(r.eval_pass_pct, 1)}%</td><td class="n">${r.eval_days ?? "–"}</td><td class="n ${r.funded_60d_survival_pct >= 85 ? "pos" : "neg"}">${fmt(r.funded_60d_survival_pct, 1)}%</td><td class="n neg">${money(r.p95_dd_60d)}</td></tr>`).join("")}</tbody></table></div>
        <div class="finding"><b>Kết luận</b><ol>
          <li>Tương quan lớn nhất giữa các chiến lược: ${fmt(d.max_abs_corr)} ${d.max_abs_corr < 0.3 ? "(dưới 0.3: đa dạng thật)" : "(≥ 0.3: bỏ bớt chiến lược trùng nhau)"}. Sharpe danh mục ${fmt(d.book_sharpe)}.</li>
          <li>${pk ? `Rủi ro đề xuất: <b>${money(pk.risk_usd)}/lệnh</b>: tỷ lệ đậu Eval cao nhất trong các mức giữ Funded sống ≥ 85% sau 60 ngày; đậu Eval ${fmt(pk.eval_pass_pct, 1)}%.` : "Không mức rủi ro nào giữ Funded sống ≥ 85%: danh mục chưa đủ ổn định cho tài khoản quỹ."}</li></ol></div></div>`;
    } catch (err) { el.innerHTML = `<div class="card"><p class="neg">${esc(err.message)}</p></div>`; }
  }
  async function meta(r) {
    const el = $("#intraday-meta");
    el.innerHTML = `<div class="card"><p class="empty">Meta-label ${esc(r.label)}… (walk-forward có purge, kiểm định hoán vị)</p><div class="bar-ind"></div></div>`;
    try {
      const m = await getJSON(`/api/intraday/meta?candidate_id=${r.id}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(req) });
      if (m.error) { el.innerHTML = `<div class="card"><p class="neg">${esc(m.error)}</p></div>`; return; }
      el.innerHTML = `<div class="card"><div class="card-head"><h3>03 · Meta-label: ${esc(r.label)}</h3><span>nhãn = lệnh của engine có lãi sau phí (rào trên = TP, dưới = SL, dọc = đóng phiên)</span></div>
        <div class="kpis">${[["AUC ngoài mẫu", fmt(m.auc, 3), `p hoán vị = ${fmt(m.p_value, 3)}`, m.p_value < 0.05 ? "pos" : "neg"], ["Tỷ lệ thắng gốc", fmt(m.base_win_rate * 100, 1) + "%", `${m.trades} lệnh`, ""],
          ["Lệnh giữ lại", m.kept_trades, `thắng ${m.kept_win_rate == null ? "–" : fmt(m.kept_win_rate * 100, 1) + "%"}`, ""], ["Lãi: tất cả → đã lọc", `${money(m.all_pnl)} → ${money(m.kept_pnl)}`, "", tone(m.kept_pnl - m.all_pnl)]]
          .map(([a, b, c, t]) => `<div class="kpi"><span>${a}</span><b class="${t}">${b}</b><small>${esc(c)}</small></div>`).join("")}</div>
        <div class="finding"><b>Kết luận</b><ol><li>${m.verdict === "filter adds value" ? "Bộ lọc thêm giá trị: AUC vượt nhiễu và lọc tăng lãi. Có thể dùng hệ số khối lượng theo xác suất." : "Chưa có bằng chứng bộ lọc giúp ích (AUC không vượt nhiễu hoặc lọc không tăng lãi). Giữ chiến lược gốc, không thêm ML."}</li></ol></div></div>`;
    } catch (err) { el.innerHTML = `<div class="card"><p class="neg">${esc(err.message)}</p></div>`; }
  }
})();
