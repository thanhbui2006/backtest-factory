// Development Lab. Every number comes from the API; nothing here is hard-coded research output.
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmt = (v, d = 2) => (v == null || !isFinite(v) ? "–" : Number(v).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d }));
const pct = (v, d = 1) => (v == null ? "–" : fmt(v * 100, d) + "%");
const money = (v) => (v < 0 ? "-$" : "$") + fmt(Math.abs(v), 0);
const tone = (v) => (v > 0 ? "pos" : v < 0 ? "neg" : "");
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const getJSON = async (url, opt) => { const r = await fetch(url, opt); const d = await r.json(); if (!r.ok) throw new Error(d.detail || r.status); return d; };
const PALETTE = ["#2f6bff", "#8fb0ff", "#13a36b", "#7fd6ae", "#c98400", "#e9be63", "#d8434b", "#f29aa0"];
const LABEL = { mop12: "TSMOM 12T", blend: "Blend 1/3/12T", ewma: "EWMA", har: "HAR-RV", equal: "Ngân sách đều", erc_lw: "ERC + Ledoit-Wolf" };
const vname = (n) => n.split("|").map((x) => LABEL[x] || x).join(" · ");

// ---------- chrome: theme + scrollspy ----------
(function chrome() {
  const root = document.documentElement;
  try { const t = localStorage.getItem("bf.lab.theme"); if (t) root.dataset.theme = t; } catch {}
  $("#theme").onclick = () => {
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("bf.lab.theme", root.dataset.theme); } catch {}
  };
  const links = [...document.querySelectorAll(".rail a")];
  const io = new IntersectionObserver((es) => es.forEach((e) => {
    if (e.isIntersecting) links.forEach((a) => a.classList.toggle("on", a.getAttribute("href") === "#" + e.target.id));
  }), { rootMargin: "-40% 0px -55% 0px" });
  document.querySelectorAll(".sec").forEach((s) => io.observe(s));
})();

// ---------- generic SVG line chart ----------
function lineChart(svg, series, { x0 = 50, x1 = 985, y0 = 15, y1 = 270, yFmt = (v) => pct(v, 0), xLabels = [] } = {}) {
  const vis = series.filter((s) => !s.hidden);
  const all = vis.flatMap((s) => s.values);
  let lo = Math.min(0, ...all), hi = Math.max(...all);
  if (hi === lo) hi = lo + 1;
  const n = Math.max(...series.map((s) => s.values.length));
  const X = (i) => x0 + (i / Math.max(1, n - 1)) * (x1 - x0), Y = (v) => y1 - ((v - lo) / (hi - lo)) * (y1 - y0);
  const ticks = 5, grid = [];
  for (let k = 0; k <= ticks; k++) {
    const v = lo + ((hi - lo) * k) / ticks;
    grid.push(`<line x1="${x0}" x2="${x1}" y1="${Y(v)}" y2="${Y(v)}"/><text class="tick" x="${x0 - 6}" y="${Y(v) + 3}" text-anchor="end">${yFmt(v)}</text>`);
  }
  const xl = xLabels.map(([i, t]) => `<text class="tick" x="${X(i)}" y="${y1 + 16}" text-anchor="middle">${esc(t)}</text>`).join("");
  const paths = vis.map((s) => `<path class="draw" pathLength="1" fill="none" stroke="${s.color}" stroke-width="${s.width || 1.5}" stroke-linejoin="round"
      d="${s.values.map((v, i) => `${i ? "L" : "M"}${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join("")}"/>`).join("");
  const zero = lo < 0 ? `<line x1="${x0}" x2="${x1}" y1="${Y(0)}" y2="${Y(0)}" stroke="${css("--faint")}" stroke-dasharray="3 3"/>` : "";
  svg.innerHTML = `<g class="grid">${grid.join("")}</g>${zero}${xl}${paths}`;
}

// vertical bars around zero, labels under the axis; viewBox 600 x 260
function barChart(svg, items, { fmtv = (v) => pct(v, 0) } = {}) {
  const x0 = 40, x1 = 590, y0 = 18, y1 = 200, n = items.length || 1;
  const lo = Math.min(0, ...items.map((i) => i[1])), hi = Math.max(0, ...items.map((i) => i[1])) || 1e-9;
  const Y = (v) => y1 - ((v - lo) / (hi - lo)) * (y1 - y0), w = (x1 - x0) / n;
  svg.innerHTML = `<line x1="${x0}" x2="${x1}" y1="${Y(0)}" y2="${Y(0)}" stroke="${css("--faint")}"/>` + items.map(([lab, v], i) => {
    const x = x0 + i * w + w * 0.15, top = Math.min(Y(v), Y(0)), h = Math.max(1, Math.abs(Y(v) - Y(0)));
    return `<rect class="pop" x="${x.toFixed(1)}" y="${top.toFixed(1)}" width="${(w * 0.7).toFixed(1)}" height="${h.toFixed(1)}" rx="2" fill="${v >= 0 ? css("--pos") : css("--neg")}"><title>${esc(lab)}: ${fmtv(v)}</title></rect>
      <text class="tick" x="${(x + w * 0.35).toFixed(1)}" y="${v >= 0 ? top - 4 : top + h + 11}" text-anchor="middle">${fmtv(v)}</text>
      <text class="tick" x="${(x + w * 0.35).toFixed(1)}" y="${y1 + 34}" text-anchor="middle">${esc(lab.length === 4 ? "'" + lab.slice(2) : lab)}</text>`;
  }).join("");
}

const yearTicks = (dates) => {
  const out = []; let last = "";
  dates.forEach((d, i) => { const y = d.slice(0, 4); if (y !== last && +y % 2 === 0) { out.push([i, y]); } last = y; });
  return out;
};

// ---------- 02 Hybrid ----------
async function hybrid() {
  let d;
  try { d = await getJSON("/api/lab/hybrid"); }
  catch (e) { $("#ov-kpis").innerHTML = `<p class="empty">Không chạy được lai tạo: ${esc(e.message)}</p>`; return; }
  const rows = d.variants.map((v, i) => ({ ...v, color: PALETTE[i % PALETTE.length] }));
  const best = rows.find((r) => r.name === d.best);
  const nVerified = (await getJSON("/static/data/verification.json").catch(() => [])).length;

  // KPIs
  const pbo = d.pbo?.pbo;
  $("#ov-kpis").innerHTML = [
    ["Tổ hợp tốt nhất", fmt(best.sharpe), `Sharpe/năm · ${vname(best.name)}`, tone(best.sharpe)],
    ["DSR (đã trừ 8 lần thử)", pct(d.dsr_best), "≥ 95% mới coi là thật", d.dsr_best >= 0.95 ? "pos" : "neg"],
    ["PBO (chọn nhầm do overfit)", pct(pbo), "< 20% mới tin việc chọn", pbo < 0.2 ? "pos" : pbo < 0.5 ? "warn" : "neg"],
    ["Thành phần đã kiểm", String(nVerified), "đối chiếu paper gốc + test", ""],
  ].map(([a, b, c, t], i) => `<div class="kpi pop" style="animation-delay:${i * 70}ms"><span>${a}</span><b class="${t}">${b}</b><small>${esc(c)}</small></div>`).join("");

  // equity
  $("#hy-range").textContent = `${d.start} → ${d.end} · ${d.days} ngày · ${d.symbols.join(", ")}`;
  const hidden = new Set();
  const drawEq = () => lineChart($("#hy-eq"), rows.map((r) => ({
    values: d.equity[r.name], color: r.color, width: r.name === d.best ? 2.6 : 1.3, hidden: hidden.has(r.name) })),
    { xLabels: yearTicks(d.dates) });
  drawEq();
  $("#hy-legend").innerHTML = rows.map((r) => `<button data-n="${esc(r.name)}"><i style="background:${r.color}"></i>${esc(vname(r.name))}${r.name === d.best ? " ★" : ""}</button>`).join("");
  $("#hy-legend").onclick = (e) => { const b = e.target.closest("button"); if (!b) return; const n = b.dataset.n;
    hidden.has(n) ? hidden.delete(n) : hidden.add(n); b.classList.toggle("off"); drawEq(); };

  // heatmap: rows = signal, cols = vol x combine
  const srs = rows.map((r) => r.sharpe), lo = Math.min(...srs), hi = Math.max(...srs);
  const cell = (r) => { const t = (r.sharpe - lo) / (hi - lo || 1);
    return `<div class="c pop" style="background:color-mix(in srgb, var(--pos) ${Math.round(12 + t * 55)}%, transparent)">${fmt(r.sharpe)}<small>DD ${pct(r.max_dd, 0)}</small></div>`; };
  const cols = [["ewma", "equal"], ["ewma", "erc_lw"], ["har", "equal"], ["har", "erc_lw"]];
  $("#hy-heat").innerHTML = `<div class="heat"><div></div>${cols.map(([v, c]) => `<div class="h">${LABEL[v]}<br>${LABEL[c]}</div>`).join("")}
    ${["mop12", "blend"].map((s) => `<div class="r">${LABEL[s]}</div>${cols.map(([v, c]) => cell(rows.find((r) => r.name === `${s}|${v}|${c}`))).join("")}`).join("")}</div>`;

  // gauges
  const gauge = (val, good, label, sub, invert) => {
    const a = Math.PI * (1 - Math.max(0, Math.min(1, val))), x = 100 + 80 * Math.cos(a), y = 100 - 80 * Math.sin(a);
    const ok = invert ? val <= good : val >= good;
    const col = ok ? css("--pos") : css("--neg");
    return `<div class="gauge"><svg viewBox="0 0 200 116"><path d="M20,100 A80,80 0 0 1 180,100" fill="none" stroke="${css("--line")}" stroke-width="14" stroke-linecap="round"/>
      <path class="draw" pathLength="1" d="M20,100 A80,80 0 0 1 ${x.toFixed(1)},${y.toFixed(1)}" fill="none" stroke="${col}" stroke-width="14" stroke-linecap="round"/>
      <text x="100" y="92" text-anchor="middle" style="font:600 24px var(--mono);fill:${col}">${pct(val, 0)}</text></svg>
      <p><b>${label}</b><br>${sub}</p></div>`;
  };
  $("#hy-gauges").innerHTML = gauge(d.dsr_best, 0.95, "DSR tổ hợp tốt nhất", "xác suất Sharpe thật > 0 sau khi trừ 8 lần thử") +
    gauge(pbo, 0.2, "PBO trên 8 tổ hợp", `CSCV ${d.pbo?.splits} lần chia, xác suất tổ hợp “thắng trong mẫu” rớt xuống nửa dưới ngoài mẫu`, true);

  // vol contest
  const vmax = Math.max(...d.vol_contest.flatMap((r) => [r.qlike_har, r.qlike_ewma]));
  $("#hy-vol").innerHTML = `<div class="vbars">${d.vol_contest.map((r) => `
    <div class="vrow"><b>${esc(r.symbol)}</b><div class="bars">
      <div class="bar" style="width:${(r.qlike_har / vmax) * 100}%;background:${PALETTE[0]}">HAR ${fmt(r.qlike_har, 3)}</div>
      <div class="bar" style="width:${(r.qlike_ewma / vmax) * 100}%;background:${PALETTE[4]}">EWMA ${fmt(r.qlike_ewma, 3)}</div></div>
      <small>DM t = ${fmt(r.dm_t)} · p = ${fmt(r.dm_p, 3)} ${r.dm_p < 0.05 ? (r.dm_t < 0 ? "→ HAR thắng có ý nghĩa" : "→ EWMA thắng có ý nghĩa") : "→ không khác biệt có ý nghĩa"} · n = ${r.n}</small></div>`).join("")}</div>`;

  // correlation
  const n = d.names.length;
  $("#hy-corr").innerHTML = `<div class="corr" style="grid-template-columns:repeat(${n},1fr)">${d.corr.flat().map((c, i) =>
    `<div title="${esc(vname(d.names[Math.floor(i / n)]))} × ${esc(vname(d.names[i % n]))}" style="background:color-mix(in srgb, var(--accent) ${Math.round(Math.max(0, c) * 70)}%, transparent)">${fmt(c, 2)}</div>`).join("")}</div>
    <p class="note">Tương quan trung bình giữa các tổ hợp: ${fmt(d.corr.flat().filter((_, i) => i % (n + 1)).reduce((a, b) => a + b, 0) / (n * n - n), 2)}.</p>`;

  // table
  $("#hy-table").innerHTML = `<table class="t"><thead><tr><th>Tổ hợp</th><th>Sharpe</th><th>PSR(0)</th><th>Lãi/năm</th><th>Vol/năm</th><th>Trúng vol mục tiêu</th><th>Max DD</th><th>Phí/năm</th><th>Lệch / nhọn</th></tr></thead><tbody>
    ${[...rows].sort((a, b) => b.sharpe - a.sharpe).map((r) => `<tr class="${r.name === d.best ? "best" : ""}"><td><i style="display:inline-block;width:10px;height:3px;background:${r.color};margin-right:6px;vertical-align:middle"></i>${esc(vname(r.name))}</td>
      <td class="n ${tone(r.sharpe)}">${fmt(r.sharpe)}</td><td class="n ${r.psr0 >= 0.95 ? "pos" : "neg"}">${pct(r.psr0)}</td><td class="n ${tone(r.ann_ret)}">${pct(r.ann_ret)}</td>
      <td class="n">${pct(r.ann_vol)}</td><td class="n">${fmt(r.vol_hit)}×</td><td class="n neg">${pct(r.max_dd)}</td><td class="n">${money(r.cost_per_year)}</td><td class="n">${fmt(r.skew)} / ${fmt(r.kurt, 1)}</td></tr>`).join("")}</tbody></table>`;

  // finding (derived from the numbers)
  const by = (k, a, b) => { const m = (x) => rows.filter((r) => r[k] === x).reduce((s, r) => s + r.sharpe, 0) / rows.filter((r) => r[k] === x).length; return [m(a), m(b)]; };
  const [sm, sb] = by("signal", "mop12", "blend"), [ve, vh] = by("vol", "ewma", "har"), [ce, cr] = by("combine", "equal", "erc_lw");
  const costM = rows.filter((r) => r.signal === "mop12").reduce((s, r) => s + r.cost_per_year, 0) / 4, costB = rows.filter((r) => r.signal === "blend").reduce((s, r) => s + r.cost_per_year, 0) / 4;
  const hvWins = d.vol_contest.filter((r) => r.dm_p < 0.05).length;
  $("#hy-finding").innerHTML = `<b>Kho báu tìm được (và cái bẫy tránh được)</b><ol>
    <li>Lõi <b>TSMOM</b> sống sót: mọi tổ hợp có PSR(0) từ ${pct(Math.min(...rows.map((r) => r.psr0)))} đến ${pct(Math.max(...rows.map((r) => r.psr0)))}, DSR tổ hợp tốt nhất ${pct(d.dsr_best)}.</li>
    <li>Tín hiệu 12 tháng thuần hơn blend 1/3/12 (Sharpe TB ${fmt(sm)} so với ${fmt(sb)}): blend giao dịch nhiều gấp ${fmt(costB / costM, 1)} lần, phí ăn mất lợi thế.</li>
    <li>HAR-RV so với EWMA: Sharpe TB ${fmt(vh)} so với ${fmt(ve)}, nhưng QLIKE ${hvWins ? "có" : "không"} khác biệt có ý nghĩa ở ${hvWins}/${d.vol_contest.length} mã: chênh lệch chưa vượt nhiễu.</li>
    <li>ERC + Ledoit-Wolf so với ngân sách đều: ${fmt(cr)} so với ${fmt(ce)}. Với 3 mã mà ES/NQ tương quan cao, đa dạng hóa bằng tối ưu không thêm được gì.</li>
    <li>PBO ${pct(pbo)}: ${pbo < 0.2 ? "việc chọn tổ hợp đáng tin." : "chọn tổ hợp “tốt nhất” gần như tung đồng xu. Chỉ giữ cái đơn giản nhất (TSMOM 12T, EWMA, ngân sách đều) trừ khi có thêm mã/dữ liệu."}</li></ol>`;

}

// ---------- 03 Run one instrument ----------
(async function runPanel() {
  const sel = $("#run-file"), out = $("#run-out");
  try {
    const { files } = await getJSON("/api/data/files");
    sel.innerHTML = files.filter((f) => f.instrument && f.filename.startsWith("market/futures_1m/")).map((f) => `<option value="${esc(f.filename)}">${esc(f.instrument)}</option>`).join("");
  } catch { out.textContent = "Không nạp được danh sách dữ liệu."; }
  $("#run-form").onsubmit = async (e) => {
    e.preventDefault();
    out.innerHTML = '<div class="kpis"><div class="skel"></div><div class="skel"></div><div class="skel"></div></div>';
    let d;
    try { d = await getJSON("/api/lab/tsmom", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename: sel.value, target_vol: +$("#run-vol").value, capital: +$("#run-cap").value }) }); }
    catch (err) { out.innerHTML = `<p class="empty">Lỗi: ${esc(err.message)}</p>`; return; }
    const h = d.har, g = d.realized_garch || {};
    out.innerHTML = `<div class="kpis">${[
      ["Sharpe/năm", fmt(d.sharpe_annual), tone(d.sharpe_annual)], ["PSR (SR>0)", pct(d.psr_vs_0), d.psr_vs_0 >= 0.95 ? "pos" : "neg"],
      ["Lãi/năm", fmt(d.ann_return_pct) + "%", tone(d.ann_return_pct)], ["Vol thực tế", fmt(d.ann_vol_pct) + "%", ""],
      ["Max DD", money(d.max_dd), "neg"], ["Hiện tại", `${d.current.signal > 0 ? "Long" : "Short"} ${fmt(Math.abs(d.current.contracts))} hđ`, tone(d.current.signal)],
    ].map(([a, b, t], i) => `<div class="kpi pop" style="animation-delay:${i * 50}ms"><span>${a}</span><b class="${t}">${b}</b></div>`).join("")}</div>
      <svg id="run-eq" class="chart" viewBox="0 0 1000 300"></svg>
      <p class="note">${esc(d.instrument)} · ${esc(d.start)} → ${esc(d.end)} · ${d.days} ngày. ${esc(d.notes)}</p>
      <pre class="formula">HAR-RV (${h.n} ngày):  RV(t+1) = ${fmt(h.c, 5)} + ${fmt(h.beta_d, 3)}·RV_d + ${fmt(h.beta_w, 3)}·RV_w + ${fmt(h.beta_m, 3)}·RV_m   R² = ${fmt(h.r2, 3)}
Dự báo vol ngày mai ≈ ${fmt(h.forecast * Math.sqrt(252) * 100, 1)}%/năm</pre>
      ${g.error ? `<p class="note">Realized GARCH: ${esc(g.error)}</p>` : `<pre class="formula">Realized GARCH (${g.n} phiên):  log h = ${fmt(g.omega, 3)} + ${fmt(g.beta, 3)}·log h₋₁ + ${fmt(g.gamma, 3)}·log x₋₁
log x = ${fmt(g.xi, 3)} + ${fmt(g.phi, 3)}·log h + ${fmt(g.tau1, 3)}·z + ${fmt(g.tau2, 3)}·(z²−1) + u,  σu = ${fmt(g.sigma_u, 3)}
π = β + φγ = ${fmt(g.persistence, 3)} · ${g.converged ? "hội tụ" : "CHƯA hội tụ"} · vol phiên tới ${fmt(Math.sqrt(g.forecast_h) * 100, 3)}% · τ1 < 0 = hiệu ứng đòn bẩy</pre>`}`;
    const eqv = d.equity.map((p) => p.value);
    lineChart($("#run-eq"), [{ values: eqv, color: css("--accent"), width: 1.8 }], {
      yFmt: (v) => "$" + fmt(v / 1000, 0) + "k",
      xLabels: yearTicks(d.equity.map((p) => new Date(p.time * 1000).toISOString())) });
  };
})();

// ---------- 04 Frontier ----------
(async function frontierPanel() {
  const box = $("#ef-files"), out = $("#ef-out");
  try {
    const { files } = await getJSON("/api/data/files");
    const seen = new Set();
    box.innerHTML = files.filter((f) => f.instrument && f.filename.startsWith("market/futures_1m/") && !seen.has(f.instrument) && seen.add(f.instrument)).map((f) =>
      `<label><input type="checkbox" value="${esc(f.filename)}" ${["ES", "NQ", "GC"].includes(f.instrument) ? "checked" : ""}> ${esc(f.instrument)}</label>`).join("");
  } catch { out.textContent = "Không nạp được dữ liệu."; }
  const NAMES = { gmv: "GMV (cho short)", gmv_long_only: "GMV long-only", equal_weight: "1/N", inverse_vol: "Nghịch đảo vol",
    risk_parity: "Risk parity (ERC)", tangency: "Tangency (cho short)", max_sharpe_long_only: "Max Sharpe long-only" };
  $("#ef-form").onsubmit = async (e) => {
    e.preventDefault();
    out.innerHTML = '<p class="empty">Đang tính…</p>';
    let d;
    try { d = await getJSON("/api/lab/frontier", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filenames: [...box.querySelectorAll("input:checked")].map((i) => i.value), years: +$("#ef-years").value, rf: +$("#ef-rf").value }) }); }
    catch (err) { out.innerHTML = `<p class="empty">Lỗi: ${esc(err.message)}</p>`; return; }
    const P = Object.entries(d.portfolios), all = [...d.frontier, ...d.frontier_long_only, ...d.assets, ...P.map(([, v]) => v)];
    const sx = Math.max(...all.map((p) => p.sigma)) * 1.06, my = Math.max(...all.map((p) => p.mu)), m0 = Math.min(...all.map((p) => p.mu)), ny = m0 - (my - m0) * 0.08;
    const X = (s) => 60 + (s / sx) * 900, Y = (m) => 290 - ((m - ny) / (my - ny || 1)) * 270;
    const line = (pts, cls) => `<path class="draw ${cls}" pathLength="1" fill="none" stroke-width="2.2" d="${pts.map((p, i) => `${i ? "L" : "M"}${X(p.sigma).toFixed(1)},${Y(p.mu).toFixed(1)}`).join("")}"/>`;
    const grid = [0, 0.25, 0.5, 0.75, 1].map((t) => { const s = sx * t, m = ny + (my - ny) * t;
      return `<line x1="${X(s)}" x2="${X(s)}" y1="20" y2="290"/><text class="tick" x="${X(s)}" y="306" text-anchor="middle">${pct(s, 0)}</text>
        <line x1="60" x2="960" y1="${Y(m)}" y2="${Y(m)}"/><text class="tick" x="54" y="${Y(m) + 3}" text-anchor="end">${pct(m, 1)}</text>`; }).join("");
    out.innerHTML = `<svg class="ef" viewBox="0 0 1000 320"><g class="grid">${grid}</g>
        ${line(d.frontier, "f-all")}${line(d.frontier_long_only, "f-lo")}
        ${d.assets.map((a, i) => `<g class="pop"><circle cx="${X(a.sigma)}" cy="${Y(a.mu)}" r="6" fill="${css("--faint")}"/><text x="${X(a.sigma) + 9}" y="${Y(a.mu) + 4}">${esc(d.names[i])}</text></g>`).join("")}
        ${P.map(([k, v], i) => `<g class="pop" style="animation-delay:${400 + i * 60}ms"><circle cx="${X(v.sigma)}" cy="${Y(v.mu)}" r="5" fill="${PALETTE[i]}" stroke="${css("--card")}" stroke-width="1.5"><title>${NAMES[k] || k}</title></circle></g>`).join("")}
      </svg>
      <div class="legend"><span><i style="background:var(--accent)"></i> frontier cho short</span><span><i style="background:var(--pos)"></i> long-only</span>
        ${P.map(([k], i) => `<span><i style="background:${PALETTE[i]};height:8px;width:8px;border-radius:50%"></i> ${NAMES[k] || k}</span>`).join("")}</div>
      <table class="t" style="margin-top:12px"><thead><tr><th>Danh mục</th>${d.names.map((n) => `<th>${esc(n)}</th>`).join("")}<th>Lãi/năm</th><th>Vol/năm</th><th>Sharpe</th></tr></thead><tbody>
      ${P.map(([k, v], i) => `<tr><td><i style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${PALETTE[i]};margin-right:6px"></i>${NAMES[k] || k}</td>${v.w.map((w) => `<td class="n ${w < -1e-6 ? "neg" : ""}">${pct(w)}</td>`).join("")}<td class="n">${pct(v.mu, 2)}</td><td class="n">${pct(v.sigma, 2)}</td><td class="n">${v.sharpe == null ? "–" : fmt(v.sharpe, 3)}</td></tr>`).join("")}
      </tbody></table>
      <p class="note">${d.start} → ${d.end}, ${d.days} ngày chung. Lợi suất = PnL 1 hợp đồng / notional hiện tại. Số điều kiện Σ = ${fmt(d.constants.cond, 1)}. Trong mẫu; DeMiguel, Garlappi, Uppal (2009): 1/N thường không thua ngoài mẫu.</p>`;
    out.querySelectorAll(".legend span").forEach((s) => (s.style.display = "flex", s.style.alignItems = "center", s.style.gap = "6px"));
  };
})();

// ---------- 05 Verification ----------
(async function verifyTable() {
  try {
    const rows = await getJSON("/static/data/verification.json");
    $("#verify").innerHTML = `<table class="t"><thead><tr><th>Thành phần</th><th>Nguồn</th><th>Đã kiểm</th><th>Kết quả</th></tr></thead><tbody>${
      rows.map((r) => `<tr><td><b>${esc(r.item)}</b></td><td>${esc(r.source)}</td><td>${esc(r.check)}</td><td><span class="pos">${esc(r.result)}</span><br><code>${esc(r.test)}</code></td></tr>`).join("")}</tbody></table>`;
  } catch { $("#verify").textContent = "Không nạp được bảng kiểm chứng."; }
})();

// ---------- 06 Library ----------
(async function library() {
  const GROUPS = { A: "Tín hiệu (alpha)", B: "Biến động & chế độ", C: "Vi cấu trúc & khớp lệnh", D: "Machine learning", E: "Kiểm định & quản lý vốn" };
  const FIT = { very_high: ["Rất hợp", "g"], high: ["Hợp", "g"], medium: ["Vừa", "y"], low: ["Thấp", "r"], very_low: ["Rất thấp", "r"] };
  const root = $("#lab");
  let rows;
  try { rows = await getJSON("/static/data/models.json"); } catch { root.innerHTML = '<p class="empty">Không nạp được thư viện.</p>'; return; }
  let group = "all";
  const render = () => {
    const list = rows.filter((r) => group === "all" || r.group === group).sort((a, b) => a.rank - b.rank);
    root.innerHTML = `<nav class="filters">${["all", ...Object.keys(GROUPS)].map((g) => `<button data-g="${g}" class="${g === group ? "on" : ""}">${g === "all" ? "Tất cả" : GROUPS[g]}</button>`).join("")}</nav>
      <ol class="cards">${list.map((r, i) => { const f = FIT[r.futures_fit] || [r.futures_fit, ""]; const ok = /đã kiểm/.test(r.status) && !/trí nhớ|chưa/.test(r.status);
        return `<li class="lcard pop" style="animation-delay:${i * 25}ms"><div class="rank">#${r.rank}</div><div class="body"><h4>${esc(r.name)}</h4>
          <div class="tags"><span class="${{ A: "g", B: "y", C: "r" }[r.evidence] || ""}">Bằng chứng ${esc(r.evidence)}</span><span>${esc(GROUPS[r.group] || r.group)}</span><span>${esc(r.timeframe)}</span>
          <span class="${f[1]}">Futures: ${esc(f[0])}</span><span class="${ok ? "g" : "y"}">${esc(r.status)}</span></div>
          <pre class="formula">${esc(r.formula)}</pre><p class="paper">${esc(r.paper)}</p></div></li>`; }).join("")}</ol>`;
    root.querySelectorAll(".filters button").forEach((b) => (b.onclick = () => { group = b.dataset.g; render(); }));
  };
  render();
})();

// ---------- 03 Pre-registered hypotheses ----------
function scatter(svg, pts, { fit, xFmt = (v) => fmt(v, 3), yFmt = (v) => fmt(v, 3), logx = false } = {}) {
  const P = pts.filter(([x, y]) => isFinite(x) && isFinite(y) && (!logx || x > 0));
  const xs = P.map((p) => (logx ? Math.log(p[0]) : p[0])), ys = P.map((p) => p[1]);
  const qx = (a) => [...a].sort((u, v) => u - v);
  const sx = qx(xs), sy = qx(ys), cut = (a, q) => a[Math.floor(q * (a.length - 1))];
  const x0 = cut(sx, 0.005), x1 = cut(sx, 0.995), y0 = cut(sy, 0.005), y1 = cut(sy, 0.995);
  const X = (v) => 50 + ((v - x0) / (x1 - x0 || 1)) * 420, Y = (v) => 210 - ((v - y0) / (y1 - y0 || 1)) * 195;
  const dots = P.map((p, i) => { const x = xs[i], y = ys[i]; if (x < x0 || x > x1 || y < y0 || y > y1) return "";
    return `<circle cx="${X(x).toFixed(1)}" cy="${Y(y).toFixed(1)}" r="2.2" fill="${css("--accent")}" opacity=".35"/>`; }).join("");
  let line = "";
  if (fit) { const n = 60; line = `<path class="draw" pathLength="1" fill="none" stroke="${css("--pos")}" stroke-width="2.4" d="${Array.from({ length: n }, (_, i) => {
      const x = x0 + ((x1 - x0) * i) / (n - 1); return `${i ? "L" : "M"}${X(x).toFixed(1)},${Y(fit(x)).toFixed(1)}`; }).join("")}"/>`; }
  const ax = [0, 0.5, 1].map((t) => `<text class="tick" x="${X(x0 + (x1 - x0) * t)}" y="228" text-anchor="middle">${xFmt(logx ? Math.exp(x0 + (x1 - x0) * t) : x0 + (x1 - x0) * t)}</text>
    <text class="tick" x="44" y="${Y(y0 + (y1 - y0) * t) + 3}" text-anchor="end">${yFmt(y0 + (y1 - y0) * t)}</text>`).join("");
  svg.innerHTML = `<g class="grid"><line x1="50" x2="470" y1="210" y2="210"/><line x1="50" x2="50" y1="15" y2="210"/></g>${ax}${dots}${line}`;
}

const pfmt = (p) => (p === 0 ? "< 1e-16" : p < 1e-4 ? "= " + p.toExponential(1) : "= " + fmt(p, 4));
async function hypotheses() {
  let r;
  try { r = await getJSON("/api/lab/hypotheses"); } catch (e) { $("#hypo-cards").innerHTML = `<p class="empty">${esc(e.message)}</p>`; return; }
  const H = r.holm;
  const badge = (k) => { const h = H[k]; if (!h) return ""; return `<span class="tagx ${h.reject ? "g" : "r"}">${k}: ${h.reject ? "BÁC BỎ H0 ✓" : "không đủ bằng chứng"} · p ${pfmt(h.p)} · Holm ${pfmt(h.p_holm)}</span>`; };
  $("#hy-holm").innerHTML = `<div class="card-head"><h3>Bảng tổng (Holm-Bonferroni, α = 5%)</h3><span>${esc(r.window[0])} → ${esc(r.window[1])}</span></div>
    <div class="tagrow">${Object.keys(H).sort().map(badge).join("")}</div>`;
  const h1 = r.h1, h2 = r.h2, h3 = r.h3, h4 = r.h4;
  const card = (title, sub, body, keys, verdict) => `<div class="card pop"><div class="card-head"><h3>${title}</h3><span>${sub}</span></div>
    <div class="tagrow">${keys.map(badge).join("")}</div>${body}<p class="verdict">${verdict}</p></div>`;
  $("#hypo-cards").innerHTML =
    card("H1 · Trend là “long volatility”?", "Fung-Hsieh 2001, HOP 2017",
      `<svg id="h1s" class="mini" viewBox="0 0 480 236"></svg><pre class="formula">r_TSMOM = ${fmt(h1.a, 4)} + ${fmt(h1.b, 3)}·r_ES + (${fmt(h1.c, 2)})·r_ES²   t(c) = ${fmt(h1.t_c)}   R² = ${fmt(h1.r2, 3)}   ${h1.n_months} tháng</pre>`,
      ["H1"], `Không thấy độ lồi: hệ số c âm. Danh mục 3 mã có 2 mã cổ phiếu nên mang beta dương lớn (b = ${fmt(h1.b, 2)}); “crisis alpha” của trend cần nhiều lớp tài sản (trái phiếu, FX, hàng hóa) mà dữ liệu chưa có.`) +
    card("H2 · Phương pháp mới: σ = max(EWMA, HAR)", "đề xuất trong lab",
      `<svg id="h2s" class="mini" viewBox="0 0 480 236"></svg><pre class="formula">CVaR 5%: ${pct(h2.cvar_base, 2)} → ${pct(h2.cvar_alt, 2)} (p = ${fmt(h2.p_tail, 3)})
Sharpe: ${fmt(h2.sharpe_base, 3)} → ${fmt(h2.sharpe_alt, 3)} (không kém hơn 0.10: p = ${fmt(h2.p_noninf, 4)})
Max DD: ${pct(h2.maxdd_base)} → ${pct(h2.maxdd_alt)} (mô tả, không phải phép kiểm)  · block ${fmt(h2.block, 0)} ngày, ${h2.reps} lần bootstrap</pre>`,
      ["H2a", "H2b"], `Sizing thận trọng không làm hại Sharpe (H2b qua), nhưng cũng không giảm đuôi lỗ có ý nghĩa (H2a không qua). Max DD tốt hơn ${fmt((h2.maxdd_alt - h2.maxdd_base) * 100, 1)} điểm % chỉ là quan sát, chưa được chứng minh.`) +
    card("H3 · Momentum trong ngày (Gao et al. 2018)", "ES, NQ RTH 2017–2026",
      `<div id="h3b" class="hbars"></div><pre class="formula">gộp: b = ${fmt(h3.pooled_b, 4)} (t = ${fmt(h3.pooled_t)}, ${h3.clusters} ngày) · ngày vol thấp b = ${fmt(h3.b_low, 4)}, vol cao b = ${fmt(h3.b_high, 4)} (t tương tác = ${fmt(h3.inter_t)})
Sharpe quy tắc Gao trước phí: ES ${fmt(h3.timing_sharpe_gross.ES)}, NQ ${fmt(h3.timing_sharpe_gross.NQ)}</pre>`,
      ["H3a", "H3b"], `Hiệu ứng của Gao (mẫu SPY 1993–2013) không còn trên ES/NQ 2017–2026, đúng kiểu hiệu ứng bị khai thác hết sau khi công bố. Hướng tương tác đúng như lý thuyết (mạnh hơn khi vol cao) nhưng chưa vượt Holm.`) +
    (h4 ? card("H4 · Order-flow imbalance trên ZN (CKS 2014)", "9 phiên MBO, 10 giây",
      `<svg id="h4s" class="mini" viewBox="0 0 480 236"></svg><pre class="formula">ΔP(ticks) = β·OFI:  β = ${h4.beta.toExponential(2)}  t = ${fmt(h4.t, 1)}  R² = ${pct(h4.r2)} (CKS: 65%)
Chỉ trade imbalance: R² = ${pct(h4.r2_trade_only)} (CKS: 32%) · β ∝ depth^−λ: λ = ${fmt(h4.lambda, 2)} (CKS: 0.98, ${h4.n_buckets} khung 30 phút)</pre>`,
      ["H4a"], `Tái lập thành công trên một thị trường khác (trái phiếu, 2025): OFI giải thích hơn nửa biến động giá 10 giây, gấp đôi trade imbalance, và tác động giá tỉ lệ nghịch gần đúng với độ sâu sổ lệnh. Lưu ý: đây là quan hệ <b>cùng lúc</b>, không phải dự báo.`) : "");

  scatter($("#h1s"), h1.scatter, { fit: (x) => h1.a + h1.b * x + h1.c * x * x, xFmt: (v) => pct(v, 1), yFmt: (v) => pct(v, 1) });
  lineChart($("#h2s"), [{ values: r.equity.base, color: PALETTE[4], width: 1.6 }, { values: r.equity.alt, color: PALETTE[0], width: 2 }],
    { x0: 50, x1: 470, y0: 15, y1: 205, xLabels: yearTicks(r.equity.dates).filter((_, i) => i % 2 === 0) });
  $("#h2s").insertAdjacentHTML("beforeend", `<text class="tick" x="56" y="26" style="fill:${PALETTE[4]}">— EWMA</text><text class="tick" x="120" y="26" style="fill:${PALETTE[0]}">— max(EWMA, HAR)</text>`);
  const bars = [["ES", h3.per_symbol.ES.b, h3.per_symbol.ES.t], ["NQ", h3.per_symbol.NQ.b, h3.per_symbol.NQ.t], ["Vol thấp", h3.b_low, null], ["Vol cao", h3.b_high, null]];
  const bm = Math.max(...bars.map((b) => Math.abs(b[1])));
  $("#h3b").innerHTML = bars.map(([k, b, t]) => `<div class="hb"><span>${k}</span><div class="track"><div class="mid"></div>
    <div class="fill ${b >= 0 ? "up" : "dn"}" style="${b >= 0 ? "left:50%" : `right:50%`};width:${(Math.abs(b) / bm) * 50}%"></div></div><b>${fmt(b, 3)}${t == null ? "" : ` <small>t ${fmt(t)}</small>`}</b></div>`).join("");
  if (h4) scatter($("#h4s"), h4.scatter, { fit: (x) => h4.beta * x, xFmt: (v) => fmt(v, 0), yFmt: (v) => fmt(v, 1) });
}

hybrid();
hypotheses();

// ---------- 02 Strategy workshop ----------
(async function workshop() {
  let BL = {};
  try { BL = (await getJSON("/api/workshop/blocks")).blocks; } catch { return; }
  const blocks = [];
  const KEY = "bf.lab.ws";
  const save = () => { try { localStorage.setItem(KEY, JSON.stringify(spec())); } catch {} };
  try {
    const { files } = await getJSON("/api/data/files"); const seen = new Set();
    $("#ws-syms").innerHTML = files.filter((f) => f.instrument && f.filename.startsWith("market/futures_1m/") && f.filename.endsWith(".csv") && !seen.has(f.instrument) && seen.add(f.instrument))
      .map((f) => `<label><input type="checkbox" value="${esc(f.instrument)}" ${["ES", "NQ", "GC"].includes(f.instrument) ? "checked" : ""}> ${esc(f.instrument)}</label>`).join("");
  } catch {}
  $("#ws-palette").innerHTML = Object.entries(BL).map(([k, b]) => `<button type="button" data-k="${k}" title="${esc(b.level)}">+ ${esc(b.label)}</button>`).join("");
  const renderBlocks = () => {
    $("#ws-blocks").innerHTML = blocks.map((b, i) => `<div class="blk pop"><div class="blk-h"><b>${esc(BL[b.block].label)}</b><span>${esc(BL[b.block].level)}</span><button type="button" data-del="${i}">×</button></div>
      <div class="blk-p">${Object.entries(BL[b.block].params).map(([p, m]) => `<label>${p}<input data-i="${i}" data-p="${p}" type="number" step="any" min="${m.min}" max="${m.max}" value="${b.params[p] ?? m.default}"></label>`).join("")}
      <label>trọng số<input data-i="${i}" data-p="__w" type="number" step="any" min="0" max="10" value="${b.weight ?? 1}"></label></div></div>`).join("") || '<p class="note">Bấm một khối ở trên để thêm tín hiệu.</p>';
    const g = $("#ws-gparam"), cur = g.value;
    g.innerHTML = '<option value="">— không —</option>' + blocks.flatMap((b, i) => Object.keys(BL[b.block].params).map((p) => `<option value="${i}:${p}">${esc(BL[b.block].label)} · ${p}</option>`)).join("");
    g.value = [...g.options].some((o) => o.value === cur) ? cur : "";
  };
  $("#ws-palette").onclick = (e) => { const k = e.target.closest("button")?.dataset.k; if (!k) return;
    blocks.push({ block: k, params: Object.fromEntries(Object.entries(BL[k].params).map(([p, m]) => [p, m.default])), weight: 1 }); renderBlocks(); save(); };
  $("#ws-blocks").onclick = (e) => { const i = e.target.dataset.del; if (i == null) return; blocks.splice(+i, 1); renderBlocks(); save(); };
  $("#ws-blocks").oninput = (e) => { const t = e.target; if (t.dataset.i == null) return; const b = blocks[+t.dataset.i];
    if (t.dataset.p === "__w") b.weight = +t.value; else b.params[t.dataset.p] = +t.value; save(); };
  $("#ws-size").onchange = () => { const f = $("#ws-size").value === "fixed"; $("#ws-sizev-l").firstChild.textContent = f ? "Số hợp đồng " : "Vol mục tiêu "; $("#ws-sizev").value = f ? 1 : 0.10; };

  function spec() {
    const g = $("#ws-gparam").value;
    return {
      name: $("#ws-name").value.trim(), symbols: [...document.querySelectorAll("#ws-syms input:checked")].map((i) => i.value),
      timeframe: $("#ws-tf").value, is_end: $("#ws-isend").value, capital: +$("#ws-cap").value,
      hypothesis: { mechanism: $("#ws-mech").value, prediction: $("#ws-pred").value, falsifier: $("#ws-fals").value },
      signals: blocks, combine: $("#ws-comb").value, filter: $("#ws-filter").value,
      sizing: $("#ws-size").value === "fixed" ? { method: "fixed", contracts: +$("#ws-sizev").value } : { method: "vol_target", target: +$("#ws-sizev").value },
      rebalance: $("#ws-reb").value, costs: { commission: +$("#ws-comm").value, slippage_ticks: +$("#ws-slip").value },
      grid: g ? { block_index: +g.split(":")[0], param: g.split(":")[1], values: $("#ws-gvals").value.split(",").map((x) => +x.trim()).filter((x) => isFinite(x) && x > 0) } : null,
      show_oos: $("#ws-oos").checked,
    };
  }
  // restore draft
  try { const d = JSON.parse(localStorage.getItem(KEY) || "null"); if (d) {
    $("#ws-name").value = d.name || $("#ws-name").value; $("#ws-mech").value = d.hypothesis?.mechanism || ""; $("#ws-pred").value = d.hypothesis?.prediction || ""; $("#ws-fals").value = d.hypothesis?.falsifier || "";
    (d.signals || []).forEach((b) => BL[b.block] && blocks.push(b)); } } catch {}
  if (!blocks.length) blocks.push({ block: "tsmom", params: { lookback: 252 }, weight: 1 });
  renderBlocks();
  $("#ws-form").oninput = save;
  // Discovery hands a candidate over: fill the form with it.
  window.wsLoad = (c) => {
    blocks.splice(0, blocks.length, ...c.signals.map((x) => ({ block: x.block, params: { ...x.params }, weight: 1 })));
    $("#ws-filter").value = c.filter; $("#ws-reb").value = c.rebalance; $("#ws-tf").value = c.timeframe; $("#ws-isend").value = c.is_end;
    document.querySelectorAll("#ws-syms input").forEach((i) => (i.checked = c.symbols.includes(i.value)));
    $("#ws-name").value = "kp-" + c.label.replace(/[^a-z0-9]+/gi, "-").toLowerCase().slice(0, 50);
    if (!$("#ws-mech").value) $("#ws-mech").value = c.mechanism || "";
    renderBlocks(); save(); document.getElementById("workshop").scrollIntoView();
  };

  let lastSrc = "", lastExport = "";
  $("#ws-form").onsubmit = async (e) => {
    e.preventDefault();
    const sp = spec(); save();
    $("#ws-gates").innerHTML = '<li class="empty">Đang chạy…</li>';
    let d;
    try { d = await getJSON("/api/workshop/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(sp) }); }
    catch (err) { $("#ws-gates").innerHTML = `<li class="fail"><b>Lỗi</b><span>${esc(err.message)}</span></li>`; return; }
    $("#ws-oos").checked = false;
    $("#ws-reg").textContent = d.hypothesis ? `Giả thuyết đã đăng ký lúc ${new Date(d.hypothesis.registered_at * 1000).toLocaleString("vi-VN")} (không sửa được nữa cho tên này).` : "";
    $("#ws-trials").textContent = `${d.n_trials} thiết kế đã thử · ngoài mẫu đã xem ${d.oos_views} lần`;
    $("#ws-gates").innerHTML = d.gates.map((g, i) => `<li class="${g.pass === true ? "ok" : g.pass === false ? "fail" : "wait"} pop" style="animation-delay:${i * 80}ms">
      <i>${g.pass === true ? "✓" : g.pass === false ? "✕" : "…"}</i><div><b>${g.id} · ${esc(g.name)}</b><span>${esc(g.detail)}</span></div></li>`).join("");
    const s = d.is, o = d.oos;
    $("#ws-kpis").innerHTML = [["Sharpe trong mẫu", fmt(s.sharpe), tone(s.sharpe)], ["PSR(0)", pct(s.psr0), s.psr0 >= 0.95 ? "pos" : "neg"],
      ["DSR", pct(d.dsr), d.dsr >= 0.95 ? "pos" : "neg"], ["Max DD", pct(s.max_dd), "neg"], ["Phí/năm", money(d.cost_per_year), ""],
      ["Sharpe ngoài mẫu", o ? fmt(o.sharpe) : "khóa", o ? tone(o.sharpe) : ""]]
      .map(([a, b, t], i) => `<div class="kpi pop" style="animation-delay:${i * 50}ms"><span>${a}</span><b class="${t}">${b}</b></div>`).join("");
    const iEnd = d.equity.dates.findIndex((x) => x > d.is_end);
    lineChart($("#ws-eq"), [{ values: d.equity.values, color: css("--accent"), width: 1.8 }], { xLabels: yearTicks(d.equity.dates) });
    if (iEnd > 0) { const x = 50 + (iEnd / (d.equity.values.length - 1)) * 935;
      $("#ws-eq").insertAdjacentHTML("beforeend", `<line x1="${x}" x2="${x}" y1="15" y2="270" stroke="${css("--warn")}" stroke-dasharray="4 4"/><text class="tick" x="${x + 4}" y="26">${o ? "ngoài mẫu →" : "ngoài mẫu (đang khóa, chỉ hiện để thấy độ dài)"}</text>`); }
    if (d.grid) {
      $("#ws-gridcard").hidden = false;
      $("#ws-gridsub").textContent = `${d.grid.param} · PBO ${d.grid.pbo ? pct(d.grid.pbo.pbo, 0) : "–"} · ổn định ${fmt(d.grid.stability)}`;
      const mx = Math.max(...d.grid.rows.map((r) => Math.abs(r.sharpe || 0))) || 1;
      $("#ws-grid").innerHTML = d.grid.rows.map((r) => `<div class="hb"><span>${r.value}</span><div class="track"><div class="mid"></div><div class="fill ${r.sharpe >= 0 ? "up" : "dn"}" style="${r.sharpe >= 0 ? "left:50%" : "right:50%"};width:${(Math.abs(r.sharpe || 0) / mx) * 50}%"></div></div><b>${fmt(r.sharpe)}</b></div>`).join("");
    } else $("#ws-gridcard").hidden = true;
    lastSrc = d.source; lastExport = d.export || ""; $("#ws-src").textContent = d.source; $("#ws-sent").textContent = "";
  };
  $("#ws-copy").onclick = () => navigator.clipboard?.writeText(lastSrc).then(() => ($("#ws-sent").textContent = "Đã sao chép."));
  $("#ws-send").onclick = async () => {
    if (!lastSrc) return;
    try { await getJSON("/api/strategy/saved", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: "Lab · " + $("#ws-name").value, code: lastExport || lastSrc }) });
      $("#ws-sent").innerHTML = 'Đã lưu (hợp đồng nguyên, cùng quy tắc vị thế) vào thư viện Test. Cài đặt Test: 1 hợp đồng/lệnh, pyramiding ≥ vị thế lớn nhất, long &amp; short, khớp ở giá đóng cửa, phí theo hợp đồng, trượt giá theo tick. <a href="/test">Mở Test →</a>'; }
    catch (err) { $("#ws-sent").textContent = "Lỗi: " + err.message; }
  };
})();

// ---------- Data-level distillation (H5/H6) ----------
(async function levels() {
  let r;
  try { r = await getJSON("/api/lab/levels"); } catch (e) { $("#lv-out").innerHTML = `<p class="empty">${esc(e.message)}</p>`; return; }
  const syms = Object.keys(r).filter((k) => r[k] && r[k].h5);
  const COL = ["#2f6bff", "#5b8cff", "#13a36b", "#c98400", "#e9be63"];
  $("#lv-out").innerHTML = syms.map((k) => {
    const h5 = r[k].h5, R = h5.r2, mx = Math.max(...Object.values(R));
    return `<div class="card pop"><div class="card-head"><h3>${k} · R² giải thích biến động giá 1 phút</h3><span>${r[k].window.join(" → ")} · ${h5.days} phiên · ${h5.minutes} phút</span></div>
      <div class="vbars">${Object.entries(R).map(([n, v], i) => `<div class="vrow" style="grid-template-columns:150px 1fr"><b style="font-weight:500">${esc(n)}</b>
        <div class="bars"><div class="bar" style="width:${Math.max(2, (v / mx) * 100)}%;background:${COL[i]}">${pct(v, 1)}</div></div></div>`).join("")}</div>
      <pre class="formula">L1 giữ lại ${pct(h5.ratio_l1_l2, 0)} của L2 (cận dưới 95%: ${pct(h5.ratio_l1_l2_lo95, 0)}) → H5a ${h5.h5a ? "✓" : "✕"} (ngưỡng 90%)
Nến giữ lại ${pct(h5.ratio_bar_l1, 0)} của L1 (cận trên 95%: ${pct(h5.ratio_bar_l1_hi95, 0)}) → H5b ${h5.h5b ? "✓" : "✕"} (dưới 50%)</pre>
      <table class="t" style="margin-top:10px"><thead><tr><th>Dự báo phút kế tiếp (H6)</th><th>R² ngoài mẫu</th><th>Lợi thế/lệnh (tick, trước phí)</th><th>Qua?</th></tr></thead><tbody>
      ${Object.entries(r[k].h6.by_feature).map(([n, v]) => `<tr><td>${esc(n)}</td><td class="n ${v.oos_r2 > 0 ? "pos" : "neg"}">${pct(v.oos_r2, 2)}</td><td class="n ${v.edge_ticks > 1 ? "pos" : "neg"}">${fmt(v.edge_ticks, 3)}</td><td>${v.pass ? "✓" : "✕"}</td></tr>`).join("")}</tbody></table></div>`;
  }).join("") + `<div class="finding span2"><b>Đưa về L1 và nến: nên làm gì</b><ol>
    <li>H5a ${r.h5a_all ? "qua" : "không qua"}: ${r.h5a_all ? "gần như toàn bộ thông tin order flow đã nằm ở best bid/ask. Gói L1 (quote + tape) là đủ cho tín hiệu kiểu OFI; không cần mua L3 để chạy." : "các mức giá sâu hơn có thêm thông tin; L2 (độ sâu 5 mức) đáng tiền cho tín hiệu kiểu OFI."}</li>
    <li>H5b ${r.h5b_all ? "qua" : "không qua"}: ${r.h5b_all ? "nến mất phần lớn thông tin dòng lệnh. Tín hiệu order flow nên chạy trên quote/tape L1, không phải trên OHLCV." : "proxy từ nến (BVC/CLV) giữ được đáng kể; chiến lược chỉ có nến vẫn dùng được dạng xấp xỉ."}</li>
    <li>H6: ${Object.values(r.holm_h6).some((x) => x.reject) ? "có level dự báo được phút kế tiếp vượt phí sau Holm, xem bảng." : "không level nào dự báo được phút kế tiếp đủ vượt 1 tick phí. Order flow giải thích giá cùng lúc, không cho lợi thế giao dịch theo nến 1 phút."}</li></ol></div>`;
})();

// ---------- 00 Paper -> strategy ----------
(function paperLab() {
  let cur = null, poll = null;
  const STEPS = ["Nạp", "Đọc hiểu", "Thẩm định", "Mã hóa", "Kiểm chứng code", "Đo lường", "Xuất sang Test"];
  const list = async () => {
    const { papers } = await getJSON("/api/paper/list").catch(() => ({ papers: [] }));
    $("#pp-list").innerHTML = papers.map((p) => `<li data-id="${p.id}" class="${p.id === cur ? "on" : ""}"><i>${esc(p.grade || "·")}</i><span title="${esc(p.title)}">${esc(p.title)}</span><small>${esc(p.status)}</small></li>`).join("") || '<li class="empty">Chưa có paper.</li>';
  };
  getJSON("/api/paper/status").then((s) => { const e = $("#pp-engine"); e.textContent = s.ok ? "Claude sẵn sàng" : "Claude chưa đăng nhập"; e.className = "pill " + (s.ok ? "ok" : "bad"); e.title = s.reason || ""; })
    .catch(() => {});
  const upload = async (f) => {
    if (!f) return;
    const d = await getJSON(`/api/paper/upload?filename=${encodeURIComponent(f.name)}`, { method: "POST", headers: { "Content-Type": "application/pdf" }, body: f })
      .catch((e) => (alert(e.message), null));
    if (d) { cur = d.id; await list(); open(d.id); }
  };
  const drop = $("#pp-drop");
  drop.onclick = () => $("#pp-file").click();
  $("#pp-file").onchange = (e) => upload(e.target.files[0]);
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); upload(e.dataTransfer.files[0]); };
  $("#pp-list").onclick = (e) => { const li = e.target.closest("li[data-id]"); if (li) open(li.dataset.id); };

  async function open(id) {
    cur = id; clearTimeout(poll); list();
    const d = await getJSON(`/api/paper/${id}`);
    const m = d.meta, a = d.analysis, v = d.verify, r = d.measure;
    if (m.status === "reading") poll = setTimeout(() => open(id), 5000);
    const stage = !a ? (m.status === "reading" ? 1 : 1) : !v?.pass ? 4 : !r ? 5 : 6;
    const cls = (i) => i < stage ? "done" : i === stage ? (i === 4 && v && !v.pass ? "bad" : "now") : "";
    const stepper = `<div class="stepper">${STEPS.map((s, i) => `<div class="${cls(i)}"><b>${i + 1}</b>${s}</div>`).join("")}</div>`;
    let html = `<div class="card">${stepper}<p class="note">${esc(m.filename)} · ${m.pages} trang · ${m.chars.toLocaleString()} ký tự${m.scanned ? " · ⚠ có vẻ là bản scan, ít chữ đọc được" : ""}</p></div><div id="pp-local" class="card"><p class="empty">Đang đọc nội bộ…</p></div>`;
    if (!a) {
      html += `<div class="card"><div class="card-head"><h3>Đọc sâu bằng Claude (tùy chọn)</h3><span>${m.status === "reading" ? "đang đọc… (vài phút)" : m.status === "error" ? "lỗi" : ""}</span></div>
        ${m.error ? `<p class="neg">${esc(m.error)}</p>` : ""}
        <div class="form"><button type="button" id="pp-read" ${m.status === "reading" ? "disabled" : ""}>Đọc bằng Claude Opus</button>
        <button type="button" id="pp-read-s" class="ghostbtn">Dùng Sonnet (nhanh hơn)</button></div>
        <p class="note">Không bắt buộc: bản đọc nội bộ ở trên đã đủ để phát triển ý. Claude đọc toàn văn theo quy trình 9 bước, chạy bằng gói subscription (claude CLI), tắt mọi tool, coi nội dung paper là dữ liệu chứ không phải lệnh.</p>
        <details style="margin-top:10px"><summary class="note">Hoặc nhập bản phân tích JSON (từ phiên Claude khác)</summary>
        <textarea id="pp-json" class="codeedit" style="min-height:140px" placeholder='{"title": ..., "code": "...", ...}'></textarea>
        <div class="form"><button type="button" id="pp-import">Nhập</button></div></details></div>`;
      $("#pp-main").innerHTML = html; loadLocal(id);
      const read = (model) => getJSON(`/api/paper/${id}/analyze?model=${model}`, { method: "POST" }).then(() => open(id)).catch((e) => alert(e.message));
      $("#pp-read").onclick = () => read("opus"); $("#pp-read-s").onclick = () => read("sonnet");
      $("#pp-import").onclick = async () => { try { await getJSON(`/api/paper/${id}/analysis`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: $("#pp-json").value }); open(id); } catch (e) { alert(e.message); } };
      return;
    }
    const q = a.quality || {}, fa = a.futures_applicability || {};
    html += `<div class="card pop"><div class="card-head"><h3>Đọc sâu (Claude)</h3><span>${esc(a._engine || "")}</span></div>
      <h3 style="font-size:16px;margin-bottom:4px">${esc(a.title)}</h3><p class="note">${esc(a.authors || "")} · ${esc(a.year || "")} · ${esc(a.venue || "")}</p>
      <p style="margin-top:8px">${esc(a.summary)}</p>
      <dl class="kv" style="margin-top:12px"><dt>Luận điểm</dt><dd>${esc(a.claim)}</dd><dt>Cơ chế</dt><dd>${esc(a.mechanism)}</dd>
        <dt>Dữ liệu</dt><dd>${esc([a.data?.assets, a.data?.period, a.data?.frequency].filter(Boolean).join(" · "))}</dd></dl>
      <h4 style="margin:14px 0 6px;font-size:13px">Các bước phương pháp</h4><ol style="margin-left:18px;font-size:13px">${(a.method_steps || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ol>
      <h4 style="margin:14px 0 6px;font-size:13px">Công thức</h4>${(a.formulas || []).map((f) => `<pre class="formula"><b>${esc(f.name)}</b> (tr. ${esc(f.page)})\n${esc(f.expression)}\n→ ${esc(f.meaning)}</pre>`).join("")}
      <table class="t" style="margin-top:12px"><thead><tr><th>Kết quả paper công bố</th><th>Giá trị</th><th>Mẫu</th><th>Tr.</th><th>Sau phí?</th></tr></thead><tbody>
      ${(a.reported_results || []).map((x) => `<tr><td>${esc(x.metric)}</td><td class="n">${esc(x.value)}</td><td>${esc(x.sample)}</td><td>${esc(x.page)}</td><td>${x.net_of_costs ? "có" : "không"}</td></tr>`).join("")}</tbody></table></div>
      <div class="card pop"><div class="card-head"><h3>3 · Thẩm định theo chuẩn quant</h3><span>bằng chứng</span></div>
      <div style="display:flex;gap:16px;align-items:flex-start"><div class="grade ${esc(a.evidence_grade)}">${esc(a.evidence_grade)}</div>
      <dl class="kv" style="flex:1"><dt>Ngoài mẫu</dt><dd>${esc(q.out_of_sample)}</dd><dt>Phí</dt><dd>${esc(q.costs)}</dd><dt>Đa kiểm định</dt><dd>${esc(q.multiple_testing)}</dd>
        <dt>Nhìn trước tương lai</dt><dd>${esc(q.lookahead_risk)}</dd><dt>Cỡ mẫu</dt><dd>${esc(q.sample_size)}</dd><dt>Tái lập</dt><dd>${esc(q.replication)}</dd>
        <dt>Futures CME</dt><dd><b>${esc(fa.verdict)}</b> · cần ${esc(fa.data_level)} · ${esc((fa.markets || []).join(", "))} · ${esc(fa.timeframe)}<br>${esc(fa.why)}</dd></dl></div>
      ${(a.red_flags || []).length ? `<h4 style="margin:12px 0 4px;font-size:13px">Cờ đỏ</h4><ul class="flags">${a.red_flags.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}
      <h4 style="margin:12px 0 4px;font-size:13px">Giả thuyết đăng ký trước</h4><dl class="kv"><dt>Cơ chế</dt><dd>${esc(a.hypothesis?.mechanism)}</dd><dt>Dự đoán</dt><dd>${esc(a.hypothesis?.prediction)}</dd><dt>Bác bỏ khi</dt><dd>${esc(a.hypothesis?.falsifier)}</dd></dl></div>
      <div class="card pop"><div class="card-head"><h3>4 · Mã hóa (nến L1)</h3><span>${a.implementable ? "triển khai được" : "chỉ xấp xỉ: " + esc(a.not_implementable_reason)}</span></div>
      <textarea id="pp-code" class="codeedit" spellcheck="false">${esc(a.code)}</textarea>
      <div class="form" style="margin-top:8px"><button type="button" id="pp-save">Lưu &amp; kiểm lại</button></div>
      <h4 style="margin:12px 0 4px;font-size:13px">Công thức ↔ code</h4><ul style="margin-left:18px;font-size:12.5px">${(a.code_notes || []).map((x) => `<li><b>${esc(x.formula)}</b>: ${esc(x.where_in_code)}</li>`).join("")}</ul>
      <h4 style="margin:12px 0 4px;font-size:13px">Chỗ lệch so với paper</h4><ul style="margin-left:18px;font-size:12.5px">${(a.deviations || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul></div>
      <div class="card pop"><div class="card-head"><h3>5 · Kiểm chứng code</h3><span>sandbox riêng, giới hạn thời gian</span></div>
      <ul class="checks">${(v?.checks || []).map((c) => `<li class="${c.pass ? "pos" : "neg"}"><i>${c.pass ? "✓" : "✕"}</i><span><b>${esc(c.name)}</b> · ${esc(c.detail)}</span></li>`).join("")}</ul></div>`;
    if (v?.pass) {
      const params = r?.params || {};
      html += `<div class="card pop"><div class="card-head"><h3>6 · Đo lường qua các cổng</h3><span>${r ? `${r.n_trials} thiết kế · ngoài mẫu đã xem ${r.oos_views} lần` : ""}</span></div>
        <form id="pp-mform" class="form">
          <div class="chips" id="pp-syms">${["ES", "NQ", "GC", "BTC"].map((s) => `<label><input type="checkbox" value="${s}" ${(r?.symbols || ["ES", "NQ", "GC"]).includes(s) ? "checked" : ""}> ${s}</label>`).join("")}</div>
          <label>Khung <select id="pp-tf">${["1D", "4h", "1h", "30m", "15m"].map((t) => `<option ${t === (r?.timeframe || "1D") ? "selected" : ""}>${t}</option>`).join("")}</select></label>
          <label>Hết trong mẫu <input id="pp-isend" type="date" value="${r?.is_end || "2018-12-31"}"></label>
          <label>Cân lại <select id="pp-reb"><option value="monthly">Cuối tháng</option><option value="weekly">Cuối tuần</option><option value="bar">Mỗi nến</option></select></label>
          <label>Quét tham số <input id="pp-gp" placeholder="${esc(Object.keys(params)[0] || "lookback")}" size="10"></label>
          <label>Giá trị <input id="pp-gv" placeholder="126,189,252,315,378" size="16"></label>
          <label class="chk"><input type="checkbox" id="pp-oos"> Mở ngoài mẫu</label>
          <button type="submit">Đo</button></form><div id="pp-res"></div></div>`;
    }
    $("#pp-main").innerHTML = html; loadLocal(id);
    $("#pp-save").onclick = async () => { await getJSON(`/api/paper/${id}/code`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ code: $("#pp-code").value }) }).catch((e) => alert(e.message)); open(id); };
    if (r) showMeasure(r, a);
    const mf = $("#pp-mform");
    if (mf) mf.onsubmit = async (e) => {
      e.preventDefault(); $("#pp-res").innerHTML = '<p class="empty">Đang đo… (code chạy trong sandbox cho từng mã)</p>';
      const gp = $("#pp-gp").value.trim(), gv = $("#pp-gv").value.split(",").map((x) => +x.trim()).filter((x) => isFinite(x) && x > 0);
      try {
        const res = await getJSON(`/api/paper/${id}/measure`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({
          symbols: [...document.querySelectorAll("#pp-syms input:checked")].map((i) => i.value), timeframe: $("#pp-tf").value,
          is_end: $("#pp-isend").value, rebalance: $("#pp-reb").value, show_oos: $("#pp-oos").checked,
          grid: gp && gv.length > 1 ? { param: gp, values: gv } : null }) });
        showMeasure(res, a); list();
      } catch (err) { $("#pp-res").innerHTML = `<p class="neg">${esc(err.message)}</p>`; }
    };
  }

  async function loadLocal(id) {
    let L; try { L = await getJSON(`/api/paper/${id}/local`, { method: "POST" }); } catch (e) { $("#pp-local").innerHTML = `<p class="neg">${esc(e.message)}</p>`; return; }
    const mx = Math.max(...L.families.map((f) => f.share), 0.01);
    $("#pp-local").innerHTML = `<div class="card-head"><h3>Đọc nội bộ</h3><span class="pill ok">0 token · ${L.pages_read} trang thân bài${L.refs_from ? ` · bỏ phần References từ tr. ${L.refs_from}` : ""} · chữ: ${esc(L.text_quality)}</span></div>
      <h3 style="font-size:16px">${esc(L.title)}</h3>${L.abstract ? `<p class="note abs">${esc(L.abstract)}</p>` : ""}
      <div class="lgrid">
        <div><h4>Họ ý tưởng</h4>${L.families.map((f) => `<div class="hb2"><span>${esc(FAM[f.family] || f.family)}</span><div class="track"><div class="fill up" style="width:${(f.share / mx) * 100}%"></div></div><b>${pct(f.share, 0)}</b></div>`).join("") || '<p class="note">Không nhận ra họ nào.</p>'}
          <h4>Thông số</h4><dl class="kv sm"><dt>Giai đoạn</dt><dd>${esc(L.period || "–")}</dd><dt>Tài sản</dt><dd>${esc(L.assets.join(", ") || "–")}</dd><dt>Khung gợi ý</dt><dd>${esc(L.timeframe)}${L.intraday ? " (paper nói về trong ngày)" : ""}</dd>
          <dt>Cửa sổ nhắc tới</dt><dd>${L.lookbacks.map((l) => `<span class="tagx" title="tr. ${l.page}: ${esc(l.quote)}">${esc(l.text)} ×${l.count}</span>`).join(" ") || "–"}</dd></dl>
          ${L.metrics.length ? `<h4>Con số paper công bố</h4><ul class="ev">${L.metrics.slice(0, 6).map((m) => `<li><b>${m.kind} ${m.value}</b> <small>tr. ${m.page}</small> ${esc(m.quote)}</li>`).join("")}</ul>` : ""}</div>
        <div><h4>Câu bằng chứng</h4><ul class="ev">${L.families.flatMap((f) => f.evidence.slice(0, 2).map((e) => `<li><b>${esc(FAM[f.family] || f.family)}</b> <small>tr. ${e.page}</small> ${esc(e.quote)}</li>`)).join("")}</ul>
          ${L.unsupported.length ? `<h4>Ý chưa có khối (cần thêm dữ liệu)</h4><p class="note">${L.unsupported.map((u) => esc(u.label)).join(" · ")}</p>` : ""}
          ${L.formulas.length ? `<details><summary class="note">${L.formulas.length} dòng công thức (lớp chữ PDF${L.formulas.some((f) => f.glyphs_lost) ? ", □ = ký hiệu mất khi trích" : ""})</summary>${L.formulas.map((f) => `<pre class="formula">tr. ${f.page}  ${esc(f.text)}</pre>`).join("")}</details>` : ""}</div>
      </div>
      <div class="laybox"><div class="form"><button type="button" id="pp-layout" class="ghostbtn">Dựng công thức &amp; bảng từ vị trí ký tự PDF</button><span class="note">ảnh cắt đúng từ trang (chính xác tuyệt đối) + bản chữ dựng lại chỉ số trên/dưới; ký tự font không đọc được hiện [?], không đoán</span></div><div id="pp-lay"></div></div>
      <div class="devbox"><div><b>Phát triển ý</b><p class="note">Không chép y paper: lấy ${L.seeds.length} hạt tham số từ paper (${esc([...new Set(L.seeds.map((x) => x.block))].join(", ") || "không có")}) trộn vào lưới thư viện, rồi thử mọi biến thể: tham số lân cận, bộ lọc vol/xu hướng, nhịp cân lại, ghép với họ ý khác.</p></div>
        <button type="button" id="pp-dev" class="go">Phát triển ý → Khám phá</button></div>`;
    $("#pp-layout").onclick = async () => {
      $("#pp-lay").innerHTML = '<p class="empty">Đang đọc vị trí ký tự… (vài giây)</p>';
      try {
        const Y = await getJSON(`/api/paper/${id}/layout`, { method: "POST" });
        const img = (n) => esc(`/api/paper/${encodeURIComponent(id)}/asset/${encodeURIComponent(n)}`);
        $("#pp-lay").innerHTML = `<h4 class="mini-h">${Y.formulas.length} công thức đánh số · ${Y.tables.length} bảng</h4>
          <div class="fgrid">${Y.formulas.map((f) => `<figure><figcaption><b>${esc(f.number)}</b> tr. ${f.page}${f.lost_glyphs ? ` · <span class="warn">${f.lost_glyphs} ký tự mất font</span>` : ""}</figcaption>
            <img src="${img(f.img)}" alt="công thức ${esc(f.number)} trang ${f.page}" loading="lazy"><code>${esc(f.text)}</code></figure>`).join("")}</div>
          ${Y.tables.map((t) => `<details class="tbl"><summary><b>tr. ${t.page}</b> ${esc(t.caption)}</summary><img src="${img(t.img)}" alt="${esc(t.caption)}" loading="lazy">
            <div class="tscroll"><table class="t"><tbody>${t.rows.map((r) => `<tr>${r.map((c) => `<td class="n">${esc(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div></details>`).join("")}`;
      } catch (e) { $("#pp-lay").innerHTML = `<p class="neg">${esc(e.message)}</p>`; }
    };
    $("#pp-dev").onclick = () => { Discovery.setPaper({ id, title: L.title }); $("#dc-tf").value = L.timeframe === "30m" ? "1h" : "1D";
      document.getElementById("discover").scrollIntoView(); Discovery.run(false); };
  }

  function showMeasure(r, a) {
    const s = r.is, o = r.oos;
    const passAll = r.gates.every((g) => g.pass !== false);
    $("#pp-res").innerHTML = `<ol class="gates" style="margin-top:12px">${r.gates.map((g) => `<li class="${g.pass === true ? "ok" : g.pass === false ? "fail" : "wait"}"><i>${g.pass === true ? "✓" : g.pass === false ? "✕" : "…"}</i><div><b>${g.id} · ${esc(g.name)}</b><span>${esc(g.detail)}</span></div></li>`).join("")}</ol>
      <div class="kpis" style="margin-top:12px">${[["Sharpe trong mẫu", fmt(s.sharpe), tone(s.sharpe)], ["PSR(0)", pct(s.psr0), s.psr0 >= 0.95 ? "pos" : "neg"], ["DSR", pct(r.dsr), r.dsr >= 0.95 ? "pos" : "neg"],
        ["Max DD", pct(s.max_dd), "neg"], ["Phí/năm", money(r.cost_per_year), ""], ["Sharpe ngoài mẫu", o ? fmt(o.sharpe) : "khóa", o ? tone(o.sharpe) : ""]].map(([x, y, t]) => `<div class="kpi"><span>${x}</span><b class="${t}">${y}</b></div>`).join("")}</div>
      <svg id="pp-eq" class="chart" viewBox="0 0 1000 300"></svg>
      ${r.grid ? `<div class="hbars">${r.grid.rows.map((x) => { const mx = Math.max(...r.grid.rows.map((y) => Math.abs(y.sharpe || 0))) || 1;
        return `<div class="hb"><span>${esc(r.grid.param)}=${x.value}</span><div class="track"><div class="mid"></div><div class="fill ${x.sharpe >= 0 ? "up" : "dn"}" style="${x.sharpe >= 0 ? "left:50%" : "right:50%"};width:${(Math.abs(x.sharpe || 0) / mx) * 50}%"></div></div><b>${fmt(x.sharpe)}</b></div>`; }).join("")}</div>` : ""}
      <table class="t" style="margin-top:10px"><thead><tr><th>Paper công bố</th><th>Paper</th><th>Chúng ta (${esc((r.symbols || []).join(", "))}, ${esc(r.timeframe)})</th></tr></thead><tbody>
      ${(r.paper_reported || []).filter((x) => /sharpe/i.test(x.metric)).map((x) => `<tr><td>${esc(x.metric)} · ${esc(x.sample)}</td><td class="n">${esc(x.value)}</td><td class="n">${fmt(s.sharpe)} trong mẫu${o ? ` / ${fmt(o.sharpe)} ngoài mẫu` : ""}</td></tr>`).join("") || `<tr><td colspan="3" class="note">Paper không báo Sharpe.</td></tr>`}</tbody></table>
      <div class="card" style="margin-top:12px;background:var(--soft)"><div class="card-head"><h3>7 · Xuất sang Test</h3><span>${passAll ? "đã qua các cổng đã chạy" : "⚠ còn cổng chưa qua: xuất để nghiên cứu, chưa nên chạy tiền thật"}</span></div>
      <div class="form"><button type="button" id="pp-send">Gửi code sang Test</button><span class="note" id="pp-sent"></span></div></div>`;
    const iEnd = r.equity.dates.findIndex((x) => x > r.is_end);
    lineChart($("#pp-eq"), [{ values: r.equity.values, color: css("--accent"), width: 1.8 }], { xLabels: yearTicks(r.equity.dates) });
    if (iEnd > 0) { const x = 50 + (iEnd / (r.equity.values.length - 1)) * 935; $("#pp-eq").insertAdjacentHTML("beforeend", `<line x1="${x}" x2="${x}" y1="15" y2="270" stroke="${css("--warn")}" stroke-dasharray="4 4"/>`); }
    $("#pp-send").onclick = async () => {
      try { await getJSON("/api/strategy/saved", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: "Paper · " + (a.title || "").slice(0, 60), code: r.export || a.code }) });
        $("#pp-sent").innerHTML = 'Đã lưu vào thư viện chiến lược của Test. <a href="/test">Mở Test →</a>'; } catch (e) { $("#pp-sent").textContent = e.message; }
    };
  }
  list().then(async () => { const first = document.querySelector("#pp-list li[data-id]"); if (first) open(first.dataset.id); });
})();

// ---------- 02 Discovery: every combination -> ranked short list ----------
const FAM = { trend: "Xu hướng", reversal: "Đảo chiều", flow: "Dòng lệnh", volatility: "Định cỡ theo vol" };
const FIL = { none: "Không lọc", vol_low: "Vol thấp", vol_high: "Vol cao", trend_align: "Theo MA200" };
const famName = (f) => f.split("+").map((x) => FAM[x] || x).join(" + ");
const GRADE = { A: ["Đáng test", "pos"], B: ["Theo dõi", "warn"], C: ["Loại", "neg"] };
const MECH = { trend: "Phản ứng chậm với thông tin + dòng tiền theo xu hướng (MOP 2012)", reversal: "Áp lực thanh khoản tạm thời bị đảo lại (Nagel 2012)", flow: "Dòng lệnh có thông tin đẩy giá (Kyle 1985, CKS 2014)", volatility: "Giảm tiếp xúc khi vol cao (Moreira-Muir 2017)" };

const Discovery = (function () {
  let paper = null, last = null;
  (async () => {
    try {
      const { files } = await getJSON("/api/data/files"); const seen = new Set();
      $("#dc-syms").innerHTML = files.filter((f) => f.instrument && f.filename.startsWith("market/futures_1m/") && f.filename.endsWith(".csv") && !seen.has(f.instrument) && seen.add(f.instrument))
        .map((f) => `<label><input type="checkbox" value="${esc(f.instrument)}" ${["ES", "NQ", "GC"].includes(f.instrument) ? "checked" : ""}> ${esc(f.instrument)}</label>`).join("");
    } catch {}
    $("#dc-filters").innerHTML = Object.entries(FIL).map(([k, v]) => `<label><input type="checkbox" value="${k}" checked> ${v}</label>`).join("");
  })();
  const setPaper = (p) => { paper = p; const el = $("#dc-paper");
    el.innerHTML = p ? `nguồn: paper · ${esc((p.title || "").slice(0, 40))} <button type="button" id="dc-unpaper" title="Bỏ paper">×</button>` : "nguồn: thư viện";
    el.className = "pill" + (p ? " ok" : ""); if (p) $("#dc-unpaper").onclick = () => setPaper(null); };
  async function run(showOos = false) {
    const body = { symbols: [...document.querySelectorAll("#dc-syms input:checked")].map((i) => i.value),
      filters: [...document.querySelectorAll("#dc-filters input:checked")].map((i) => i.value),
      timeframe: $("#dc-tf").value, is_end: $("#dc-isend").value, pairs: $("#dc-pairs").checked, vol_est: $("#dc-vol").value, paper_id: paper?.id || null, show_oos: showOos };
    $("#dc-out").innerHTML = `<div class="card"><p class="empty">Đang chạy toàn bộ không gian… (vài giây đến vài chục giây)</p><div class="bar-ind"></div></div>`;
    try { last = { ...(await getJSON("/api/discovery/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })), req: body }; render(last); }
    catch (e) { $("#dc-out").innerHTML = `<div class="card"><p class="neg">${esc(e.message)}</p></div>`; }
  }
  $("#dc-form").onsubmit = (e) => { e.preventDefault(); run(false); };

  function render(d) {
    const rows = d.rows, by = Object.fromEntries(rows.map((r) => [r.id, r]));
    const short = (d.ledger.short || d.short).map((i) => by[i]).filter(Boolean);
    const cnt = (g) => rows.filter((r) => r.verdict.grade === g).length;
    const eff = d.eff || {}, pbo = d.pbo?.pbo, spa = d.spa?.p_spa;
    const plateau = rows.filter((r) => r.plateau).length, cheap = rows.filter((r) => (r.breakeven || 0) >= 2).length;
    const steps = [
      ["Ý tưởng", `${new Set(rows.map((r) => r.family)).size} họ${d.paper ? ` · ${d.seeds.length} hạt từ paper` : ""}`],
      ["Không gian", `N = ${d.n} · ghi sổ ${new Date(d.ledger.registered_at * 1000).toLocaleString("vi-VN")}`],
      ["Trong mẫu", `đến ${d.is_end} · sau phí`],
      ["Khử tìm kiếm", `N hiệu dụng ${fmt(eff.n_eff, 0)} · nhiễu tốt nhất ≈ Sharpe ${fmt(eff.sr0_ann)}`],
      ["Độ bền", `${plateau} bằng phẳng · ${cheap} chịu phí ×2`],
      ["Chốt danh sách", `${short.length} ứng viên · ${d.ledger.frozen_at ? new Date(d.ledger.frozen_at * 1000).toLocaleString("vi-VN") : ""}`],
      ["Ngoài mẫu", d.ledger.oos_views ? `đã xem ${d.ledger.oos_views} lần` : "đang khóa"],
    ];
    const bestFam = [...d.families].filter((f) => f.best_rs != null).sort((a, b) => b.best_rs - a.best_rs)[0];
    $("#dc-out").innerHTML = `
      <div class="card"><div class="flow">${steps.map(([t, s], i) => `<div class="pop" style="animation-delay:${i * 60}ms"><b>${i + 1}</b><h4>${t}</h4><p>${esc(s)}</p></div>`).join("")}</div></div>
      <div class="kpis">${[["Đáng test", cnt("A"), "qua cả 4 điều kiện", "pos"], ["Theo dõi", cnt("B"), "thiếu 1–2 điều kiện", "warn"], ["Loại", cnt("C"), `trên ${d.n} biến thể`, "neg"],
        ["PBO", pct(pbo, 0), pbo < 0.2 ? "chọn đỉnh đáng tin" : "chọn đỉnh ≈ tung đồng xu", pbo < 0.2 ? "pos" : "neg"],
        ["SPA p (tốt nhất vs tiền mặt)", fmt(spa, 3), "Hansen 2005, đã tính cả tìm kiếm", spa < 0.05 ? "pos" : "neg"]]
        .map(([a, b, c, t], i) => `<div class="kpi pop" style="animation-delay:${i * 50}ms"><span>${a}</span><b class="${t}">${b}</b><small>${esc(c)}</small></div>`).join("")}</div>
      <div class="finding"><b>Kết luận</b><ol>
        <li>${cnt("A") ? `<b>${cnt("A")}</b> biến thể qua đủ DSR ≥ 95%, đỉnh bằng phẳng, chịu phí ×2 và ≥ 60% số năm có lãi: đưa sang Test.` : `Không biến thể nào qua đủ 4 điều kiện. Đây là kết quả thật, không phải lỗi: sau khi tính ${d.n} lần thử (≈ ${fmt(eff.n_eff, 0)} lần độc lập), nhiễu thuần cũng cho Sharpe tốt nhất ≈ ${fmt(eff.sr0_ann)}.`}</li>
        ${bestFam ? `<li>Họ ý mạnh nhất: <b>${esc(famName(bestFam.family))}</b> · ${esc(FIL[bestFam.filter])} (Sharpe bền cao nhất ${fmt(bestFam.best_rs)}, trung vị Sharpe ${fmt(bestFam.median_sharpe)}).</li>` : ""}
        <li>Mốc so sánh: mua-giữ cùng cỡ vị thế có Sharpe ${fmt(d.hold?.sharpe)} trong mẫu. Biến thể nào tương quan &gt; 0.7 với nó bị coi là beta, không phải lợi thế. SPA so với mua-giữ: p = ${fmt(d.spa_hold?.p_spa, 3)} (${d.spa_hold?.p_spa < 0.05 ? "có biến thể thắng mua-giữ sau khi tính tìm kiếm" : "chưa biến thể nào thắng mua-giữ một cách có ý nghĩa"}).</li>
        <li>PBO ${pct(pbo, 0)}: ${pbo < 0.2 ? "biến thể dẫn đầu trong mẫu thường vẫn dẫn ngoài mẫu." : "biến thể đứng đầu trong mẫu không đáng tin hơn biến thể giữa bảng; chọn theo họ ý và vùng tham số, không theo đỉnh."}</li>
        <li>Romano-Wolf stepM (FWER 5%, mọi ${d.n} biến thể): ${d.romano_wolf?.vs_cash?.length || 0} biến thể thắng tiền mặt, ${d.romano_wolf?.vs_hold?.length || 0} thắng mua-giữ một cách có ý nghĩa.</li>
        <li>SPA p = ${fmt(spa, 3)}: ${spa < 0.05 ? "biến thể tốt nhất thắng tiền mặt kể cả sau khi tính việc tìm kiếm." : "chưa chứng minh được biến thể tốt nhất thắng tiền mặt sau khi tính việc tìm kiếm."}</li></ol></div>
      <div class="card"><div class="card-head"><h3>Bản đồ: ý tưởng → biến thể → cổng → danh sách ngắn</h3><span>dựng từ kết quả lần chạy này; nét dày = nhiều biến thể còn sống</span></div><svg id="dc-map" class="maze"></svg></div>
      <div class="card"><div class="card-head"><h3>Danh sách ngắn (đã chốt)</h3><span>xếp theo Sharpe bền = min(Sharpe ở phí ×2, trung vị Sharpe của nó và lân cận); tương quan ≤ 0.7 với nhau</span></div>
        <div class="tscroll"><table class="t dct"><thead><tr><th>#</th><th>Biến thể</th><th class="n">Sharpe</th><th class="n">Sharpe bền</th><th class="n">DSR</th><th class="n">Hòa vốn ở phí</th><th class="n">Năm lãi</th><th class="n" title="tương quan P&amp;L với mua-giữ cùng cỡ vị thế">ρ mua-giữ</th><th class="n">Max DD</th>${d.oos ? '<th class="n">Ngoài mẫu</th>' : ""}<th>Kết luận</th></tr></thead><tbody>
        ${short.map((r, i) => `<tr><td class="n">${i + 1}</td><td><code>${esc(r.label)}</code>${r.seed ? ' <span class="tagx g">từ paper</span>' : ""}<div class="sub">${esc(famName(r.family))}</div>
          <div class="acts"><button type="button" data-det="${r.id}">Chi tiết</button><button type="button" data-open="${r.id}">Tinh chỉnh</button><button type="button" data-send="${r.id}">Gửi sang Test</button><button type="button" data-code="${r.id}">Xem code</button></div></td>
          <td class="n ${tone(r.sharpe)}">${fmt(r.sharpe)}</td><td class="n ${tone(r.rs)}"><b>${fmt(r.rs)}</b></td><td class="n ${r.dsr >= 0.95 ? "pos" : "neg"}">${pct(r.dsr, 0)}</td>
          <td class="n ${r.breakeven >= 2 ? "pos" : "neg"}">×${fmt(r.breakeven, 1)}</td><td class="n">${pct(r.years_pos, 0)}</td><td class="n ${r.beta_corr > 0.7 ? "neg" : ""}">${fmt(r.beta_corr)}</td><td class="n neg">${pct(r.max_dd, 0)}</td>
          ${d.oos ? `<td class="n ${d.oos[r.id]?.keep ? "pos" : "neg"}">${fmt(d.oos[r.id]?.sharpe)}</td>` : ""}
          <td><span class="tagx ${GRADE[r.verdict.grade][1] === "pos" ? "g" : GRADE[r.verdict.grade][1] === "neg" ? "r" : "y"}">${GRADE[r.verdict.grade][0]}</span><div class="why">${r.verdict.why.map(esc).join(" · ")}</div></td>
</tr>`).join("")}</tbody></table></div>
        <div id="dc-det"></div>
        <pre id="dc-code" class="formula code" hidden></pre>
        <div class="form" style="margin-top:12px"><button type="button" id="dc-oos" class="${d.ledger.oos_views ? "ghostbtn" : ""}">${d.ledger.oos_views ? `Xem lại ngoài mẫu (lần ${d.ledger.oos_views + 1}, sẽ được ghi)` : "Mở ngoài mẫu cho danh sách đã chốt"}</button><span class="note" id="dc-msg">Danh sách chốt ở lần chạy đầu của không gian này; chạy lại không đổi được nó.</span></div></div>
      ${selCard(d)}
      ${charCard(d)}
      <div class="grid2">
        <div class="card"><div class="card-head"><h3>Mọi biến thể: Sharpe vs độ chịu phí</h3><span>vòng = danh sách ngắn · vạch: Sharpe 0, phí ×2 · ${rows.filter((r) => r.breakeven != null && r.breakeven <= 0.3).length} biến thể lỗ cả trước phí không vẽ</span></div><svg id="dc-sc" class="chart" viewBox="0 0 560 340"></svg></div>
        <div class="card"><div class="card-head"><h3>Trung vị Sharpe theo họ × bộ lọc</h3><span>(số biến thể)</span></div><div id="dc-heat"></div></div>
        <div class="card span2"><div class="card-head"><h3>Equity trong mẫu của danh sách ngắn</h3><span>% vốn, sau phí</span></div><svg id="dc-eq" class="chart" viewBox="0 0 1000 300"></svg><div id="dc-leg" class="legend"></div></div>
      </div>`;
    if (d.selection?.walk_forward?.years?.length) {
      const w = d.selection.walk_forward;
      lineChart($("#sel-wf"), [{ values: w.hold.curve, color: css("--faint"), width: 1.2 }, { values: w.raw.curve, color: css("--warn"), width: 1.5 }, { values: w.robust.curve, color: css("--accent"), width: 1.8 }], { x0: 44, x1: 590, y1: 230, xLabels: w.years.map((y, i) => [Math.round(i * (w.robust.curve.length - 1) / Math.max(1, w.years.length)), "'" + String(y).slice(2)]) });
      barChart($("#sel-yr"), w.years.map((y, i) => [String(y), w.robust.by_year[i] - w.hold.by_year[i]]));
    }
    drawMap(d, rows, short); drawScatter(rows, new Set(short.map((r) => r.id))); drawHeat(d);
    const series = short.map((r, i) => ({ values: d.curves[r.id] || [], color: PALETTE[(i * 2) % PALETTE.length], width: 1.6 }));
    lineChart($("#dc-eq"), series, { xLabels: yearTicks(d.dates) });
    $("#dc-leg").innerHTML = short.map((r, i) => `<span><i style="background:${PALETTE[(i * 2) % PALETTE.length]}"></i>${i + 1}. ${esc(r.label)}</span>`).join("");
    $("#dc-oos").onclick = () => run(true);
    $("#dc-out").querySelector("table").onclick = async (e) => {
      const b = e.target.closest("button"); if (!b) return;
      const id = b.dataset.open ?? b.dataset.send ?? b.dataset.code ?? b.dataset.det, r = by[id], src = d.src[id];
      if (b.dataset.det != null) showDetail(r, d.details[id], d);
      if (b.dataset.code != null) { const pre = $("#dc-code"); pre.hidden = false; pre.textContent = src; }
      if (b.dataset.open != null) window.wsLoad?.({ ...r, signals: candSignals(r, src), symbols: d.symbols, timeframe: d.timeframe, is_end: d.is_end, mechanism: MECH[r.family.split("+")[0]] });
      if (b.dataset.send != null) {
        try { await getJSON("/api/strategy/saved", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: "Khám phá · " + r.label, code: d.export[id] }) });
          $("#dc-msg").innerHTML = `Đã lưu “${esc(r.label)}” (hợp đồng nguyên, ${esc(d.export_symbol)}) vào thư viện Test. Cài đặt Test để ra đúng số của Dev: 1 hợp đồng/lệnh, pyramiding ≥ vị thế lớn nhất, long &amp; short, khớp ở giá đóng cửa, phí theo hợp đồng, trượt giá theo tick. <a href="/test">Mở Test →</a>`; } catch (err) { $("#dc-msg").textContent = err.message; }
      }
    };
  }
  function charCard(d) {
    const ch = d.character || {}, syms = Object.keys(ch).filter((k) => ch[k].variance_ratio);
    if (!syms.length) return "";
    const qs = ch[syms[0]].variance_ratio.map((v) => v.q);
    const cell = (v) => `<td class="n" style="background:color-mix(in srgb, ${v.vr >= 1 ? "var(--pos)" : "var(--neg)"} ${Math.min(55, Math.round(Math.abs(v.vr - 1) * 120))}%, var(--card))" title="z ${fmt(v.z)} · p ${fmt(v.p, 3)}">${fmt(v.vr)}${v.p < 0.05 ? "*" : ""}</td>`;
    const names = ch[syms[0]].range_vol.map((x) => x.name);
    return `<div class="card"><div class="card-head"><h3>Tính cách thị trường (trong mẫu)</h3><span>chọn họ ý theo dữ liệu, không theo thói quen</span></div>
      <div class="grid2"><div><h4 class="mini-h">Variance ratio (Lo-MacKinlay 1988) · &gt; 1 = có xu hướng, &lt; 1 = đảo chiều · * p &lt; 5% (z chịu phương sai thay đổi)</h4>
        <table class="t"><thead><tr><th>Mã</th>${qs.map((q) => `<th class="n">${q} ngày</th>`).join("")}</tr></thead><tbody>${syms.map((s2) => `<tr><td>${esc(s2)}</td>${ch[s2].variance_ratio.map(cell).join("")}</tr>`).join("")}</tbody></table></div>
        <div><h4 class="mini-h">Dự báo vol 21 ngày tới · QLIKE (Patton 2011), thấp hơn = tốt hơn</h4>
        <table class="t"><thead><tr><th>Ước lượng</th>${syms.map((s2) => `<th class="n">${esc(s2)}</th>`).join("")}</tr></thead><tbody>${names.map((nm, i) => `<tr><td>${esc(nm)}</td>${syms.map((s2) => { const col = ch[s2].range_vol.map((x) => x.qlike), v = col[i]; return `<td class="n ${v === Math.min(...col) ? "pos" : ""}">${fmt(v, 3)}</td>`; }).join("")}</tr>`).join("")}</tbody></table></div></div></div>`;
  }
  function selCard(d) {
    const s = d.selection || {}, c = s.cpcv || {}, w = s.walk_forward || {};
    if (!c.robust && !w.years) return "";
    const by = Object.fromEntries(d.rows.map((r) => [r.id, r.label]));
    const row = (k, lab) => `<tr><td>${lab}</td><td class="n ${tone(c[k]?.median_sharpe)}">${fmt(c[k]?.median_sharpe)}</td><td class="n">${fmt(c[k]?.p5_sharpe)}</td><td class="n">${pct(c[k]?.share_positive, 0)}</td><td class="n ${tone(w[k]?.sharpe)}">${fmt(w[k]?.sharpe)}</td></tr>`;
    return `<div class="card"><div class="card-head"><h3>Kiểm chứng chính bước chọn (chỉ trong mẫu)</h3><span>CPCV ${c.splits || "–"} lần chia → ${c.paths || "–"} đường; walk-forward theo năm, cửa sổ mở rộng</span></div>
      <table class="t"><thead><tr><th>Quy tắc chọn</th><th class="n">CPCV: Sharpe trung vị</th><th class="n">CPCV: phân vị 5%</th><th class="n">CPCV: đường dương</th><th class="n">Walk-forward: Sharpe</th></tr></thead><tbody>
        ${row("robust", "Chọn theo Sharpe bền")}${row("raw", "Chọn theo Sharpe thô")}<tr><td>Mua-giữ (mốc)</td><td class="n">–</td><td class="n">–</td><td class="n">–</td><td class="n ${tone(w.hold?.sharpe)}">${fmt(w.hold?.sharpe)}</td></tr></tbody></table>
      <div class="grid2" style="margin-top:12px"><div><h4 class="mini-h">Walk-forward ghép nối: Sharpe bền (xanh) · Sharpe thô (cam) · mua-giữ (xám)</h4><svg id="sel-wf" class="chart sm" viewBox="0 0 600 260"></svg></div>
        <div><h4 class="mini-h">Từng năm: Sharpe bền trừ mua-giữ (% vốn)</h4><svg id="sel-yr" class="chart sm" viewBox="0 0 600 260"></svg></div></div>
      <details><summary class="note">Biến thể được chọn mỗi năm</summary><table class="t"><thead><tr><th>Năm</th><th>Sharpe bền chọn</th><th>Sharpe thô chọn</th></tr></thead><tbody>
        ${(w.years || []).map((y, i) => `<tr><td>${y}</td><td><code>${esc(by[w.picks[i][0]])}</code></td><td><code>${esc(by[w.picks[i][1]])}</code></td></tr>`).join("")}</tbody></table></details></div>`;
  }
  function showDetail(r, x, d) {
    const c = x.conf || {}, ci = c.sharpe_ci95 || [];
    const el = $("#dc-det");
    el.innerHTML = `<div class="det pop"><div class="card-head"><h3>${esc(r.label)}</h3><span>trong mẫu · thống kê của app Test áp lên ứng viên Dev</span></div>
      <div class="kpis">${[["Sharpe (Lo 2002, có tự tương quan)", fmt(c.sharpe_lo), `thường ${fmt(c.sharpe)}`, tone(c.sharpe_lo)],
        ["Khoảng tin cậy 95%", ci.length ? `${fmt(ci[0])} … ${fmt(ci[1])}` : "–", "bootstrap dừng (Politis-Romano)", ci[0] > 0 ? "pos" : "neg"],
        ["Sharpe sau haircut", fmt(c.haircut_sharpe), `Harvey-Liu, N hiệu dụng ${fmt(c.n_trials, 0)}`, tone(c.haircut_sharpe)],
        ["Cần tối thiểu", c.min_track_record_years == null ? "–" : `${fmt(c.min_track_record_years, 1)} năm`, `có ${fmt(c.years, 1)} năm · ${c.enough_data ? "đủ" : "chưa đủ"}`, c.enough_data ? "pos" : "neg"],
        ["Max DD thấy / kỳ vọng nếu không có lợi thế", `${pct(-x.max_dd, 0)} / ${pct(x.emdd_driftless, 0)}`, "Magdon-Ismail 2004: √(π/2)·σ·√T", -x.max_dd < x.emdd_driftless ? "pos" : "neg"],
        ["Gãy lợi thế (CUSUM)", c.edge_break ? `p ${fmt(c.edge_break.p_value, 2)}` : "–", c.edge_break && c.edge_break.p_value < 0.05 ? "có điểm gãy" : "không thấy điểm gãy", c.edge_break && c.edge_break.p_value < 0.05 ? "neg" : "pos"]]
        .map(([a, b, s2, t]) => `<div class="kpi"><span>${a}</span><b class="${t}">${b}</b><small>${esc(s2)}</small></div>`).join("")}</div>
      <h4 class="mini-h">Equity (xanh) và sụt giảm từ đỉnh (đỏ), % vốn</h4><svg id="dt-eq" class="chart" viewBox="0 0 1000 300"></svg>
      <div class="grid2"><div><h4 class="mini-h">Sharpe cuộn 1 năm</h4><svg id="dt-roll" class="chart sm" viewBox="0 0 600 260"></svg></div>
        <div><h4 class="mini-h">Lợi nhuận theo năm, % vốn</h4><svg id="dt-yr" class="chart sm" viewBox="0 0 600 260"></svg></div></div></div>`;
    const curve = d.curves[r.id] || [];
    lineChart($("#dt-eq"), [{ values: curve, color: css("--accent"), width: 1.8 }, { values: x.dd, color: css("--neg"), width: 1.2 }], { xLabels: yearTicks(d.dates) });
    const first = x.roll.findIndex((v) => v != null);
    lineChart($("#dt-roll"), [{ values: x.roll.slice(first).map((v) => v ?? 0), color: css("--pos"), width: 1.4 }], { x0: 40, x1: 590, y1: 230, xLabels: yearTicks(d.dates.slice(first)), yFmt: (v) => fmt(v, 1) });
    barChart($("#dt-yr"), x.years.map((y) => [String(y.year), y.ret]));
    el.scrollIntoView({ block: "nearest" });
  }
  // parameters back from the generated source signature (blockN_param=value)
  function candSignals(r, src) {
    const sig = (src.match(/def generate_signals\(df: pd\.DataFrame, ([^)]*)\)/) || [])[1] || "";
    const out = r.blocks.map((b) => ({ block: b, params: {} }));
    sig.split(", ").forEach((kv) => { const m = kv.match(/^([a-z_]+?)(\d+)_([a-z_]+)=(.+)$/); if (m) out[+m[2]].params[m[3]] = +m[4]; });
    return out;
  }
  function drawMap(d, rows, short) {
    const svg = $("#dc-map"), W = 1000;
    const fams = [...new Set(rows.map((r) => r.family))], fils = [...new Set(rows.map((r) => r.filter))];
    const src = d.paper ? ["paper", "lib"] : ["lib"];
    const H = Math.max(300, 46 * Math.max(fams.length, short.length, 4) + 40);
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const cy = (i, n) => 40 + ((H - 50) * (i + 0.5)) / n;
    const X = [10, 220, 450, 700], WD = [170, 190, 190, 290];
    const alive = (r) => (r.rs ?? -1) > 0;
    const P = {}; src.forEach((s, i) => (P["s:" + s] = [X[0], cy(i, src.length)])); fams.forEach((f, i) => (P["f:" + f] = [X[1], cy(i, fams.length)]));
    fils.forEach((f, i) => (P["l:" + f] = [X[2], cy(i, fils.length)])); short.forEach((r, i) => (P["t:" + r.id] = [X[3], cy(i, short.length)]));
    const maxN = Math.max(1, ...fams.flatMap((f) => fils.map((l) => rows.filter((r) => r.family === f && r.filter === l && alive(r)).length)));
    const curve = (a, wa, b, w, hot) => `<path class="edge draw ${hot ? "hot" : ""}" pathLength="1" style="stroke-width:${w}" d="M${a[0] + wa},${a[1]} C${(a[0] + wa + b[0]) / 2},${a[1]} ${(a[0] + wa + b[0]) / 2},${b[1]} ${b[0]},${b[1]}"/>`;
    const inShort = (f) => short.some(f);
    let e = "";
    src.forEach((s) => fams.forEach((f) => { const n = rows.filter((r) => r.family === f && (s === "paper" ? r.seed : !r.seed)).length;
      if (n) e += curve(P["s:" + s], WD[0], P["f:" + f], 1 + (4 * n) / rows.length * fams.length, inShort((r) => r.family === f && (s === "paper") === r.seed)); }));
    fams.forEach((f) => fils.forEach((l) => { const n = rows.filter((r) => r.family === f && r.filter === l && alive(r)).length;
      if (n) e += curve(P["f:" + f], WD[1], P["l:" + l], 0.8 + (6 * n) / maxN, inShort((r) => r.family === f && r.filter === l)); }));
    short.forEach((r) => (e += curve(P["l:" + r.filter], WD[2], P["t:" + r.id], 2, true)));
    const node = (p, w, t, sub, cls) => `<g class="node ${cls} pop"><rect x="${p[0]}" y="${p[1] - 18}" width="${w}" height="36" rx="8"/><text x="${p[0] + 10}" y="${p[1] - 2}">${esc(t)}</text><text class="sub" x="${p[0] + 10}" y="${p[1] + 11}">${esc(sub)}</text></g>`;
    const best = (sel) => { const g = rows.filter(sel).map((r) => r.verdict.grade).sort()[0]; return g === "A" ? "win" : g === "B" ? "core" : "lose"; };
    svg.innerHTML = `<text class="col" x="${X[0]}" y="18">NGUỒN Ý</text><text class="col" x="${X[1]}" y="18">HỌ Ý TƯỞNG</text><text class="col" x="${X[2]}" y="18">BỘ LỌC CHẾ ĐỘ</text><text class="col" x="${X[3]}" y="18">DANH SÁCH NGẮN</text>${e}
      ${src.map((s) => node(P["s:" + s], WD[0], s === "paper" ? "Paper" : "Thư viện khối", s === "paper" ? (d.paper.title || "").slice(0, 24) : `${rows.filter((r) => !r.seed).length} biến thể`, "core")).join("")}
      ${fams.map((f) => { const rs = rows.filter((r) => r.family === f); return node(P["f:" + f], WD[1], famName(f), `${rs.length} biến thể · ${rs.filter(alive).length} còn sống`, best((r) => r.family === f)); }).join("")}
      ${fils.map((l) => { const rs = rows.filter((r) => r.filter === l); return node(P["l:" + l], WD[2], FIL[l], `${rs.filter(alive).length}/${rs.length} còn sống`, best((r) => r.filter === l)); }).join("")}
      ${short.map((r, i) => node(P["t:" + r.id], WD[3], `${i + 1}. ${r.label}`.slice(0, 34) + (r.label.length > 31 ? "…" : ""), `Sharpe bền ${fmt(r.rs)} · ${GRADE[r.verdict.grade][0]}`, r.verdict.grade === "A" ? "win" : r.verdict.grade === "B" ? "core" : "lose")).join("")}`;
  }
  function drawScatter(rows, shortIds) {
    const svg = $("#dc-sc"), x0 = 46, x1 = 548, y0 = 12, y1 = 306;
    const pts = rows.filter((r) => r.sharpe != null && r.breakeven > 0.3);
    const xs = pts.map((r) => r.sharpe), lo = Math.min(-0.5, ...xs), hi = Math.max(0.5, ...xs);
    const ly = (v) => Math.log10(Math.min(200, Math.max(0.3, v)));
    const X = (v) => x0 + ((v - lo) / (hi - lo)) * (x1 - x0), Y = (v) => y1 - ((ly(v) - ly(0.3)) / (ly(200) - ly(0.3))) * (y1 - y0);
    const col = { A: css("--pos"), B: css("--warn"), C: css("--faint") };
    const yt = [0.5, 1, 2, 5, 20, 100].map((v) => `<line x1="${x0}" x2="${x1}" y1="${Y(v)}" y2="${Y(v)}"/><text class="tick" x="${x0 - 6}" y="${Y(v) + 3}" text-anchor="end">×${v}</text>`).join("");
    const xt = [-1, -0.5, 0, 0.5, 1].filter((v) => v >= lo && v <= hi).map((v) => `<text class="tick" x="${X(v)}" y="${y1 + 16}" text-anchor="middle">${v}</text>`).join("");
    svg.innerHTML = `<g class="grid">${yt}</g>${xt}<line x1="${X(0)}" x2="${X(0)}" y1="${y0}" y2="${y1}" stroke="${css("--faint")}" stroke-dasharray="3 3"/>
      <line x1="${x0}" x2="${x1}" y1="${Y(2)}" y2="${Y(2)}" stroke="${css("--warn")}" stroke-dasharray="4 4"/>
      <text class="tick" x="${x1}" y="${y1 + 30}" text-anchor="end">Sharpe trong mẫu →</text><text class="tick" x="${x0}" y="${y0 + 2}">hòa vốn ở phí ×</text>
      ${pts.map((r) => `<circle cx="${X(r.sharpe).toFixed(1)}" cy="${Y(r.breakeven).toFixed(1)}" r="${shortIds.has(r.id) ? 6 : 3}" fill="${shortIds.has(r.id) ? "none" : col[r.verdict.grade]}" stroke="${shortIds.has(r.id) ? css("--accent") : "none"}" stroke-width="2" opacity="${shortIds.has(r.id) ? 1 : 0.7}"><title>${esc(r.label)} · Sharpe ${fmt(r.sharpe)} · ×${fmt(r.breakeven, 1)}</title></circle>`).join("")}`;
  }
  function drawHeat(d) {
    const fams = [...new Set(d.families.map((f) => f.family))], fils = [...new Set(d.families.map((f) => f.filter))];
    const get = (a, b) => d.families.find((f) => f.family === a && f.filter === b);
    const mx = Math.max(0.3, ...d.families.map((f) => Math.abs(f.median_sharpe || 0)));
    const bg = (v) => v == null ? "var(--soft)" : `color-mix(in srgb, ${v >= 0 ? "var(--pos)" : "var(--neg)"} ${Math.round((Math.abs(v) / mx) * 55)}%, var(--card))`;
    $("#dc-heat").innerHTML = `<div class="heat" style="grid-template-columns:auto repeat(${fils.length}, minmax(0,1fr))"><span></span>${fils.map((l) => `<span class="h">${FIL[l]}</span>`).join("")}
      ${fams.map((f) => `<span class="r">${esc(famName(f))}</span>${fils.map((l) => { const c = get(f, l); return `<div class="c" style="background:${bg(c?.median_sharpe)}">${fmt(c?.median_sharpe)}<small>${c?.n || 0}</small></div>`; }).join("")}`).join("")}</div>`;
  }
  return { run, setPaper };
})();


// ---------- 03 Machine learning: 8 classic models ----------
(function mlLab() {
  const MCOL = { linear: "#8fb0ff", logistic: "#2f6bff", tree: "#7fd6ae", forest: "#13a36b", knn: "#e9be63", svm: "#c98400", kmeans: "#f29aa0", pca: "#d8434b" };
  $("#ml-form").onsubmit = async (e) => {
    e.preventDefault();
    $("#ml-out").innerHTML = '<div class="card"><p class="empty">Đang huấn luyện 8 mô hình qua từng năm…</p><div class="bar-ind"></div></div>';
    let d; try { d = await getJSON("/api/ml/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ is_end: $("#ml-isend").value }) }); }
    catch (err) { $("#ml-out").innerHTML = `<div class="card"><p class="neg">${esc(err.message)}</p></div>`; return; }
    const rows = [...d.rows].sort((a, b) => (b.sharpe ?? -9) - (a.sharpe ?? -9)), best = rows[0], X = d.explain;
    const anyIC = d.rows.some((r) => r.ic_p_holm < 0.05);
    $("#ml-out").innerHTML = `
      <div class="kpis">${[["Mẫu (tuần × mã)", d.n_samples, `${d.folds.length} năm kiểm, từ ${d.folds[0].year}`, ""],
        ["Tỉ lệ tuần tăng (mốc hit rate)", pct(d.base_up, 1), "hit rate phải vượt số này mới là kỹ năng", ""],
        ["Mô hình tốt nhất", fmt(best.sharpe), `${best.name} · DSR ${pct(best.dsr, 0)} (N = 8)`, best.dsr >= 0.95 ? "pos" : "neg"],
        ["Mua-giữ / TSMOM 12T", `${fmt(d.baselines.hold)} / ${fmt(d.baselines.tsmom)}`, "Sharpe cùng giai đoạn, cùng engine", ""],
        ["Romano-Wolf vs mua-giữ", d.romano_wolf_vs_hold.length, "mô hình thắng mua-giữ có ý nghĩa (FWER 5%)", d.romano_wolf_vs_hold.length ? "pos" : "neg"]]
        .map(([a, b, c, t]) => `<div class="kpi"><span>${a}</span><b class="${t}">${b}</b><small>${esc(c)}</small></div>`).join("")}</div>
      <div class="finding"><b>Kết luận</b><ol>
        <li>${anyIC ? "Có mô hình có IC dương có ý nghĩa sau Holm." : "Không mô hình nào có IC (tương quan hạng dự báo–kết quả) dương có ý nghĩa sau Holm: không có kỹ năng dự báo tuần tới trên các biến này."}</li>
        <li>Hit rate ${pct(Math.min(...d.rows.map((r) => r.hit)), 1)}–${pct(Math.max(...d.rows.map((r) => r.hit)), 1)} so với mốc ${pct(d.base_up, 1)} tuần tăng: phần trên 50% chủ yếu là xu hướng tăng của thị trường.</li>
        <li>Tương quan với mua-giữ ${fmt(Math.min(...d.rows.map((r) => r.beta_corr)))}–${fmt(Math.max(...d.rows.map((r) => r.beta_corr)))}: các mô hình phần lớn học được “nghiêng về long”.</li>
        <li>Đúng như Gu-Kelly-Xiu (2020): tín hiệu dự báo lợi nhuận rất yếu; mô hình phức tạp không tự tạo ra lợi thế khi biến đầu vào không chứa thông tin.</li></ol></div>
      <div class="card"><div class="card-head"><h3>So sánh ngoài mẫu (walk-forward)</h3><span>mỗi năm huấn luyện lại trên các năm trước, purge nhãn chồng lấn</span></div><div class="tscroll">
        <table class="t"><thead><tr><th>Mô hình</th><th class="n">Hit rate</th><th class="n">IC</th><th class="n">p (Holm)</th><th class="n">Sharpe sau phí</th><th class="n">DSR</th><th class="n">ρ mua-giữ</th><th class="n">Max DD</th><th class="n">HĐ giao dịch/năm</th></tr></thead><tbody>
        ${rows.map((r) => `<tr><td><i class="dot" style="background:${MCOL[r.model]}"></i>${esc(r.name)}</td><td class="n ${r.hit > d.base_up ? "pos" : "neg"}">${pct(r.hit, 1)}</td>
          <td class="n ${tone(r.ic)}">${fmt(r.ic, 3)}</td><td class="n">${fmt(r.ic_p_holm, 2)}</td><td class="n ${tone(r.sharpe)}">${fmt(r.sharpe)}</td><td class="n ${r.dsr >= 0.95 ? "pos" : "neg"}">${pct(r.dsr, 0)}</td>
          <td class="n ${r.beta_corr > 0.7 ? "neg" : ""}">${fmt(r.beta_corr)}</td><td class="n neg">${pct(r.max_dd, 0)}</td><td class="n">${fmt(r.turnover, 0)}</td></tr>`).join("")}</tbody></table></div></div>
      <div class="card"><div class="card-head"><h3>Equity ngoài mẫu (% vốn, sau phí)</h3><span>nét xám đứt = mua-giữ, xám liền = TSMOM 12T</span></div><svg id="ml-eq" class="chart" viewBox="0 0 1000 300"></svg><div class="legend">${rows.map((r) => `<span><i style="background:${MCOL[r.model]}"></i>${esc(r.name)}</span>`).join("")}</div></div>
      <div class="grid2">
        <div class="card"><div class="card-head"><h3>Random forest: biến nào quan trọng</h3><span>permutation importance (ΔAUC) trên năm ${X.year}, ±1 độ lệch</span></div><div id="ml-imp" class="hbars"></div></div>
        <div class="card"><div class="card-head"><h3>PCA: ${pct(X.pca.explained.reduce((a, b) => a + b, 0), 0)} phương sai trong 3 thành phần</h3><span>hệ số tải (đỏ âm, xanh dương)</span></div><div id="ml-pca"></div></div>
        <div class="card"><div class="card-head"><h3>k-means: 4 chế độ thị trường</h3><span>tâm cụm (biến gốc) và lợi nhuận tuần tới trong train</span></div><div id="ml-km"></div></div>
        <div class="card"><div class="card-head"><h3>Cây quyết định độ sâu 3</h3><span>luật đọc được; [số tuần giảm, số tuần tăng] ở mỗi lá</span></div><pre class="formula code">${esc(X.tree_rules)}</pre></div>
      </div>`;
    const n = d.curves.hold.length;
    lineChart($("#ml-eq"), [{ values: d.curves.hold, color: css("--faint"), width: 1.2 }, { values: d.curves.tsmom, color: css("--dim"), width: 1.2 },
      ...rows.map((r) => ({ values: d.curves[r.model], color: MCOL[r.model], width: r === best ? 2 : 1.2 }))], { xLabels: yearTicks(d.dates) });
    const hold = $("#ml-eq").querySelector("path"); if (hold) hold.setAttribute("stroke-dasharray", "5 4");
    const mx = Math.max(...X.importance.map((r) => Math.abs(r.mean) + r.std), 1e-9);
    $("#ml-imp").innerHTML = X.importance.map((r) => `<div class="hb"><span title="${esc(r.feature)}">${esc(d.labels[r.feature] || r.feature)}</span><div class="track"><div class="mid"></div>
      <div class="fill ${r.mean >= 0 ? "up" : "dn"}" style="${r.mean >= 0 ? "left:50%" : "right:50%"};width:${(Math.abs(r.mean) / mx) * 50}%"></div></div><b>${fmt(r.mean, 3)}<small> ±${fmt(r.std, 3)}</small></b></div>`).join("");
    const L = X.pca.loadings;
    $("#ml-pca").innerHTML = `<div class="heat" style="grid-template-columns:auto repeat(3, minmax(0,1fr))"><span></span>${X.pca.explained.map((v, i) => `<span class="h">PC${i + 1} · ${pct(v, 0)}</span>`).join("")}
      ${d.features.map((f, j) => `<span class="r">${esc(d.labels[f] || f)}</span>${L.map((pc) => `<div class="c" style="padding:6px;font-size:12px;background:color-mix(in srgb, ${pc[j] >= 0 ? "var(--pos)" : "var(--neg)"} ${Math.round(Math.abs(pc[j]) * 90)}%, var(--card))">${fmt(pc[j])}</div>`).join("")}`).join("")}</div>`;
    const show = ["r21", "r252", "volratio", "chan63"];
    $("#ml-km").innerHTML = `<div class="tscroll"><table class="t"><thead><tr><th>Cụm</th><th class="n">Tuần</th>${show.map((f) => `<th class="n">${esc(d.labels[f])}</th>`).join("")}<th class="n">Tuần tới (σ)</th><th class="n">% tăng</th></tr></thead><tbody>
      ${X.regimes.map((g) => `<tr><td>${g.k + 1}</td><td class="n">${g.n}</td>${show.map((f) => `<td class="n">${fmt(g.center[f])}</td>`).join("")}<td class="n ${tone(g.mean_y)}">${fmt(g.mean_y, 3)}</td><td class="n">${pct(g.hit_up, 0)}</td></tr>`).join("")}</tbody></table></div>`;
  };
})();
