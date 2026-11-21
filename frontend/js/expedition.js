// Expedition scenes: the result read as a treasure hunt. Pure rendering from the backtest result; no numbers are
// computed here that the backend did not already compute (only scaling to pixels and picking what to show).
(() => {
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pct = (v, d = 1, sign = true) => (v === null || v === undefined || !isFinite(v) ? "–" : `${sign && v > 0 ? "+" : ""}${(+v).toFixed(d)}%`);
  const num = (v, d = 2) => (v === null || v === undefined || !isFinite(v) ? "–" : (+v).toFixed(d));
  const tone = (v, good, ok, up = true) => (v === null || v === undefined ? "" : (up ? v >= good : v < good) ? "pos" : (up ? v >= ok : v < ok) ? "warn" : "neg");

  // Step 1: the toolbar fields become the right page of the logbook (moved once; ids and listeners stay intact)
  function buildPlan() {
    const box = $("xp-plan-fields"), bar = document.querySelector(".appbar .toolbar");
    if (!box || !bar || box.contains(bar)) return;
    const names = { "field-data": "Dữ liệu", "field-tf": "Khung thời gian", "field-date": "Khoảng ngày",
                    "field-oos": "Để dành OOS %" };
    bar.querySelectorAll(".field").forEach((f) => {
      const k = Object.keys(names).find((c) => f.classList.contains(c));
      const lab = f.querySelector(".field-label");
      if (k && lab) lab.textContent = names[k];
    });
    box.appendChild(bar);
    const props = $("btn-properties"), label = $("input-label");
    const row = document.createElement("div");
    row.className = "xp-plan-row";
    if (label) { label.placeholder = "Tên lần chạy (tuỳ chọn)"; row.appendChild(label); }
    if (props) { props.lastChild.textContent = "Thiết lập giao dịch"; row.appendChild(props); }
    box.appendChild(row);
  }

  // Step 2: the voyage. Daily wealth is the route; buy & hold is the faint route; drawdowns are storms.
  function renderVoyage(r) {
    const el = $("xp-voyage"), a = r.analytics || {}, m = r.metrics || {};
    const w = a.wealth || [], b = a.benchmark_wealth || [], dd = a.drawdown || [], dates = a.dates || [];
    if (w.length < 2) { el.innerHTML = `<p class="xp-empty">Cần ít nhất 2 ngày giao dịch để vẽ equity.</p>`; return; }
    const W = 1200, H = 420, L = 40, R = 30, T = 30, B = 60;
    const all = w.concat(b).filter((v) => v !== null && isFinite(v));
    const lo = Math.min(...all), hi = Math.max(...all), sp = hi - lo || 1;
    const X = (i) => L + (i / (w.length - 1)) * (W - L - R), Y = (v) => T + (1 - (v - lo) / sp) * (H - T - B);
    const path = (arr) => arr.map((v, i) => (v === null ? "" : `${i ? "L" : "M"}${X(i).toFixed(1)},${Y(v).toFixed(1)}`)).join("");
    // storms: the deepest drawdown episodes (contiguous runs below -5%), at most 4, ringed where they bottom out
    const storms = [];
    for (let i = 0; i < dd.length;) {
      if (dd[i] !== null && dd[i] < -0.05) {
        let j = i, k = i;
        while (j < dd.length && dd[j] !== null && dd[j] < 0) { if (dd[j] < dd[k]) k = j; j++; }
        storms.push({ k, depth: dd[k], from: i, to: j }); i = j;
      } else i++;
    }
    storms.sort((p, q) => p.depth - q.depth);
    const ring = storms.slice(0, 4).map((s, n) => {
      const cx = X(s.k), cy = Y(w[s.k]), rx = Math.max(24, (X(s.to) - X(s.from)) / 2);
      return `<ellipse class="xp-storm" cx="${cx}" cy="${cy}" rx="${Math.min(rx, 120)}" ry="22"/>` +
        (n === 0 ? `<text class="xp-storm-t" x="${cx}" y="${cy - 30}" text-anchor="middle">drawdown sâu nhất ${pct(s.depth * 100, 1)}</text>` : "");
    }).join("");
    // scale bar = time: one tick per calendar year
    const years = [];
    dates.forEach((d, i) => { const y = String(d).slice(0, 4); if (!years.length || years[years.length - 1].y !== y) years.push({ y, i }); });
    const scale = years.map((y, n) => `<g transform="translate(${X(y.i)} ${H - 34})"><rect width="${Math.max(1, (years[n + 1] ? X(years[n + 1].i) : W - R) - X(y.i))}" height="6"
      class="${n % 2 ? "xp-sc-a" : "xp-sc-b"}"/><text y="22">${y.y}</text></g>`).join("");
    const end = w.length - 1, ret = m.total_return_pct;
    el.innerHTML = `
      <svg class="xp-map" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet" role="img" aria-label="Equity theo ngày">
        <path class="xp-bench" d="${path(b)}"/>
        ${ring}
        <path class="xp-route" d="${path(w)}"/>
        <circle class="xp-ship" cx="${X(end)}" cy="${Y(w[end])}" r="6"/>
        ${scale}
        <g class="xp-compass" transform="translate(${W - 70} ${H - 120})"><circle r="40"/><circle r="31" class="d"/><path d="M0 -38 L6 0 L0 38 L-6 0Z" class="n"/>
          <path d="M-38 0 L0 6 L38 0 L0 -6Z" class="e"/><text y="-46" text-anchor="middle">N</text></g>
      </svg>
      <div class="xp-legend"><b>Chú giải</b><span><i class="l1"></i>strategy ${pct(ret, 1)}</span>
        <span><i class="l2"></i>buy &amp; hold ${pct(m.benchmark_return_pct, 1)}</span><span><i class="l3"></i>drawdown trên 5%</span></div>`;
    el.querySelectorAll(".xp-route").forEach((p) => {
      const len = p.getTotalLength?.() || 0;
      if (!len || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
      p.style.strokeDasharray = len;
      p.animate([{ strokeDashoffset: len }, { strokeDashoffset: 0 }], { duration: 2400, easing: "cubic-bezier(.45,0,.2,1)" })
        .finished.then(() => (p.style.strokeDasharray = "")).catch(() => {});
    });
  }

  // Step 3: each check is a note pinned to the board; red thread joins the dead ends
  function renderClues(r) {
    const el = $("xp-clues"), checks = r.checks || [];
    const word = { PASS: ["✓ Đạt", "ok"], FAIL: ["✕ Không đạt", "no"], PENDING: ["? Chưa rõ", "wait"] };
    const fmt = (v) => (v === null || v === undefined ? "" : typeof v === "boolean" ? (v ? "có" : "không") : v);
    const tilt = (i) => [-2.5, 1.8, -1.2, 2.4, -1.8, 1.2, -2.2, 2.0][i % 8];
    const found = checks.filter((c) => c.status === "PASS").length, dead = checks.filter((c) => c.status === "FAIL").length;
    el.innerHTML = `
      <div class="xp-board-head"><span>${found} đạt · ${dead} không đạt · ${checks.length - found - dead} chưa rõ</span>
        <span>${dead ? "Các mục không đạt được nối bằng chỉ đỏ" : ""}</span></div>
      <div class="xp-board">${checks.map((c, i) => {
        const [w, k] = word[c.status] || [c.status, "wait"];
        return `<article class="xp-clue ${k}" style="--t:${tilt(i)}deg;--i:${i}"><i class="xp-pin"></i>
          <span class="xp-clue-n">${String(i + 1).padStart(2, "0")}</span>
          <h4>${esc(c.label)}</h4><p>${esc(fmt(c.value))}${c.rule ? ` · cần ${esc(c.rule)}` : ""}</p><b>${w}</b></article>`;
      }).join("") || `<p class="xp-empty">Không có manh mối nào.</p>`}</div>`;
    // the thread: drawn after layout, between the centres of dead-end notes in reading order
    requestAnimationFrame(() => {
      const board = el.querySelector(".xp-board"), notes = [...el.querySelectorAll(".xp-clue.no")];
      if (!board || notes.length < 2) return;
      const b = board.getBoundingClientRect();
      const pts = notes.map((n) => { const q = n.getBoundingClientRect(); return [q.left - b.left + q.width / 2, q.top - b.top + 10]; });
      const d = pts.map((p, i) => (i ? `Q${(pts[i - 1][0] + p[0]) / 2},${Math.max(pts[i - 1][1], p[1]) + 70} ${p[0]},${p[1]}` : `M${p[0]},${p[1]}`)).join(" ");
      board.insertAdjacentHTML("afterbegin", `<svg class="xp-thread" width="${b.width}" height="${b.height}"><path d="${d}"/></svg>`);
    });
  }

  // Step 4: one sentence at the X, a wax seal, what is in the chest and what is chipped
  function renderDig(r) {
    const el = $("xp-dig"), v = r.verdict;
    if (!v || v.error) { el.innerHTML = `<p class="xp-empty">Chưa có phán quyết.</p>`; return; }
    const seal = { pos: "Đạt", warn: "Cần xem lại", neg: "Không đạt" }[v.colour] || v.label;
    const list = (xs, mark) => (xs || []).map((f) => `<li><b>${mark} ${esc(f.title)}</b>${f.evidence ? `<span>${esc(f.evidence)}</span>` : ""}</li>`).join("")
      || `<li class="none">Không có theo ngưỡng hiện tại.</li>`;
    el.innerHTML = `
      <div class="xp-x" data-c="${esc(v.colour)}">
        <svg viewBox="-160 -160 320 320" aria-hidden="true"><circle r="150" class="d"/><circle r="100" class="d"/>
          <path class="x" d="M-60 -60 L60 60 M60 -60 L-60 60"/></svg>
        <div class="xp-seal">${esc(seal)}<small>${esc(v.label)}</small></div>
      </div>
      <div class="xp-verdict">
        <span class="xp-ph">Kết luận</span>
        <h2>${esc(v.label)}</h2>
        <p class="xp-sentence">${esc(v.sentence)}</p>
        <div class="xp-chest">
          <section class="good"><h5>Điểm mạnh</h5><ul>${list(v.strengths, "✓")}</ul></section>
          <section class="bad"><h5>Điểm yếu</h5><ul>${list(v.weaknesses, "✕")}</ul></section>
        </div>
        ${(v.fixes || []).length ? `<div class="xp-todo"><span class="xp-ph">Việc nên làm</span>
          <ol>${v.fixes.map((f) => `<li>${esc(f.do)}</li>`).join("")}</ol></div>` : ""}
      </div>`;
  }

  // Step 5: what 200 other voyages did (Monte Carlo summary), filled once a Monte Carlo has run
  function renderHome(d) {
    const el = $("xp-home");
    if (!d) { el.innerHTML = `<div class="xp-cart"><span class="xp-ph">Monte Carlo</span>
      <p class="xp-sub">Chạy Monte Carlo bên dưới để xem kết quả trên nhiều kịch bản khác.</p></div>`; return; }
    const tr = d.total_return_pct || {}, loss = d.prob_loss_pct, ruin = d.risk_of_ruin_pct;
    el.innerHTML = `<div class="xp-cart"><span class="xp-ph">${esc(d.n_sims ?? "")} kịch bản Monte Carlo</span>
      <div class="xp-cart-grid">
        <div><span>Kết thúc có lãi</span><b class="${tone(loss === null || loss === undefined ? null : 100 - loss, 80, 60)}">${loss === null || loss === undefined ? "–" : pct(100 - loss, 0, false)}</b></div>
        <div><span>Lợi nhuận trung vị</span><b>${pct(tr.p50, 1)}</b></div>
        <div><span>Cháy tài khoản</span><b class="${ruin === null || ruin === undefined ? "" : ruin > 5 ? "neg" : ruin > 1 ? "warn" : "pos"}">${ruin === null || ruin === undefined ? "–" : pct(ruin, 1, false)}</b></div>
      </div></div>`;
  }

  // The bar's right side always says where this voyage stands
  function renderMeta(r) {
    const m = r.metrics || {}, el = $("xp-meta");
    if (el) el.innerHTML = `<b class="${(m.total_return_pct || 0) >= 0 ? "pos" : "neg"}">${pct(m.total_return_pct, 1)}</b>
      <span>Sharpe <b class="${tone(m.sharpe_ratio, 1, 0)}">${num(m.sharpe_ratio)}</b></span><span>${(m.total_trades ?? 0).toLocaleString()} lệnh</span>`;
  }

  window.expedition = {
    render(r) { renderVoyage(r); renderClues(r); renderDig(r); renderHome(null); renderMeta(r); },
    renderHome,
  };
  document.readyState === "loading" ? document.addEventListener("DOMContentLoaded", buildPlan) : buildPlan();
})();
