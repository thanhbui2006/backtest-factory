// Analytics tab: tear-sheet charts drawn as plain SVG from result.analytics (backend/app/core/analytics.py).
(function () {
  const W = 560, H = 230, P = { l: 52, r: 12, t: 12, b: 26 };
  const C = { s: "var(--accent)", b: "var(--text-3)", neg: "var(--neg)", pos: "var(--pos)", ink: "var(--text)" };
  const REG = { Bull: "var(--pos-soft)", Bear: "var(--neg-soft)" };
  const pct = (v, d = 1) => (v == null ? "–" : `${(v * 100).toFixed(d)}%`);
  const num = (v, d = 2) => (v == null ? "–" : (+v).toFixed(d));
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  function scale(lo, hi, a, b) { const s = hi - lo || 1; return (v) => a + (v - lo) / s * (b - a); }
  function ext(arrs) {
    let lo = Infinity, hi = -Infinity;
    arrs.forEach((a) => a.forEach((v) => { if (v != null && isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }));
    return lo === Infinity ? [0, 1] : [lo, hi];
  }
  function ticks(lo, hi, fmt, y) {
    return [0, 0.5, 1].map((f) => { const v = lo + (hi - lo) * f, yy = y(v);
      return `<line x1="${P.l}" x2="${W - P.r}" y1="${yy}" y2="${yy}" stroke="var(--line)"/>
        <text x="${P.l - 4}" y="${yy + 3}" text-anchor="end" font-size="10" fill="var(--text-3)">${fmt(v)}</text>`; }).join("");
  }
  const svg = (body, label) => `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(label)}" style="width:100%;height:auto;display:block;font-family:var(--mono)">${body}</svg>`;
  // MEAN: title prefix -> () => one sentence on what the numbers mean for this backtest (set per render)
  let MEAN = {};
  const meaning = (title) => {
    const k = Object.keys(MEAN).filter((x) => title.startsWith(x)).sort((x, y) => y.length - x.length)[0];   // longest prefix wins
    if (!k) return "";
    try { const t = MEAN[k](); return t ? `<p class="an-mean"><b>Ý nghĩa:</b> ${t}</p>` : ""; } catch (e) { return ""; }
  };
  const card = (title, sub, body) => `<div class="an-card"><div class="an-h"><b>${esc(title)}</b><span>${sub || ""}</span></div>${meaning(title)}${body}</div>`;
  const legend = (items) => `<div class="an-leg">${items.map(([n, c, dash]) => `<span><i style="background:${c};${dash ? "opacity:.6" : ""}"></i>${esc(n)}</span>`).join("")}</div>`;

  // Time-series lines; series = [{v, color, fill, dash}], shade = per-index color for regime bands
  function lines(dates, series, fmt, opts = {}) {
    const n = dates.length, step = Math.max(1, Math.floor(n / 700));
    const idx = []; for (let i = 0; i < n; i += step) idx.push(i); if (idx[idx.length - 1] !== n - 1) idx.push(n - 1);
    let [lo, hi] = ext(series.map((s) => s.v)); if (opts.zero) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
    const x = scale(0, n - 1, P.l, W - P.r), y = scale(lo, hi, H - P.b, P.t);
    let body = "";
    if (opts.shade) {
      let s = 0;
      for (let i = 1; i <= n; i++) if (i === n || opts.shade[i] !== opts.shade[s]) {
        const c = REG[opts.shade[s]]; if (c && i - s > 5) body += `<rect x="${x(s)}" y="${P.t}" width="${x(i - 1) - x(s)}" height="${H - P.b - P.t}" fill="${c}" opacity=".7"/>`; s = i; }
    }
    body += ticks(lo, hi, fmt, y);
    if (opts.ref != null) body += `<line x1="${P.l}" x2="${W - P.r}" y1="${y(opts.ref)}" y2="${y(opts.ref)}" stroke="var(--text-3)" stroke-dasharray="3 3"/>`;
    series.forEach((s) => {
      const pts = idx.filter((i) => s.v[i] != null).map((i) => `${x(i).toFixed(1)},${y(s.v[i]).toFixed(1)}`);
      if (!pts.length) return;
      if (s.fill) body += `<polygon points="${pts[0].split(",")[0]},${y(Math.max(lo, Math.min(hi, 0)))} ${pts.join(" ")} ${pts[pts.length - 1].split(",")[0]},${y(Math.max(lo, Math.min(hi, 0)))}" fill="${s.color}" opacity=".15"/>`;
      body += `<polyline fill="none" stroke="${s.color}" stroke-width="1.3" ${s.dash ? 'stroke-dasharray="4 3"' : ""} points="${pts.join(" ")}"/>`;
    });
    [0, Math.floor((n - 1) / 2), n - 1].forEach((i, k) => body += `<text x="${x(i)}" y="${H - 8}" font-size="10" fill="var(--text-3)" text-anchor="${["start", "middle", "end"][k]}">${dates[i] || ""}</text>`);
    return svg(body, opts.label || "chart");
  }

  // Vertical bars (categorical); groups = [{v, color}]
  function bars(labels, groups, fmt) {
    const [l0, h0] = ext(groups.map((g) => g.v)), lo = Math.min(0, l0), hi = Math.max(0, h0);
    const y = scale(lo, hi, H - P.b, P.t), n = labels.length, bw = (W - P.l - P.r) / Math.max(n, 1), g = groups.length;
    let body = ticks(lo, hi, fmt, y);
    labels.forEach((lab, i) => {
      groups.forEach((gr, k) => { const v = gr.v[i]; if (v == null) return;
        const c = typeof gr.color === "function" ? gr.color(v) : gr.color;
        body += `<rect x="${P.l + i * bw + bw * 0.12 + k * bw * 0.76 / g}" y="${Math.min(y(0), y(v))}" width="${bw * 0.76 / g}" height="${Math.abs(y(v) - y(0)) || 0.5}" fill="${c}"><title>${esc(lab)}: ${fmt(v)}</title></rect>`; });
      if (n <= 30 || i % Math.ceil(n / 15) === 0) body += `<text x="${P.l + (i + 0.5) * bw}" y="${H - 8}" font-size="9" text-anchor="middle" fill="var(--text-3)">${esc(lab)}</text>`;
    });
    return svg(body, "bars");
  }

  function hist(counts, edges, fmt, colorOf, marks = []) {
    const lo = edges[0], hi = edges[edges.length - 1], x = scale(lo, hi, P.l, W - P.r), y = scale(0, Math.max(...counts, 1), H - P.b, P.t);
    let body = ticks(0, Math.max(...counts, 1), (v) => v.toFixed(0), y);
    counts.forEach((c, i) => body += `<rect x="${x(edges[i])}" y="${y(c)}" width="${Math.max(0.5, x(edges[i + 1]) - x(edges[i]) - 0.5)}" height="${y(0) - y(c)}" fill="${colorOf((edges[i] + edges[i + 1]) / 2)}"/>`);
    marks.forEach(([v, c]) => { if (v != null && v >= lo && v <= hi) body += `<line x1="${x(v)}" x2="${x(v)}" y1="${P.t}" y2="${H - P.b}" stroke="${c}" stroke-dasharray="3 3"/>`; });
    [lo, (lo + hi) / 2, hi].forEach((v, k) => body += `<text x="${x(v)}" y="${H - 8}" font-size="10" fill="var(--text-3)" text-anchor="${["start", "middle", "end"][k]}">${fmt(v)}</text>`);
    return svg(body, "histogram");
  }
  const histOf = (vals, bins) => { const v = vals.filter((a) => a != null), lo = Math.min(...v), hi = Math.max(...v), w = (hi - lo) / bins || 1;
    const c = new Array(bins).fill(0); v.forEach((a) => c[Math.min(bins - 1, Math.floor((a - lo) / w))]++);
    return { counts: c, edges: Array.from({ length: bins + 1 }, (_, i) => lo + i * w) }; };

  function hbars(rows, fmt) { // rows = [{label, values:[{v,color}]}]
    const all = rows.flatMap((r) => r.values.map((x) => x.v)), lo = Math.min(0, ...all), hi = Math.max(0, ...all);
    const L = 150, rh = 18, h = rows.length * rh * Math.max(...rows.map((r) => r.values.length)) / 1.4 + 24;
    const x = scale(lo, hi, L, W - 60); let body = "", yy = 4;
    rows.forEach((r) => { body += `<text x="${L - 6}" y="${yy + 11}" font-size="10" text-anchor="end" fill="var(--text-2)">${esc(r.label)}</text>`;
      r.values.forEach((b) => { if (b.v == null) { yy += rh / 1.4; return; }
        body += `<rect x="${Math.min(x(0), x(b.v))}" y="${yy + 2}" width="${Math.abs(x(b.v) - x(0)) || 0.5}" height="${rh / 1.4 - 3}" fill="${b.color}"/>
          <text x="${Math.max(x(0), x(b.v)) + 4}" y="${yy + 10}" font-size="9" fill="var(--text-2)">${fmt(b.v)}</text>`; yy += rh / 1.4; });
      yy += 4; });
    body += `<line x1="${x(0)}" x2="${x(0)}" y1="0" y2="${yy}" stroke="var(--text-3)"/>`;
    return `<svg viewBox="0 0 ${W} ${yy + 4}" style="width:100%;height:auto;display:block;font-family:var(--mono)" role="img" aria-label="bars">${body}</svg>`;
  }

  function heatmap(years, vals) {
    const flat = vals.flat().filter((v) => v != null), m = Math.max(0.0001, ...flat.map(Math.abs));
    const color = (v) => v == null ? "transparent" : v >= 0 ? `rgba(30,127,79,${0.12 + 0.75 * v / m})` : `rgba(194,59,51,${0.12 + 0.75 * -v / m})`;
    const mon = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    const yr = (row) => row.reduce((a, v) => (v == null ? a : a * (1 + v)), 1) - 1;
    return `<div class="an-scroll"><table class="an-heat"><thead><tr><th></th>${mon.map((x) => `<th>${x}</th>`).join("")}<th>Year</th></tr></thead><tbody>${
      years.map((y, i) => `<tr><th>${y}</th>${vals[i].map((v) => `<td style="background:${color(v)}">${v == null ? "" : (v * 100).toFixed(1)}</td>`).join("")}<td><b>${pct(yr(vals[i]))}</b></td></tr>`).join("")}</tbody></table></div>`;
  }

  function boxes(q) {
    const keys = Object.keys(q).filter((k) => q[k]), lo = Math.min(...keys.map((k) => q[k].lo)), hi = Math.max(...keys.map((k) => q[k].hi));
    const y = scale(Math.min(lo, 0), Math.max(hi, 0), H - P.b, P.t), bw = (W - P.l - P.r) / keys.length;
    let body = ticks(Math.min(lo, 0), Math.max(hi, 0), (v) => pct(v), y);
    keys.forEach((k, i) => { const b = q[k], cx = P.l + (i + 0.5) * bw, w = bw * 0.35;
      body += `<line x1="${cx}" x2="${cx}" y1="${y(b.lo)}" y2="${y(b.hi)}" stroke="var(--text-2)"/>
        <rect x="${cx - w / 2}" y="${y(b.q3)}" width="${w}" height="${Math.max(1, y(b.q1) - y(b.q3))}" fill="var(--accent-soft)" stroke="var(--accent)"/>
        <line x1="${cx - w / 2}" x2="${cx + w / 2}" y1="${y(b.median)}" y2="${y(b.median)}" stroke="var(--text)" stroke-width="2"/>
        <text x="${cx}" y="${H - 8}" font-size="10" text-anchor="middle" fill="var(--text-3)">${k} (n=${b.n})</text>`; });
    return svg(body, "return quantiles");
  }

  // xs/ys arrays; colorOf(i) per point; diag draws y=x; marks extra polylines [{xs, ys, color, dash}]
  function scatter(xs, ys, fx, fy, colorOf, opts = {}) {
    const ok = xs.map((x, i) => x != null && ys[i] != null);
    const [xl, xh] = ext([xs.filter((_, i) => ok[i])]), [yl, yh] = ext([ys.filter((_, i) => ok[i]), ...(opts.lines || []).map((l) => l.ys)]);
    const x = scale(xl, xh, P.l, W - P.r), y = scale(yl, yh, H - P.b, P.t);
    let body = ticks(yl, yh, fy, y);
    if (opts.diag) { const a = Math.max(xl, yl), b = Math.min(xh, yh); body += `<line x1="${x(a)}" y1="${y(a)}" x2="${x(b)}" y2="${y(b)}" stroke="var(--text-3)" stroke-dasharray="3 3"/>`; }
    if (opts.zero) { if (yl < 0 && yh > 0) body += `<line x1="${P.l}" x2="${W - P.r}" y1="${y(0)}" y2="${y(0)}" stroke="var(--text-3)"/>`;
      if (xl < 0 && xh > 0) body += `<line x1="${x(0)}" x2="${x(0)}" y1="${P.t}" y2="${H - P.b}" stroke="var(--text-3)"/>`; }
    (opts.lines || []).forEach((l) => body += `<polyline fill="none" stroke="${l.color}" stroke-width="1.3" ${l.dash ? 'stroke-dasharray="4 3"' : ""} points="${l.xs.map((v, i) => `${x(v)},${y(l.ys[i])}`).join(" ")}"/>`);
    xs.forEach((v, i) => { if (ok[i]) body += `<circle cx="${x(v).toFixed(1)}" cy="${y(ys[i]).toFixed(1)}" r="2" fill="${colorOf(i)}" opacity=".6"/>`; });
    [xl, (xl + xh) / 2, xh].forEach((v, k) => body += `<text x="${x(v)}" y="${H - 8}" font-size="10" fill="var(--text-3)" text-anchor="${["start", "middle", "end"][k]}">${fx(v)}</text>`);
    return svg(body, opts.label || "scatter");
  }

  const verdict = (p, good = "pass", bad = "reject") => (p == null ? "–" : p >= 0.05 ? `<span style="color:var(--pos)">${good} (p=${p.toFixed(3)})</span>` : `<span style="color:var(--neg)">${bad} (p=${p.toFixed(3)})</span>`);

  function table(head, rows) {
    return `<div class="an-scroll"><table class="an-tbl"><thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${
      rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
  }

  // Each card draws itself when it scrolls into view: lines trace left to right, bars grow from zero, dots and cells fade in
  function drawIn(root) {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches || !root.animate) return;
    const E = "cubic-bezier(.19,1,.22,1)";
    const play = (card) => {
      card.animate([{ opacity: 0, transform: "translateY(16px)" }, { opacity: 1, transform: "none" }], { duration: 900, easing: E });
      card.querySelectorAll("polyline").forEach((p, i) => {
        const len = p.getTotalLength(), dash = p.getAttribute("stroke-dasharray");
        if (dash) { p.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 900, delay: 300 + i * 120, fill: "backwards" }); return; }
        p.style.strokeDasharray = len;
        p.animate([{ strokeDashoffset: len }, { strokeDashoffset: 0 }], { duration: 1800, delay: 200 + i * 160, easing: "cubic-bezier(.45,0,.2,1)", fill: "backwards" })
          .finished.then(() => (p.style.strokeDasharray = "")).catch(() => {});
      });
      const rects = [...card.querySelectorAll("svg rect")], n = rects.length;
      rects.forEach((r, k) => {
        if (r.getAttribute("opacity")) { r.animate([{ opacity: 0 }, { opacity: 0.7 }], { duration: 1000, delay: 100, fill: "backwards" }); return; }
        const horiz = r.closest('svg[aria-label="bars"]'), w = +r.getAttribute("width"), h = +r.getAttribute("height");
        if (!w || !h) return;
        r.style.transformBox = "fill-box"; r.style.transformOrigin = horiz ? "left" : "bottom";
        r.animate([{ transform: horiz ? "scaleX(0)" : "scaleY(0)" }, { transform: "none" }],
          { duration: 900, delay: 150 + k * Math.min(25, 900 / n), easing: E, fill: "backwards" });
      });
      card.querySelectorAll("svg circle").forEach((c, k) => c.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 500, delay: 300 + Math.min(k, 200) * 4, fill: "backwards" }));
      card.querySelectorAll(".an-heat td").forEach((c, k) => c.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 600, delay: 100 + Math.min(k, 300) * 6, fill: "backwards" }));
    };
    const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { io.unobserve(e.target); play(e.target); } }), { threshold: 0.15 });
    root.querySelectorAll(".an-card").forEach((c) => io.observe(c));
  }

  window.renderAnalytics = function (a, el) {
    if (!el) return;
    if (!a) { el.innerHTML = `<p class="an-empty">Run a backtest to see analytics.</p>`; return; }
    if (a.error) { el.innerHTML = `<p class="an-empty">${esc(a.error)}</p>`; return; }
    const d = a.dates, R = a.rolling, last = (v) => { for (let i = v.length - 1; i >= 0; i--) if (v[i] != null) return v[i]; return null; };
    const avg = (v) => { const f = v.filter((x) => x != null); return f.length ? f.reduce((s, x) => s + x, 0) / f.length : null; };
    const sec = (t, cards) => `<h3 class="an-sec">${t}</h3><div class="an-grid">${cards.join("")}</div>`;
    const ser = (v, color, extra = {}) => ({ v, color, ...extra });
    const lastW = a.wealth[a.wealth.length - 1], lastB = a.benchmark_wealth[a.benchmark_wealth.length - 1];
    const rollCard = (title, key, fmt, color, extra = {}) => card(title, `${R.window}d window · now ${fmt(last(R[key]))} · avg ${fmt(avg(R[key]))}`,
      lines(d, [ser(R[key], color, { fill: extra.fill })], fmt, { ref: extra.ref ?? avg(R[key]), shade: extra.shade, zero: extra.zero, label: title }));
    const t = a.trades, dist = a.distribution, tu = a.time_underwater, ev = a.drawdown_events;
    MEAN = buildMeanings(a, { last, avg, lastW, lastB, R });

    let html = "";
    html += sec("Performance", [
      card("Cumulative returns", `Strategy ${pct(lastW - 1)} · ${esc(a.benchmark_name)} ${pct(lastB - 1)}`,
        lines(d, [ser(a.wealth.map((v) => v - 1), C.s), ser(a.benchmark_wealth.map((v) => v - 1), C.b, { dash: true })], (v) => pct(v, 0), { ref: 0, label: "Cumulative returns" }) +
        legend([["Strategy", C.s], ["Benchmark", C.b, 1]])),
      card("Cumulative log returns", `ln(wealth) = ${num(last(a.log_wealth), 3)}`, lines(d, [ser(a.log_wealth, C.s, { fill: true })], (v) => num(v, 2), { ref: 0, label: "Log returns" })),
      card("Relative performance vs benchmark", `Strategy / benchmark − 1 = ${pct(last(a.relative))}`,
        lines(d, [ser(a.relative, C.s, { fill: true })], (v) => pct(v, 0), { ref: 0, label: "Relative" })),
      card("Cumulative returns with benchmark regimes", `Bull ${pct(a.regime_stats.Bull.share, 0)} · Sideways ${pct(a.regime_stats.Sideways.share, 0)} · Bear ${pct(a.regime_stats.Bear.share, 0)}`,
        lines(d, [ser(a.wealth.map((v) => v - 1), C.s), ser(a.benchmark_wealth.map((v) => v - 1), C.b, { dash: true })], (v) => pct(v, 0), { shade: a.regimes, label: "Regimes" }) +
        legend([["Bull", "var(--pos-soft)"], ["Bear", "var(--neg-soft)"]]) +
        table(["Regime (known previous day)", "Share of days", "Strategy ann. return"], ["Bull", "Sideways", "Bear"].map((k) => [k, pct(a.regime_stats[k].share, 0), pct(a.regime_stats[k].ann_return)]))),
      card("Annual returns", "Strategy vs benchmark", bars(a.annual.years.map(String), [{ v: a.annual.strategy, color: (v) => (v >= 0 ? C.s : C.neg) }, { v: a.annual.benchmark, color: "var(--text-3)" }], (v) => pct(v, 0)) +
        legend([["Strategy", C.s], ["Benchmark", C.b]])),
      card("Monthly returns heatmap", "% per month, compounded per year", heatmap(a.monthly_heatmap.years, a.monthly_heatmap.values)),
    ]);
    html += sec("Drawdown", [
      card("Drawdown", `Max ${pct(Math.min(...a.drawdown))} · benchmark ${pct(Math.min(...a.benchmark_drawdown))}`,
        lines(d, [ser(a.drawdown, C.neg, { fill: true }), ser(a.benchmark_drawdown, C.b, { dash: true })], (v) => pct(v, 0), { shade: a.regimes, label: "Drawdown" })),
      card("Drawdown recovery", `Events ${ev.count} · median recovery ${num(ev.median_recovery_days, 0)}d`,
        ev.events.length ? hbars(ev.events.map((e) => ({ label: `${e.start.slice(0, 7)} → ${e.open ? "open" : e.end.slice(0, 7)}`, values: [{ v: e.days, color: e.open ? "var(--warn)" : C.neg }] })), (v) => `${v}d`) : `<p class="an-empty">No drawdown events.</p>`),
      card("Time under water", `(d = observed days) Longest ${tu.longest}d · current ${tu.current}d · underwater ${pct(tu.share, 0)} · median run ${num(tu.median_run, 0)}d`,
        lines(d, [ser(tu.days, "var(--text-2)", { fill: true })], (v) => `${v.toFixed(0)}d`, { label: "Time under water" })),
    ]);
    html += sec("Rolling diagnostics", [
      card("Rolling Sharpe ± 95% band", `${R.window}d · now ${num(last(R.sharpe))} · full-sample ${num(a.sharpe_full.sr)} ± ${num(1.96 * a.sharpe_full.se)} (Mertens 2002 SE)`,
        lines(d, [ser(R.sharpe, C.s), ser(a.sharpe_bands.lo, C.b, { dash: true }), ser(a.sharpe_bands.hi, C.b, { dash: true })], (v) => num(v), { ref: 0, shade: a.regimes, label: "Rolling Sharpe" }) +
        `<p class="an-note">Band = pointwise ±1.96·SE for a ${R.window}-day window. Overlapping windows: about 5% of points fall outside by chance; a band that spans 0 means that window's Sharpe is not distinguishable from zero.</p>`),
      rollCard("Rolling Sortino", "sortino", (v) => num(v), C.s),
      card("Volatility: rolling vs EWMA (λ=0.94)", `rolling ${pct(last(R.volatility))} · EWMA ${pct(last(a.ewma_vol))} · ${num(a.periods_per_year, 1)} trade days/yr (observed)`,
        lines(d, [ser(R.volatility, C.s), ser(a.ewma_vol, C.b, { dash: true })], (v) => pct(v, 0), { label: "Volatility" }) +
        legend([[`Rolling ${R.window}d`, C.s], ["EWMA RiskMetrics", C.b, 1]])),
      rollCard("Rolling max drawdown", "max_dd", (v) => pct(v), C.neg, { fill: true }),
      (() => { const bt = a.var_backtest, vm = a.var_models;
        if (!bt.forecast) return card("VaR backtest", "", `<p class="an-empty">Too few days for a VaR backtest.</p>`);
        const hitSet = new Set(bt.hit_index), rr = a.wealth.map((v, i) => (i ? v / a.wealth[i - 1] - 1 : null));
        const xsH = bt.hit_index, ysH = bt.hit_index.map((i) => rr[i]);
        return card("VaR 95% forecast & exceedances", `${bt.hits} hits / ${bt.n} days (expected ${num(bt.expected, 0)}) · forecast uses only prior ${R.window} days`,
          lines(d, [ser(bt.forecast, C.neg), ser(R.cvar95, C.ink, { dash: true })], (v) => pct(v, 1), { label: "VaR forecast" }) +
          `<div style="margin-top:-${H * 0}px">${scatter(xsH, ysH, (i) => d[Math.round(i)] || "", (v) => pct(v, 1), () => C.neg, { label: "Exceedance days" })}</div>` +
          table(["Test", "Statistic", "Result"], [
            ["Kupiec POF (χ²₁) — hit rate = 5%?", num(bt.kupiec.lr), verdict(bt.kupiec.p)],
            ["Exact binomial", "–", verdict(bt.kupiec.p_exact)],
            ["Christoffersen independence (χ²₁) — hits not clustered?", num(bt.independence.lr), verdict(bt.independence.p)],
            ["Conditional coverage (χ²₂)", num(bt.cc.lr), verdict(bt.cc.p)]]) +
          table(["Daily 95% model", "VaR", "CVaR"], [["Historical", pct(vm.historical, 2), pct(vm.cvar_historical, 2)], ["Gaussian", pct(vm.gaussian, 2), pct(vm.cvar_gaussian, 2)],
            ["Cornish-Fisher", vm.cf_valid ? pct(vm.cornish_fisher, 2) : "invalid (skew/kurt outside CF domain)", "–"], [`Student-t (ν=${num(vm.t_df, 1)})`, pct(vm.student_t, 2), "–"]]) +
          `<p class="an-note">Red dots: days the loss beat the prior-day VaR. Kupiec checks the count, Christoffersen checks clustering (Kupiec 1995; Christoffersen 1998).</p>`); })(),
      card("Rolling beta ± 95% (Newey-West)", `Full sample β = ${num(a.regression.beta)} (t=${num(a.regression.beta_t)}) · α = ${pct(a.regression.alpha_ann)}/yr (t=${num(a.regression.alpha_t)}) · NW lag ${a.regression.lag}`,
        lines(d, [ser(R.beta, C.s), ser(a.regression.rolling_beta_lo, C.b, { dash: true }), ser(a.regression.rolling_beta_hi, C.b, { dash: true })], (v) => num(v), { ref: 0, label: "Rolling beta" }) +
        `<p class="an-note">HAC standard errors (Newey & West 1987, Bartlett kernel, lag ⌊4(T/100)^(2/9)⌋ = ${a.regression.rolling_lag} per window). |t| &gt; 1.96 ≈ significant at 5%.</p>`),
      rollCard("Rolling alpha (Jensen, ann.)", "alpha", (v) => pct(v), C.s, { ref: 0, shade: a.regimes }),
      card("Rolling tail risk", `Skew ${num(last(R.skew))} · excess kurtosis ${num(last(R.kurt))}`,
        lines(d, [ser(R.skew, C.s), ser(R.kurt.map((v) => (v == null ? null : v / 5)), C.b, { dash: true })], (v) => num(v, 1), { ref: 0, label: "Tail" }) + legend([["Skewness", C.s], ["Excess kurtosis ÷5", C.b, 1]])),
    ]);
    html += sec("Regimes & risk models", [
      (() => { const h = a.hmm; if (!h.fitted) return card("Volatility regime (HMM)", "", `<p class="an-empty">Needs at least ~1 year of data.</p>`);
        const c = a.hmm_conditional;
        return card("Benchmark volatility regime (2-state HMM, out-of-sample)", `Calm σ ${pct(h.sd[0] * Math.sqrt(a.periods_per_year))} · turbulent σ ${pct(h.sd[1] * Math.sqrt(a.periods_per_year))} (ann.) · expected stay ${num(h.expected_duration[0], 0)} / ${num(h.expected_duration[1], 0)} days`,
          lines(d, [ser(h.p_high, C.neg, { fill: true })], (v) => pct(v, 0), { ref: 0.5, label: "P(turbulent)" }) +
          table(["Regime (known previous close)", "Days", "Strategy ann. return", "Ann. vol", "Sharpe"], ["Calm", "Turbulent"].map((k) => [k, c[k].days, pct(c[k].ann_return), pct(c[k].ann_vol), num(c[k].sharpe)])) +
          `<p class="an-note">Hamilton (1989) filter: P(turbulent) on day t uses only data up to t; the model is refit every ${h.refit_every} days on past data only. Smoothed (look-ahead) probabilities are never shown.</p>`); })(),
      (() => { const bl = a.basel; return card("Basel traffic light (99% VaR, last 250 days)", bl.current == null ? "Needs window + 250 days" :
          `<b style="color:${bl.zone === "green" ? "var(--pos)" : bl.zone === "yellow" ? "var(--warn)" : "var(--neg)"}">${bl.zone.toUpperCase()}</b> · ${bl.current} exceptions now · worst ${bl.worst} · red ${pct(bl.share_red, 0)} of the time`,
          lines(d, [ser(bl.count, C.ink)], (v) => v.toFixed(0), { ref: 4.5, label: "Basel exceptions" }) +
          `<p class="an-note">Exceptions of the prior-day 99% historical VaR in a rolling 250-day window. Green 0–4, yellow 5–9, red ≥10 (BCBS 1996). Expected count = 2.5.</p>`); })(),
      (() => { const k = a.kelly, e = a.evt; return card("Leverage & extreme tail", `Kelly f* = ${num(k.f)}× current exposure`,
          table(["Metric", "Value", "Meaning"], [
            ["Kelly leverage f* = m/σ²", `${num(k.f)}×`, "multiple of the CURRENT position size that maximises growth (Thorp 2006)"],
            ["Growth now (f=1)", pct(k.g_now), "g(f) = f·m − f²σ²/2, annualised log growth"],
            ["Growth at f*", pct(k.g_full), "= Sharpe²/2"], ["Growth at f*/2", pct(k.g_half), "¾ of max growth, half the volatility"],
            [`EVT 99% VaR / ES (GPD, ξ=${num(e.xi)})`, e.var == null ? "too few tail points" : `${pct(e.var, 2)} / ${pct(e.es, 2)}`, `peaks over the 95% loss threshold, ${e.n_tail} points (McNeil & Frey 2000)`]]) +
          `<p class="an-note">Kelly assumes the backtest mean is the true mean; estimation error makes full Kelly far too aggressive in practice. ξ &gt; 0 ⇒ heavy (power-law) tail.</p>`); })(),
      (() => { const s = a.serial; const acf = s.returns.acf || [];
        return card("Serial dependence", `Ljung-Box Q(${s.returns.m}) returns ${verdict(s.returns.p, "no autocorrelation", "autocorrelated")}`,
          bars(acf.map((_, i) => String(i + 1)), [{ v: acf, color: (v) => (Math.abs(v) > s.returns.band ? C.neg : C.s) }], (v) => num(v, 2)) +
          table(["Test", "Statistic", "Result"], [
            [`Ljung-Box Q(${s.returns.m}) on returns`, num(s.returns.q), verdict(s.returns.p, "independent", "autocorrelated")],
            [`Ljung-Box Q(${s.squared.m}) on squared returns`, num(s.squared.q), verdict(s.squared.p, "no vol clustering", "vol clustering")],
            [`ARCH LM (${s.arch.m} lags) = (T−m)R²`, num(s.arch.lm), verdict(s.arch.p, "no ARCH effect", "ARCH effect")]]) +
          `<p class="an-note">Bars: autocorrelation at lags 1..${s.returns.m}, red beyond ±1.96/√T. Autocorrelated returns make √T-annualised Sharpe and its SE misleading (Lo 2002). Tsay (2010) ch.2–3.</p>`); })(),
    ]);
    html += sec("Distribution", [
      card("Daily returns distribution", `mean ${pct(dist.mean, 3)} · sd ${pct(dist.std, 2)} · skew ${num(dist.skew)} · excess kurt ${num(dist.kurt)} · JB p ${num(dist.jb_p, 3)}`,
        hist(dist.counts, dist.edges, (v) => pct(v, 1), (v) => (v >= 0 ? C.s : C.neg), [[dist.var95, C.neg], [dist.mean, C.ink]]) +
        `<p class="an-note">VaR95 ${pct(dist.var95, 2)} · CVaR95 ${pct(dist.cvar95, 2)} · best ${pct(dist.best, 2)} · worst ${pct(dist.worst, 2)}. JB p &lt; 0.05 → returns are not normal.</p>`),
      card("Return quantiles by period", "Box = IQR, whiskers = 1.5×IQR", boxes(a.quantiles)),
      card("Omega curve", `Ω(0) = ${num(a.omega.omega_at_0)} (gains ÷ losses above/below threshold)`,
        lines(a.omega.threshold.map((v) => pct(v, 2)), [ser(a.omega.omega.map((v) => (v == null ? null : Math.min(v, 10))), C.s)], (v) => num(v, 1), { ref: 1, label: "Omega" })),
      card("Expected return by holding period", "Overlapping windows; 95% CI of the mean from a stationary bootstrap (Politis & Romano 1994)",
        table(["Obs. days", "Mean", "95% CI", "5%", "Median", "95%", "P(>0)"], a.horizons.map((h) => { const ci = a.horizon_ci[String(h.days)];
          return [h.days, pct(h.mean), ci ? `${pct(ci[0])} … ${pct(ci[1])}` : "–", pct(h.p5), pct(h.p50), pct(h.p95), pct(h.win, 0)]; })) +
        `<p class="an-note">Overlapping windows are not independent, so plain t-intervals would be too narrow; a CI spanning 0 means no reliable edge at that horizon.</p>`),
      card("QQ plot vs normal and Student-t", `Fitted ν = ${num(a.qq.t_df, 1)} (lower ν = fatter tails) · Blom positions${a.qq.active_only ? " · days in the market only (flat days excluded)" : ""}`,
        scatter(a.qq.normal, a.qq.sample, (v) => pct(v, 1), (v) => pct(v, 1), () => C.s, { diag: true, label: "QQ normal",
          lines: [{ xs: a.qq.normal, ys: a.qq.student_t, color: C.b, dash: true }] }) +
        legend([["Sample vs normal", C.s], ["Fitted t vs normal", C.b, 1]]) +
        `<p class="an-note">Points bending away from the diagonal at the ends = fat tails. If they follow the dashed t-curve, a Student-t describes the tails well.</p>`),
      card("Hill tail index (left tail)", a.hill.alpha_star ? `α ≈ ${num(a.hill.alpha_star)} ± ${num(a.hill.se_star)} at k=${a.hill.k_star} · α<4 ⇒ kurtosis unstable, α<2 ⇒ infinite variance` : "Too few losses",
        a.hill.k.length ? lines(a.hill.k.map(String), [ser(a.hill.alpha, C.neg)], (v) => num(v, 1), { label: "Hill plot" }) + `<p class="an-note">Read α where the curve is flat (Hill 1975). x-axis = number of largest losses used.</p>` : ""),
    ]);
    html += (() => { const m = a.drawdown_metrics, rs = a.relative_stats;
      return sec("Drawdown & benchmark statistics", [
        card("Drawdown statistics", `Actual MDD deeper than ${pct(1 - m.mdd_percentile, 0)} of random paths with the same drift and volatility`,
          table(["Metric", "Value", "Meaning"], [
            ["CAGR", pct(m.cagr), ""], ["Max drawdown", pct(m.max_dd), ""], ["Calmar", num(m.calmar), "CAGR ÷ |MDD|"],
            ["Ulcer index", num(m.ulcer_index), "RMS of drawdown % (Martin & McCann 1989)"], ["Martin ratio", num(m.martin), "CAGR% ÷ Ulcer"],
            ["CDaR 95%", pct(m.cdar95), "mean of worst 5% drawdown days (Chekhlov et al. 2005)"],
            ["Expected MDD (Brownian)", pct(m.expected_mdd), `90% range ${pct(m.mdd_p05)} … ${pct(m.mdd_p95)} (Magdon-Ismail 2004)`],
            ["Expected MDD if zero drift", pct(m.expected_mdd_zero_drift), "1.2533·σ·√T"],
            ["95th pct drawdown per episode", pct(a.episodes.dd_q == null ? null : -a.episodes.dd_q), `${a.episodes.episodes} episodes (AFML ch.14)`],
            ["95th pct time under water", a.episodes.tuw_q_days == null ? "–" : `${num(a.episodes.tuw_q_days, 0)} calendar days`, a.episodes.last_open ? "last episode still open (counted to the last date)" : ""]])),
        card("Relative to benchmark", `Up capture ${num(rs.up_capture)} · down capture ${num(rs.down_capture)} (monthly, ${rs.up_months}↑/${rs.down_months}↓)`,
          scatter(rs.scatter.bench, rs.scatter.strategy, (v) => pct(v, 0), (v) => pct(v, 0), (i) => (rs.scatter.bench[i] >= 0 ? C.pos : C.neg), { diag: true, zero: true, label: "Monthly capture" }) +
          table(["Metric", "Value"], [["Tracking error (ann.)", pct(rs.tracking_error)], ["Information ratio", num(rs.information_ratio)],
            ["Up-market beta", num(rs.up_beta)], ["Down-market beta", num(rs.down_beta)], ["Up − down capture", num(rs.capture_spread)]]) +
          `<p class="an-note">Monthly strategy vs benchmark return. Good asymmetry = up capture above down capture (Bacon 2008). With buy & hold of the same instrument as benchmark, a long/flat strategy cannot exceed ~1 on either.</p>`),
      ]); })();
    html += sec("Crisis periods", [
      card("Crisis summary", `${a.crises.length} known stress windows in this data`,
        a.crises.length ? hbars(a.crises.map((c) => ({ label: c.name, values: [{ v: c.strategy, color: C.s }, { v: c.benchmark, color: C.b }] })), (v) => pct(v)) + legend([["Strategy", C.s], ["Benchmark", C.b]]) +
          table(["Window", "Dates", "Strategy", "Benchmark", "Strategy max DD"], a.crises.map((c) => [esc(c.name), `${c.start} → ${c.end}`, pct(c.strategy), pct(c.benchmark), pct(c.strategy_dd)]))
          : `<p class="an-empty">Data does not cover any listed crisis window.</p>`),
    ]);
    if (t.n) {
      const mc = t.monthly_count, nh = histOf(t.notional.values.map((v) => Math.log10(Math.max(v, 1))), 40), hh = histOf(t.holding_hours.values, 40);
      html += sec("Execution", [
        card("Trade P&L distribution", `${t.n} trades · mean ${formatMoney(t.pnl_hist.mean)} · median ${formatMoney(t.pnl_hist.median)}`,
          hist(t.pnl_hist.counts, t.pnl_hist.edges, formatMoney, (v) => (v >= 0 ? C.s : C.neg), [[0, C.ink]])),
        card("Cumulative trade P&L", `Net ${formatMoney(t.cum_pnl.pnl[t.cum_pnl.pnl.length - 1])}`,
          lines(t.cum_pnl.time.map((s) => new Date(s * 1000).toISOString().slice(0, 10)), [ser(t.cum_pnl.pnl, C.s, { fill: true })], formatMoney, { ref: 0, label: "Cumulative trade P&L" })),
        card("Transaction costs", `Total ${formatMoney(t.total_cost)} · ${pct(t.cost_share)} of gross |P&L|`,
          lines(t.cum_pnl.time.map((s) => new Date(s * 1000).toISOString().slice(0, 10)), [ser(t.cum_cost, C.neg, { fill: true })], formatMoney, { label: "Costs" })),
        card("Monthly trade frequency", `Average ${num(mc.mean, 1)} trades / month`, bars(mc.month, [{ v: mc.count, color: C.s }], (v) => v.toFixed(0))),
        card("Holding period", `Mean ${num(t.holding_hours.mean, 1)}h · median ${num(t.holding_hours.median, 1)}h`, hist(hh.counts, hh.edges, (v) => `${v.toFixed(1)}h`, () => C.s)),
        card("Trade size (notional, log scale)", `Median ${formatMoney(t.notional.median)} · P90 ${formatMoney(t.notional.p90)} · P99 ${formatMoney(t.notional.p99)}`,
          hist(nh.counts, nh.edges, (v) => formatMoney(10 ** v), () => C.s)),
        ...(() => { const s = a.trade_stats; if (!s || s.n < 2) return [];
          const win = (i) => (s.pnl[i] > 0 ? C.pos : C.neg), days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
          const hw = {}; s.hour_weekday.forEach((c) => (hw[`${c.day}-${c.hour}`] = c));
          const m = Math.max(1e-9, ...s.hour_weekday.map((c) => Math.abs(c.pnl)));
          const hwRows = [0, 1, 2, 3, 4, 5, 6].filter((dd) => s.hour_weekday.some((c) => c.day === dd));
          return [
            card("Trade statistics", `Expectancy ${formatMoney(s.expectancy)} ± ${formatMoney(1.96 * s.expectancy_se)} (95%)`,
              table(["Metric", "Value", "Meaning"], [
                ["t-stat of mean P&L", num(s.t_stat), "> 2 ≈ edge unlikely to be luck (before multiple-testing)"], ["SQN (n capped at 100)", num(s.sqn100), "Van Tharp"],
                ["Payoff ratio", num(s.payoff), "avg win ÷ avg loss"], ["Kelly fraction", pct(s.kelly), "W − (1−W)/R; backtest Kelly is optimistic, use ≤ half"],
                ["Gross / cost per trade", `${formatMoney(s.gross_per_trade)} / ${formatMoney(s.cost_per_trade)}`, ""],
                ["Break-even extra cost / trade", formatMoney(s.breakeven_extra_cost), "more cost than this per trade wipes out the edge"],
                ["Win rate (95% CI)", a.win_ci.n ? `${pct(a.win_ci.p)} [${pct(a.win_ci.wilson[0])} … ${pct(a.win_ci.wilson[1])}]` : "–", `Wilson score; Clopper-Pearson ${a.win_ci.n ? `${pct(a.win_ci.clopper_pearson[0])} … ${pct(a.win_ci.clopper_pearson[1])}` : "–"}`],
                ["Edge ratio (MFE/MAE in ATR)", num(s.edge.e_ratio), s.edge.e_ratio == null ? "needs ≥5 trades with ATR" : `avg MFE ${num(s.edge.mfe_atr)} ATR vs MAE ${num(s.edge.mae_atr)} ATR; >1 = price moves your way more than against`],
                ["Est. √-law impact (Y=1)", a.impact.n ? `${formatMoney(a.impact.per_trade)}/trade` : "–", a.impact.n ? `I = Y·σ_D·√(Q/V_D), round trip; median size ${pct(a.impact.median_participation, 3)} of daily volume, max ${pct(a.impact.max_participation, 2)}; total ${formatMoney(a.impact.total)} = ${pct(a.impact.share_of_gross)} of |net P&L before commission| (not modelled by the engine unless impact slippage is on)` : "no volume data"],
                ["Runs test z",`${num(s.runs.z)}${s.runs.reliable ? "" : " (few trades)"}`, verdict(s.runs.p, "wins/losses look independent", "streaky / dependent")]])),
            (() => { const sr = a.strategy_risk; if (!sr || !sr.targets) return card("Strategy risk (AFML ch.15)", "", `<p class="an-empty">Needs ≥10 trades with both wins and losses.</p>`);
              return card("Strategy risk: how fragile is the hit rate? (AFML ch.15)", `${num(sr.bets_per_year, 0)} bets/yr · hit rate ${pct(sr.hit_rate)} · break-even ${pct(sr.breakeven_hit_rate)}`,
                table(["Target Sharpe", "Hit rate needed", "P(true hit rate below it)"], sr.targets.map((t) => [num(t.target_sr, 1), pct(t.needed_hit_rate), t.p_failure == null ? "unreachable" :
                  `<span style="color:${t.p_failure > 0.05 ? "var(--neg)" : "var(--pos)"}">${pct(t.p_failure)}</span>`])) +
                table(["Metric", "Value", "Meaning"], [
                  ["Implied Sharpe from p, avg win/loss, frequency", num(sr.implied_sr), "((π⁺−π⁻)p+π⁻) / ((π⁺−π⁻)√(p(1−p))) · √n"],
                  ["Avg win / avg loss (return on equity)", `${pct(sr.avg_win, 2)} / ${pct(sr.avg_loss, 2)}`, "zero-P&L trades count as losses (AFML)"],
                  ["HHI of winning returns", num(sr.hhi_pos), "0 = profits spread evenly, 1 = one trade made it all"],
                  ["HHI of losing returns", num(sr.hhi_neg), ""], ["HHI of trades per month", num(sr.hhi_time), "high = trading clustered in a few months"]]) +
                `<p class="an-note">P(failure) = Jeffreys posterior probability that the true hit rate is below what the target needs, holding payoffs and frequency fixed. López de Prado flags &gt; 5% as too risky. (His printed snippet 15.5 misuses p(1−p) as a std; not copied.)</p>`); })(),
            card("MAE vs final P&L", "Each dot is a trade (green win, red loss). Winners rarely going deep red ⇒ room to tighten the stop",
              scatter(s.mae, s.pnl, formatMoney, formatMoney, win, { zero: true, label: "MAE scatter" }) + `<p class="an-note">MAE is cut off by the stop in use, so it cannot judge a wider stop (Sweeney 1996).</p>`),
            card("MFE vs final P&L", "Distance below the dashed diagonal = profit given back before exit",
              scatter(s.mfe, s.pnl, formatMoney, formatMoney, win, { diag: true, zero: true, label: "MFE scatter" })),
            card("P&L by weekday × hour of entry (chart time: New York for futures, UTC for crypto)", "Cell = summed P&L, number = trades. Many cells ⇒ some look good by chance",
              `<div class="an-scroll"><table class="an-heat"><thead><tr><th></th>${Array.from({ length: 24 }, (_, h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${
                hwRows.map((dd) => `<tr><th>${days[dd]}</th>${Array.from({ length: 24 }, (_, h) => { const c = hw[`${dd}-${h}`];
                  return c ? `<td title="${formatMoney(c.pnl)} · ${c.n} trades" style="background:${c.pnl >= 0 ? `rgba(30,127,79,${0.15 + 0.7 * c.pnl / m})` : `rgba(194,59,51,${0.15 + 0.7 * -c.pnl / m})`}">${c.n}</td>` : "<td></td>"; }).join("")}</tr>`).join("")}</tbody></table></div>`),
          ]; })(),
      ]);
    }
    html += mlSection(a.ml);
    html += overallSummary(a, { last, avg, lastW, lastB, R });
    el.innerHTML = html;
    drawIn(el);
  };

  // ---- plain-language meaning of each card, from this run's numbers ----
  function buildMeanings(a, { last, avg, lastW, lastB, R }) {
    const P = (v, d = 1) => pct(v, d), N = (v, d = 2) => num(v, d);
    const share = (v, f) => { const x = v.filter((q) => q != null); return x.length ? x.filter(f).length / x.length : null; };
    const t = a.trades || {}, dist = a.distribution || {}, tu = a.time_underwater || {}, ev = a.drawdown_events || {};
    const rs = a.relative_stats || {}, dm = a.drawdown_metrics || {}, reg = a.regression || {}, ts = a.trade_stats || {};
    const sr = a.strategy_risk || {}, k = a.kelly || {}, hc = a.hmm_conditional || {}, bt = a.var_backtest || {}, s = a.serial || {};
    const minDD = Math.min(...a.drawdown), minB = Math.min(...a.benchmark_drawdown);
    return {
      "Cumulative returns": () => lastW - 1 > lastB - 1
        ? `Chiến lược lãi ${P(lastW - 1)} so với ${P(lastB - 1)} của mua-giữ: hơn ${P(lastW - lastB)} trên cùng dữ liệu.`
        : `Chiến lược (${P(lastW - 1)}) kém mua-giữ (${P(lastB - 1)}): cầm thẳng thị trường còn tốt hơn.`,
      "Cumulative log returns": () => { const L = a.log_wealth, h = Math.floor(L.length / 2), g1 = L[h] - L[0], g2 = L[L.length - 1] - L[h];
        return `Nửa đầu tăng ${N(g1, 3)}, nửa sau ${N(g2, 3)} (log). ${g2 < g1 * 0.5 ? "Tăng trưởng chậm lại rõ ở nửa sau: lợi thế có thể đang mòn." : g2 > g1 * 1.5 ? "Nửa sau tăng nhanh hơn: kết quả phụ thuộc giai đoạn gần đây." : "Hai nửa tương đương: tăng trưởng khá đều."}`; },
      "Relative performance vs benchmark": () => last(a.relative) > 0 ? `Cuối kỳ đang hơn mua-giữ ${P(last(a.relative))}; đường đi lên = phần vượt trội tích lũy dần.` : `Cuối kỳ đang kém mua-giữ ${P(last(a.relative))}.`,
      "Cumulative returns with benchmark regimes": () => { const st = a.regime_stats, ks = ["Bull", "Sideways", "Bear"].filter((x) => st[x].share > 0.05);
        const best = ks.reduce((x, y) => (st[y].ann_return > st[x].ann_return ? y : x)), worst = ks.reduce((x, y) => (st[y].ann_return < st[x].ann_return ? y : x));
        const VN = { Bull: "tăng", Sideways: "đi ngang", Bear: "giảm" };
        return `Lãi nhất khi thị trường ${VN[best]} (${P(st[best].ann_return)}/năm), kém nhất khi ${VN[worst]} (${P(st[worst].ann_return)}/năm)${st[worst].ann_return < 0 ? ": chiến lược phụ thuộc trạng thái thị trường." : "; vẫn dương ở mọi trạng thái."}`; },
      "Annual returns": () => { const y = a.annual.strategy, b = a.annual.benchmark, pos = y.filter((v) => v > 0).length, beat = y.filter((v, i) => v > b[i]).length;
        return `${pos}/${y.length} năm có lãi, ${beat}/${y.length} năm hơn mua-giữ. ${pos / y.length >= 0.7 ? "Lãi đều qua các năm." : "Lãi tập trung ở một số năm: kiểm tra xem bỏ năm tốt nhất còn lãi không."}`; },
      "Monthly returns heatmap": () => { const v = a.monthly_heatmap.values.flat().filter((x) => x != null), pm = v.filter((x) => x > 0).length / v.length;
        return `${P(pm, 0)} số tháng có lãi. ${pm >= 0.6 ? "Phần lớn tháng dương: đường vốn mượt." : pm < 0.5 ? "Hơn nửa số tháng lỗ: lãi đến từ ít tháng thắng lớn, cần chịu được chuỗi tháng xấu." : "Gần chia đôi: lãi dựa vào biên độ tháng thắng lớn hơn tháng thua."}`; },
      "Drawdown": () => `Sụt sâu nhất ${P(minDD)} so với ${P(minB)} của mua-giữ: ${minDD > minB ? "nông hơn, chiến lược giảm được rủi ro so với cầm thị trường." : "sâu hơn, chiến lược rủi ro hơn cả cầm thị trường."}`,
      "Drawdown recovery": () => `Trung vị ${N(ev.median_recovery_days, 0)} ngày để lấy lại đỉnh cũ qua ${ev.count} lần sụt.${(ev.events || []).some((e) => e.open) ? " Lần sụt gần nhất vẫn chưa hồi phục." : ""}`,
      "Time under water": () => `${P(tu.share, 0)} thời gian đường vốn nằm dưới đỉnh cũ, lâu nhất ${tu.longest} ngày. ${tu.share > 0.7 ? "Phần lớn thời gian ở trạng thái thua lỗ so với đỉnh: rất khó giữ kỷ luật khi chạy thật." : "Mức chấp nhận được."}`,
      "Rolling Sharpe": () => { const sh = share(R.sharpe, (v) => v > 0);
        return `${P(sh, 0)} các cửa sổ ${R.window} ngày có Sharpe dương; hiện tại ${N(last(R.sharpe))}. ${sh >= 0.8 ? "Lợi thế ổn định theo thời gian." : sh < 0.6 ? "Lợi thế bật tắt theo giai đoạn: không ổn định." : "Có những giai đoạn mất lợi thế."}`; },
      "Rolling Sortino": () => `Hiện ${N(last(R.sortino))} so với trung bình ${N(avg(R.sortino))}: ${last(R.sortino) < avg(R.sortino) ? "giai đoạn gần đây lỗ nặng hơn bình thường." : "giai đoạn gần đây tốt hơn bình thường."}`,
      "Volatility": () => { const r = last(R.volatility) / avg(R.volatility);
        return `Vol hiện bằng ${N(r)}× mức trung bình. ${r > 1.3 ? "Rủi ro lúc này cao hơn hẳn thường lệ: cân nhắc giảm size." : r < 0.7 ? "Đang yên ắng hơn thường lệ; vol thường quay về trung bình." : "Ở mức bình thường."}`; },
      "Rolling max drawdown": () => `Sụt trong cửa sổ hiện tại ${P(last(R.max_dd))}, tệ nhất từng thấy ${P(Math.min(...R.max_dd.filter((v) => v != null)))}.`,
      "VaR 95%": () => bt.forecast ? `${bt.hits} ngày lỗ vượt VaR so với ${N(bt.expected, 0)} dự kiến. ${bt.kupiec.p < 0.05 ? "VaR đánh giá sai mức rủi ro (Kupiec bác bỏ)." : "Số lần vượt khớp kỳ vọng."} ${bt.independence.p < 0.05 ? "Các ngày lỗ lớn dồn cục lại." : "Ngày lỗ lớn không dồn cục."}` : "",
      "Rolling beta": () => `β = ${N(reg.beta)} (t ${N(reg.beta_t, 1)}): ${Math.abs(reg.beta - 1) < 0.3 && reg.beta_t > 2 ? "gần như cầm thị trường;" : reg.beta_t > 2 ? `mỗi 1% thị trường đi, chiến lược đi ~${N(reg.beta)}%;` : "ít phụ thuộc thị trường;"} alpha ${P(reg.alpha_ann)}/năm với t ${N(reg.alpha_t, 1)} ${Math.abs(reg.alpha_t) >= 2 ? "(có ý nghĩa)." : "(chưa phân biệt được với 0: phần lãi giải thích được bằng beta)."}`,
      "Rolling alpha": () => `${P(share(R.alpha, (v) => v > 0), 0)} các cửa sổ có alpha dương.`,
      "Rolling tail risk": () => `Độ lệch hiện ${N(last(R.skew))}: ${last(R.skew) < -0.5 ? "đuôi lỗ dài, thỉnh thoảng có ngày lỗ rất nặng." : last(R.skew) > 0.5 ? "đuôi lãi dài, kiểu lãi ít ngày nhưng lớn." : "khá cân."}`,
      "Benchmark volatility regime": () => hc.Calm ? `Sharpe ${N(hc.Calm.sharpe)} khi thị trường yên, ${N(hc.Turbulent.sharpe)} khi hỗn loạn. ${hc.Turbulent.sharpe < 0 && hc.Calm.sharpe > 0 ? "Chiến lược thua khi thị trường hỗn loạn: cân nhắc giảm size hoặc tắt khi P(turbulent) cao." : hc.Turbulent.sharpe > hc.Calm.sharpe ? "Hưởng lợi khi thị trường hỗn loạn." : "Hoạt động ở cả hai trạng thái."}` : "",
      "Basel traffic light": () => a.basel.zone ? `Vùng ${a.basel.zone}: ${a.basel.zone === "green" ? "mô hình rủi ro đáng tin." : a.basel.zone === "yellow" ? "lỗ vượt VaR nhiều hơn mong đợi, cần theo dõi." : "VaR đánh giá thấp rủi ro nghiêm trọng."}` : "",
      "Leverage & extreme tail": () => `Kelly f* = ${N(k.f)}×. ${k.f < 1 ? "Size hiện tại LỚN hơn mức tối ưu tăng trưởng: đang chịu thêm rủi ro mà không thêm lãi kỳ vọng." : k.f > 2 ? "Size hiện tại nhỏ hơn nhiều mức Kelly; nhưng Kelly dựa trên trung bình backtest nên luôn lạc quan, đừng dùng quá ½." : "Size gần mức hợp lý (½–1 Kelly)."}`,
      "Serial dependence": () => s.returns ? (s.returns.p < 0.05 ? "Lợi nhuận ngày có tự tương quan: Sharpe nhân √T có thể bị phóng đại hoặc thu nhỏ." : "Lợi nhuận ngày độc lập: các chỉ số theo năm đáng tin.") + (s.squared && s.squared.p < 0.05 ? " Vol dồn cụm: ngày biến động lớn thường đi liền nhau." : "") : "",
      "Daily returns distribution": () => `Độ lệch ${N(dist.skew)}, độ nhọn dư ${N(dist.kurt)}. ${dist.skew < 0 && dist.kurt > 3 ? "Lỗ lớn hiếm nhưng nặng hơn phân phối chuẩn dự báo: VaR chuẩn sẽ đánh giá thấp rủi ro." : dist.kurt > 3 ? "Đuôi dày: ngày cực đoan xảy ra thường hơn chuẩn." : "Gần phân phối chuẩn."}`,
      "Return quantiles by period": () => "Hộp càng dài theo khung thời gian lớn = kết quả càng khó đoán; hộp nằm hẳn trên 0 ở khung dài = kiên nhẫn được thưởng.",
      "Omega curve": () => `Ω(0) = ${N(a.omega.omega_at_0)}: ${a.omega.omega_at_0 > 1 ? `tổng lãi gấp ${N(a.omega.omega_at_0)} lần tổng lỗ.` : "tổng lỗ lớn hơn tổng lãi."}`,
      "Expected return by holding period": () => { const ok = a.horizons.find((h) => { const ci = a.horizon_ci[String(h.days)]; return ci && ci[0] > 0; });
        return ok ? `Từ khung ${ok.days} ngày trở lên, khoảng tin cậy của lợi nhuận nằm hẳn trên 0: cần giữ chiến lược ít nhất chừng đó để thấy lợi thế.` : "Ở mọi khung, khoảng tin cậy còn chạm 0: chưa có lợi thế chắc chắn ở khung nào."; },
      "QQ plot": () => `ν = ${N(a.qq.t_df, 1)}: ${a.qq.t_df < 5 ? "đuôi rất dày, sự kiện cực đoan thường xuyên." : "đuôi gần chuẩn."}`,
      "Hill tail index": () => a.hill.alpha_star ? `α ≈ ${N(a.hill.alpha_star)}: ${a.hill.alpha_star < 2 ? "phương sai về lý thuyết không hữu hạn, Sharpe/vol là số không ổn định." : a.hill.alpha_star < 4 ? "độ nhọn không ổn định; tin VaR lịch sử hơn VaR chuẩn." : "đuôi lỗ không quá dày."}` : "",
      "Drawdown statistics": () => `Sụt thật sâu hơn ${P(1 - dm.mdd_percentile, 0)} các đường ngẫu nhiên cùng drift và vol: ${dm.mdd_percentile < 0.1 ? "sụt sâu bất thường so với kỳ vọng, có thể do lợi thế bất ổn." : dm.mdd_percentile > 0.9 ? "sụt nông hơn kỳ vọng: backtest có thể may mắn, đời thật sẽ sụt sâu hơn." : "trong vùng bình thường."} Calmar ${N(dm.calmar)}.`,
      "Relative to benchmark": () => `Ăn ${N(rs.up_capture)} phần tháng thị trường tăng, chịu ${N(rs.down_capture)} phần tháng giảm. ${rs.up_capture > rs.down_capture ? "Bất đối xứng tốt: lãi khi tăng nhiều hơn mất khi giảm." : "Bất đối xứng xấu: mất khi giảm nhiều hơn ăn khi tăng."}`,
      "Crisis summary": () => a.crises.length ? `Hơn mua-giữ ở ${a.crises.filter((c) => c.strategy > c.benchmark).length}/${a.crises.length} giai đoạn khủng hoảng.` : "",
      "Trade P&L distribution": () => t.pnl_hist ? (t.pnl_hist.median < 0 && t.pnl_hist.mean > 0 ? "Lệnh điển hình lỗ, lãi đến từ ít lệnh thắng lớn: dễ nản khi chạy thật, không được bỏ lệnh." : t.pnl_hist.median > 0 ? "Lệnh điển hình lãi: tỉ lệ thắng là nguồn lợi thế." : "Cả lệnh điển hình lẫn trung bình đều lỗ.") : "",
      "Cumulative trade P&L": () => "Đường thẳng đều = lợi thế ổn định theo số lệnh; bậc thang lớn = phụ thuộc vài lệnh.",
      "Transaction costs": () => `Phí ăn ${P(t.cost_share)} tổng |P&L| gộp. ${t.cost_share > 0.3 ? "Phí rất nặng: tăng trượt giá một chút có thể xóa lợi thế." : "Phí ở mức chịu được."}`,
      "Monthly trade frequency": () => `Trung bình ${N(t.monthly_count.mean, 1)} lệnh/tháng: ${t.monthly_count.mean < 4 ? "ít lệnh, mỗi tháng là mẫu nhỏ." : "đủ lệnh để thống kê có nghĩa."}`,
      "Holding period": () => `Giữ lệnh trung vị ${N(t.holding_hours.median, 1)} giờ.`,
      "Trade size": () => t.notional && t.notional.p99 / t.notional.median > 5 ? "Kích thước lệnh chênh lệch lớn: vài lệnh to chi phối kết quả." : "Kích thước lệnh đều.",
      "Trade statistics": () => `t của lợi nhuận/lệnh = ${N(ts.t_stat)}: ${ts.t_stat > 2 ? "lợi thế khó là may mắn (chưa tính số lần thử)." : "chưa đủ bằng chứng là có lợi thế."} Thêm ${formatMoney(ts.breakeven_extra_cost)} phí mỗi lệnh là hết lãi.`,
      "Strategy risk": () => sr.hit_rate != null ? `Tỉ lệ thắng ${P(sr.hit_rate)} so với mức hòa vốn ${P(sr.breakeven_hit_rate)}: biên an toàn ${P(sr.hit_rate - sr.breakeven_hit_rate)}. ${sr.hit_rate - sr.breakeven_hit_rate < 0.03 ? "Rất mỏng: chỉ cần thắng ít đi vài lệnh là lỗ." : "Có khoảng đệm."}` : "",
      "MAE vs final P&L": () => "Lệnh thắng hiếm khi âm sâu ⇒ có thể siết stop; lệnh thua thường âm sâu ngay ⇒ stop đang làm việc.",
      "MFE vs final P&L": () => "Chấm nằm xa dưới đường chéo = lãi đã có rồi trả lại: xem xét chốt lời sớm hơn hoặc trailing stop.",
      "P&L by weekday": () => "Nhiều ô nên vài ô trông tốt chỉ do ngẫu nhiên; chỉ tin mẫu theo giờ khi có lý do thị trường.",
    };
  }

  // ---- one big box: what the whole Analytics tab says about this backtest ----
  function overallSummary(a, { last, R, lastW, lastB }) {
    const N = (v, d = 2) => num(v, d), P = (v, d = 1) => pct(v, d), items = [];
    const add = (ok, area, text) => ok != null && items.push({ ok, area, text });
    try { add(lastW > lastB, "Lợi nhuận", lastW > lastB ? `Hơn mua-giữ ${P(lastW - lastB)} trên cùng dữ liệu.` : `Kém mua-giữ ${P(lastB - lastW)}: cầm thị trường còn tốt hơn.`); } catch (e) {}
    try { const x = R.sharpe.filter((v) => v != null), sh = x.filter((v) => v > 0).length / x.length; add(sh >= 0.7, "Ổn định", `${P(sh, 0)} các cửa sổ ${R.window} ngày có Sharpe dương.`); } catch (e) {}
    try { const y = a.annual.strategy, pos = y.filter((v) => v > 0).length; add(pos / y.length >= 0.7, "Theo năm", `${pos}/${y.length} năm có lãi.`); } catch (e) {}
    try { const dd = Math.min(...a.drawdown), bd = Math.min(...a.benchmark_drawdown); add(dd > bd, "Sụt giảm", `Sụt sâu nhất ${P(dd)} so với ${P(bd)} của mua-giữ.`); } catch (e) {}
    try { const g = a.regression; add(Math.abs(g.alpha_t) >= 2 && g.alpha_ann > 0, "Alpha", Math.abs(g.alpha_t) >= 2 && g.alpha_ann > 0 ? `Alpha ${P(g.alpha_ann)}/năm có ý nghĩa (t ${N(g.alpha_t, 1)}).` : `Alpha chưa có ý nghĩa (t ${N(g.alpha_t, 1)}), β ${N(g.beta)}: lãi chủ yếu từ việc nắm thị trường.`); } catch (e) {}
    try { const m = a.ml && a.ml.attribution; if (m && Math.abs(m.timing_t) >= 2) add(m.timing_gamma > 0, "Hành vi", m.timing_gamma > 0 ? "Như mua quyền chọn: lãi khi thị trường biến động mạnh." : "Như bán quyền chọn: thiệt khi thị trường biến động mạnh (Treynor-Mazuy)."); } catch (e) {}
    try { const c = a.hmm_conditional; if (c && c.Calm) add(c.Turbulent.sharpe > 0, "Chế độ", `Sharpe khi thị trường hỗn loạn ${N(c.Turbulent.sharpe)}, khi yên ${N(c.Calm.sharpe)}.`); } catch (e) {}
    try { const d = a.distribution; add(!(d.skew < -0.5 && d.kurt > 3), "Đuôi rủi ro", d.skew < -0.5 && d.kurt > 3 ? `Đuôi lỗ dày (lệch ${N(d.skew)}, nhọn ${N(d.kurt)}): ngày lỗ cực đoan nặng hơn chuẩn.` : `Đuôi không quá xấu (lệch ${N(d.skew)}).`); } catch (e) {}
    try { const b = a.var_backtest; if (b.forecast) add(b.kupiec.p >= 0.05 && b.independence.p >= 0.05, "Mô hình rủi ro", b.kupiec.p >= 0.05 && b.independence.p >= 0.05 ? "VaR 95% dự báo đúng số lần lỗ lớn." : "VaR đánh giá sai hoặc lỗ lớn dồn cục: đừng tin VaR đơn giản."); } catch (e) {}
    try { const k = a.kelly; add(k.f >= 1, "Khối lượng", k.f >= 1 ? `Size hiện tại ≤ Kelly (f* ${N(k.f)}×).` : `Size hiện tại vượt Kelly (f* ${N(k.f)}×): rủi ro thêm mà không thêm lãi kỳ vọng.`); } catch (e) {}
    try { const t = a.trades; if (t && t.n) add(t.cost_share <= 0.3, "Chi phí", `Phí ăn ${P(t.cost_share)} của P&L gộp.`); } catch (e) {}
    try { const s = a.trade_stats; if (s && s.n > 1) add(s.t_stat > 2, "Bằng chứng", `t lợi nhuận/lệnh ${N(s.t_stat)} ${s.t_stat > 2 ? "(> 2)." : "(< 2: chưa đủ)."}`); } catch (e) {}
    try { const m = a.ml; if (m && m.classifiers) { const sig = m.classifiers.some((c) => c.auc_p_holm < 0.05); items.push({ ok: null, area: "Học máy", text: sig ? "Trạng thái thị trường hôm trước có báo trước ngày lãi: có thể thử bộ lọc (kiểm ngoài mẫu trước)." : "Trạng thái thị trường hôm trước không báo trước ngày lãi: bộ lọc theo thị trường khó cải thiện." }); } } catch (e) {}
    const good = items.filter((x) => x.ok === true), bad = items.filter((x) => x.ok === false);
    const ratio = good.length / Math.max(1, good.length + bad.length);
    const tone = ratio >= 0.7 ? "pos" : ratio >= 0.45 ? "warn" : "neg";
    const label = ratio >= 0.7 ? "Hồ sơ rủi ro–lợi nhuận tốt" : ratio >= 0.45 ? "Có điểm mạnh nhưng còn điểm yếu rõ" : "Hồ sơ yếu";
    const top = bad.slice(0, 2).map((x) => x.area.toLowerCase()).join(" và ");
    const li = (x) => `<li><b>${x.area}:</b> ${x.text}</li>`;
    return `<h3 class="an-sec">Tổng kết Analytics</h3><div class="an-summary">
      <div class="vd-head vd-bg-${tone}"><div class="vd-label">${label}</div>
        <div class="vd-sentence">${good.length} điểm mạnh, ${bad.length} điểm yếu trên ${good.length + bad.length} mặt đo.${top ? ` Cần xem trước: ${top}.` : ""}</div>
        <div class="vd-meta">Tự động từ các ô ở trên, cùng dữ liệu → cùng câu chữ. Đây là mô tả quá khứ, không phải bảo đảm tương lai; phán quyết đầy đủ ở tab Kết luận.</div></div>
      <div class="vd-cols"><section><h3>Điểm mạnh</h3>${good.length ? `<ul>${good.map(li).join("")}</ul>` : '<p class="an-empty">Chưa có.</p>'}</section>
        <section><h3>Điểm yếu</h3>${bad.length ? `<ul>${bad.map(li).join("")}</ul>` : '<p class="an-empty">Không phát hiện.</p>'}</section></div>
      ${items.filter((x) => x.ok === null).map((x) => `<p class="an-note"><b>${x.area}:</b> ${x.text}</p>`).join("")}</div>`;
  }

  // ---- machine learning on the daily returns (core/analytics_ml.py) ----
  function mlSection(m) {
    if (!m) return "";
    if (m.error) return `<p class="an-note">ML view unavailable: ${esc(m.error)}</p>`;
    const f = (v, d = 2) => (v == null || !isFinite(v) ? "–" : Number(v).toFixed(d));
    const at = m.attribution, L = m.labels;
    const sig = (t) => Math.abs(t) >= 2;
    const cards = [];
    cards.push(card("Linear regression · alpha, beta, market timing", "Newey-West t (5 lags); Treynor-Mazuy 1966",
      `<div class="ml-kpis"><div><span>Alpha / năm</span><b class="${sig(at.alpha_t) ? (at.alpha_ann > 0 ? "pos" : "neg") : ""}">${f(at.alpha_ann * 100, 1)}%</b><small>t ${f(at.alpha_t, 1)}</small></div>
        <div><span>Beta với ${"thị trường"}</span><b>${f(at.beta)}</b><small>t ${f(at.beta_t, 1)} · R² ${f(at.r2)}</small></div>
        <div><span>Timing γ (b²)</span><b class="${sig(at.timing_t) ? (at.timing_gamma > 0 ? "pos" : "neg") : ""}">${f(at.timing_gamma, 1)}</b><small>t ${f(at.timing_t, 1)}</small></div></div>
       <p class="an-note">${sig(at.alpha_t) && at.alpha_ann > 0 ? "Alpha dương có ý nghĩa: lãi không chỉ đến từ việc nắm thị trường." : "Alpha không có ý nghĩa: phần lãi giải thích được bằng beta × thị trường."}
         ${sig(at.timing_t) ? (at.timing_gamma > 0 ? " γ > 0: chiến lược như mua quyền chọn (lãi nhiều khi thị trường biến động mạnh cả hai chiều)." : " γ < 0: như bán quyền chọn (thiệt khi thị trường biến động mạnh).") : " Không thấy kỹ năng chọn thời điểm."}</p>`));
    if (m.classifiers) {
      const best = [...m.classifiers].sort((x, y) => x.auc_p_holm - y.auc_p_holm)[0];
      cards.push(card("Logistic · tree · forest · k-NN · SVM: thị trường hôm qua báo trước ngày lãi?", `chỉ ngày có vị thế (${f(m.flat_share * 100, 0)}% ngày đứng ngoài bị loại) · ${m.n_test_invested} ngày kiểm cuối`,
        `<table class="an-t"><thead><tr><th>Mô hình</th><th>AUC</th><th>p Holm</th></tr></thead><tbody>${m.classifiers.map((c) => `<tr><td>${esc(c.name)}</td><td class="${c.auc > 0.5 ? "pos" : "neg"}">${f(c.auc)}</td><td>${f(c.auc_p_holm, 3)}</td></tr>`).join("")}</tbody></table>
         <p class="an-note">${best.auc_p_holm < 0.05 ? `${esc(best.name)} có tín hiệu (AUC ${f(best.auc)}): trạng thái thị trường có báo trước phần nào. Kiểm lại ngoài mẫu trước khi dùng làm bộ lọc.` : "Không mô hình nào vượt ngẫu nhiên: ngày lãi/lỗ không đoán được từ thị trường hôm trước."} Tỉ lệ ngày lãi phần kiểm ${f(m.base_up_test * 100, 1)}%.</p>`));
      const mx = Math.max(...m.importance.map((x) => Math.abs(x.mean) + x.std), 1e-9);
      cards.push(card("Random forest · yếu tố thị trường nào quan trọng", "permutation importance ΔAUC trên phần kiểm",
        m.importance.map((x) => `<div class="ml-hb"><span>${esc(L[x.feature])}</span><div class="ml-track"><i class="${x.mean >= 0 ? "up" : "dn"}" style="${x.mean >= 0 ? "left:50%" : "right:50%"};width:${Math.abs(x.mean) / mx * 50}%"></i></div><b>${f(x.mean, 3)}<small> ±${f(x.std, 3)}</small></b></div>`).join("")
        + `<details><summary class="an-note">Luật cây quyết định độ sâu 3</summary><pre class="ml-pre">${esc(m.tree_rules)}</pre></details>`));
    }
    cards.push(card("k-means · 3 chế độ thị trường", "học trên 70% đầu; Sharpe chiến lược trong từng chế độ, học vs kiểm",
      `<table class="an-t"><thead><tr><th>Chế độ</th><th>TT 20 ngày (σ)</th><th>Vol 20/120</th><th>Học: ngày · Sharpe</th><th>Kiểm: ngày · Sharpe</th></tr></thead><tbody>${m.regimes.map((g) =>
        `<tr><td>${g.k + 1}</td><td>${f(g.b20)}</td><td>${f(g.vol_ratio)}</td><td>${g.train_days} · <b class="${(g.train_sharpe ?? 0) > 0 ? "pos" : "neg"}">${f(g.train_sharpe)}</b></td><td>${g.test_days} · <b class="${(g.test_sharpe ?? 0) > 0 ? "pos" : "neg"}">${f(g.test_sharpe)}</b></td></tr>`).join("")}</tbody></table>
       <p class="an-note">Chế độ nào cùng dấu Sharpe ở cả hai phần thì mới đáng tin để bật/tắt chiến lược theo nó.</p>`));
    const P = m.pca, pts = P.points, xs = pts.map((q) => q[0]), ys = pts.map((q) => q[1]);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const X = (v) => 30 + (v - x0) / ((x1 - x0) || 1) * 450, Y = (v) => 250 - (v - y0) / ((y1 - y0) || 1) * 230;
    const mr = Math.max(...pts.map((q) => Math.abs(q[2])), 1e-9);
    cards.push(card(`PCA · bản đồ trạng thái thị trường (${f((P.explained[0] + P.explained[1]) * 100, 0)}% biến thiên)`, "mỗi chấm là một ngày; xanh = chiến lược lãi, đỏ = lỗ; đậm = lớn",
      `<svg viewBox="0 0 500 270" class="ml-svg">${pts.map((q) => `<circle cx="${X(q[0]).toFixed(1)}" cy="${Y(q[1]).toFixed(1)}" r="2.4" fill="${q[2] >= 0 ? "var(--pos)" : "var(--neg)"}" opacity="${(0.15 + 0.75 * Math.min(1, Math.abs(q[2]) / mr * 3)).toFixed(2)}"/>`).join("")}
        <text x="30" y="266" class="ml-ax">PC1 · ${m.features.map((k, i) => `${k} ${f(P.loadings[0][i], 1)}`).join("  ")}</text></svg>`));
    const an = m.analog;
    cards.push(card("k-NN · những ngày giống hôm nay nhất", `trạng thái ngày ${esc(an.date)} so với 50 ngày gần nhất trong quá khứ`,
      `<div class="ml-kpis"><div><span>Ngày kế tiếp trung bình</span><b class="${an.mean > 0 ? "pos" : "neg"}">${f(an.mean * 100, 3)}%</b><small>mọi ngày: ${f(an.all_mean * 100, 3)}%</small></div>
        <div><span>Khoảng 90%</span><b>${f(an.p5 * 100, 2)}% … ${f(an.p95 * 100, 2)}%</b><small>${f(an.up * 100, 0)}% ngày lãi</small></div></div>
       <p class="an-note">Gần nhất: ${an.dates.map(esc).join(", ")}. Đây là mô tả, không phải dự báo đã kiểm chứng.</p>`));
    return `<h3 class="an-sec">Học máy · lợi nhuận ngày của chiến lược</h3><div class="an-grid">${cards.join("")}</div>`;
  }
  function formatMoney(v) { if (v == null) return "–"; const a = Math.abs(v); return `${v < 0 ? "-" : ""}$${a >= 1e6 ? (a / 1e6).toFixed(2) + "M" : a >= 1e4 ? (a / 1e3).toFixed(1) + "k" : a.toFixed(0)}`; }
})();
