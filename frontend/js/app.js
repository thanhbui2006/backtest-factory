// Main application coordinator
document.addEventListener("DOMContentLoaded", async () => {
  const chartManager = new BacktestCharts();
  let editor = null;
  let currentTemplates = [];

  const datasetSelect = document.getElementById("select-dataset");
  const templateSelect = document.getElementById("select-template");
  const runBtn = document.getElementById("btn-run");
  const statusEl = document.getElementById("status-message");
  const toastEl = document.getElementById("toast");
  const propsDialog = document.getElementById("properties-dialog");
  const propsForm = document.getElementById("properties-form");
  const PROPS_KEY = "bf.strategyProperties";
  const timeframeSelect = document.getElementById("select-timeframe");
  const CUSTOM_TF = "__custom__";
  let lastTimeframe = "raw";
  // "Custom…" asks for e.g. 3m / 2h / 1D and adds it as a regular option.
  timeframeSelect.addEventListener("change", () => {
    if (timeframeSelect.value !== CUSTOM_TF) { lastTimeframe = timeframeSelect.value; return; }
    let tf = (prompt("Timeframe (minutes like 3, or 3m / 2h / 1D):", "3m") || "").trim();
    if (/^\d+$/.test(tf)) tf += "m";
    if (!/^[1-9]\d{0,3}(m|h|D)$/.test(tf)) {
      if (tf) showToast("Use a number followed by m, h or D, e.g. 3m", true);
      timeframeSelect.value = lastTimeframe;
      return;
    }
    if (![...timeframeSelect.options].some((o) => o.value === tf)) {
      const opt = document.createElement("option");
      opt.value = opt.textContent = tf;
      timeframeSelect.insertBefore(opt, timeframeSelect.querySelector(`option[value="${CUSTOM_TF}"]`));
    }
    timeframeSelect.value = lastTimeframe = tf;
  }, true);
  const instrumentSelect = document.getElementById("select-instrument");
  let instruments = [];
  let datasetMeta = {};
  let lastResult = null;
  // A different strategy (another template/new, or a different parameter set) invalidates the
  // Monte Carlo and Optimize panels; saved runs stay listed in the Runs tab.
  let lastStrategyKey = null;
  let strategyChanged = false;
  let runSeq = 0, analysisEpoch = 0;  // analysisEpoch bumps when results or strategy change; late MC/optimize replies are dropped  // only the newest backtest request may update the screen

  // Formatters
  const formatPct = (val) => (val === null || val === undefined ? "–" : `${val >= 0 ? "+" : ""}${val.toFixed(2)}%`);
  const money2 = new Intl.NumberFormat(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });  // one formatter, reused
  const formatCurrency = (val) => (val < 0 ? `-$${money2.format(-val)}` : `$${money2.format(val)}`);  // sign before the $

  function showToast(msg, isError = false) {
    toastEl.textContent = msg;
    toastEl.style.borderColor = isError ? "var(--danger)" : "var(--success)";
    toastEl.style.display = "block";
    clearTimeout(showToast.t);
    showToast.t = setTimeout(() => {
      toastEl.style.display = "none";
    }, 4000);
  }

  // Load datasets
  async function loadDatasets() {
    try {
      const res = await fetch("/api/data/files");
      const data = await res.json();
      datasetSelect.innerHTML = "";
      const groups = {};  // one <optgroup> per folder, so hundreds of crypto pairs stay browsable
      data.files.forEach((file) => {
        datasetMeta[file.filename] = file;
        const folder = file.filename.includes("/") ? file.filename.split("/").slice(0, -1).join(" / ") : "data";
        if (!groups[folder]) {
          groups[folder] = document.createElement("optgroup");
          groups[folder].label = folder;
          datasetSelect.appendChild(groups[folder]);
        }
        const opt = document.createElement("option");
        opt.value = file.filename;
        const name = file.filename.split("/").pop();
        const size = file.size_kb > 1024 ? `${(file.size_kb / 1024).toFixed(0)} MB` : `${file.size_kb} KB`;
        opt.textContent = `${file.instrument ? `[${file.instrument}] ` : ""}${name} (${size})`;
        groups[folder].appendChild(opt);
      });
      timeframeSelect.innerHTML = "";
      (data.timeframes || ["raw"]).forEach((tf) => {
        const opt = document.createElement("option");
        opt.value = tf;
        opt.textContent = tf === "raw" ? "As stored" : tf;
        timeframeSelect.appendChild(opt);
      });
      addDataSelect.innerHTML = `<option value="">Add data…</option>` + datasetSelect.innerHTML;
      renderCompareChips();
      const custom = document.createElement("option");
      custom.value = CUSTOM_TF;
      custom.textContent = "Custom…";
      timeframeSelect.appendChild(custom);
    } catch (e) {
      console.error("Failed to load datasets:", e);
    }
  }

  // Load strategy templates (+ user-saved strategies, flagged user: true)
  const NEW_ID = "__new__";
  const BLANK_CODE = `import numpy as np
import pandas as pd

def generate_signals(df: pd.DataFrame) -> np.ndarray:
    """Return one value per bar: 1 = long, -1 = short, 0 = flat.
    Keyword args with numeric defaults (e.g. length=20) become optimizable parameters.
    plot("EMA", series) draws a line; exits(stop=80, target=40) sets SL/TP in points, filled at the level.
    fill(i, position, price, reason) = exact execution: position after bar i, filled at price (must be in bar i's range).
    Once fill() is used the engine executes only those fills (no next-bar delay, Properties SL/TP ignored).
    BRAIN-style operators are built in (d = bars): ts_mean, ts_std_dev, ts_zscore, ts_rank, ts_delta, ts_delay,
    ts_decay_linear, ts_scale, ts_arg_max/min, ts_corr, ts_covariance, ts_sum, ts_product, ts_av_diff,
    ts_count_nans, ts_backfill, days_from_last_change, hump, trade_when, signed_power, if_else."""
    signals = np.zeros(len(df))
    return signals
`;
  const btnSaveStrategy = document.getElementById("btn-save-strategy");
  const btnDeleteStrategy = document.getElementById("btn-delete-strategy");

  async function loadTemplates(selectId) {
    try {
      const res = await fetch("/api/strategy/templates");
      const data = await res.json();
      currentTemplates = data.templates;
      templateSelect.innerHTML = "";
      const add = (parent, value, label) => {
        const opt = document.createElement("option");
        opt.value = value;
        opt.textContent = label;
        parent.appendChild(opt);
      };
      add(templateSelect, NEW_ID, "+ New strategy");
      const groups = [["My strategies", true], ["Templates", false]];
      for (const [label, user] of groups) {
        const items = data.templates.filter((t) => !!t.user === user);
        if (!items.length) continue;
        const group = document.createElement("optgroup");
        group.label = label;
        items.forEach((t) => add(group, t.id, t.name));
        templateSelect.appendChild(group);
      }
      const first = data.templates.find((t) => !t.user) || data.templates[0];
      templateSelect.value = selectId || first?.id || NEW_ID;
      syncStrategyButtons();
      return first?.code || "";
    } catch (e) {
      console.error("Failed to load templates:", e);
      return "";
    }
  }

  function syncStrategyButtons() {
    const selected = currentTemplates.find((t) => t.id === templateSelect.value);
    btnDeleteStrategy.hidden = !selected?.user;
  }

  templateSelect.addEventListener("change", (e) => {
    strategyChanged = true;
    if (e.target.value === NEW_ID) {
      editor?.setCode(BLANK_CODE);
    } else {
      const selected = currentTemplates.find((t) => t.id === e.target.value);
      if (selected && editor) editor.setCode(selected.code);
    }
    syncStrategyButtons();
  });

  btnSaveStrategy.addEventListener("click", async () => {
    const current = currentTemplates.find((t) => t.id === templateSelect.value);
    const name = prompt("Save strategy as:", current?.user ? current.name : "");
    if (!name || !name.trim()) return;
    const res = await fetch("/api/strategy/saved", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, code: editor.getCode() }),
    });
    const data = await res.json();
    if (!res.ok) return showToast(data.detail || "Save failed", true);
    await loadTemplates(data.id);
    showToast(`Saved "${data.name}"`);
  });

  btnDeleteStrategy.addEventListener("click", async () => {
    const current = currentTemplates.find((t) => t.id === templateSelect.value);
    if (!current?.user || !confirm(`Delete "${current.name}"?`)) return;
    const res = await fetch(`/api/strategy/saved/${encodeURIComponent(current.id)}`, { method: "DELETE" });
    if (!res.ok) return showToast("Delete failed", true);
    await loadTemplates(NEW_ID);
    showToast(`Deleted "${current.name}"`);
  });

  // Strategy properties (TradingView-style), saved with the shared settings
  function readProperties() {
    const props = {};
    for (const el of propsForm.elements) {
      if (!el.name || el.dataset.skip) continue;
      if (el.dataset.optional && el.value === "") props[el.name] = null;
      else if (el.type === "checkbox") props[el.name] = el.checked;
      else if (el.type === "number") props[el.name] = (parseFloat(el.value) || 0) * parseFloat(el.dataset.scale || 1);
      else props[el.name] = el.value;
    }
    props.pyramiding = Math.max(1, Math.round(props.pyramiding));
    return props;
  }

  function restoreProperties() {
    let saved = null;
    try { saved = JSON.parse(localStorage.getItem(PROPS_KEY) || "null"); } catch (e) { saved = null; }
    if (!saved) return;
    for (const el of propsForm.elements) {
      if (!el.name || !(el.name in saved)) continue;
      if (saved[el.name] === null) el.value = "";
      else if (el.type === "checkbox") el.checked = !!saved[el.name];
      else if (el.type === "number") el.value = saved[el.name] / parseFloat(el.dataset.scale || 1);
      else el.value = saved[el.name];
    }
  }

  document.getElementById("btn-properties").addEventListener("click", () => propsDialog.showModal());
  propsDialog.addEventListener("close", () => {
    if (propsDialog.returnValue !== "ok") {
      restoreProperties();
      return;
    }
    try { localStorage.setItem(PROPS_KEY, JSON.stringify(readProperties())); } catch (e) { /* storage unavailable */ }
    runBacktest();
  });

  // Instrument presets fill point value, tick size and the minimum avg trade threshold
  function applyInstrument(symbol) {
    const inst = instruments.find((i) => i.symbol === symbol);
    instrumentSelect.value = inst ? inst.symbol : "";
    const f = propsForm.elements;
    if (!inst) {
      f.point_value.value = 1;
      f.min_avg_trade.value = "";
      f.whole_contracts.checked = false;
      return;
    }
    f.point_value.value = inst.point_value;
    f.tick_size.value = inst.tick_size;
    f.min_avg_trade.value = inst.min_avg_trade ?? "";
    const futures = !["QQQ", "SPY", "VIX"].includes(inst.symbol);
    f.whole_contracts.checked = futures;
    if (futures && f.order_size_type.value !== "fixed") {
      // % of equity on a $250k ES contract buys fractions of a contract: default to what a futures account trades
      f.order_size_type.value = "fixed";
      f.order_size.value = 1;
      if (parseFloat(f.initial_capital.value) < 50000) f.initial_capital.value = 50000;  // one mini contract
      if (f.commission_type.value === "percent") { f.commission_type.value = "cash_per_contract"; f.commission_value.value = 2.5; }
      if (f.slippage_type.value === "percent") { f.slippage_type.value = "ticks"; f.slippage_value.value = 1; }
    }
  }

  async function loadInstruments() {
    try {
      const data = await (await fetch("/api/instruments")).json();
      instruments = data.instruments;
      instruments.forEach((i) => {
        const opt = document.createElement("option");
        opt.value = i.symbol;
        opt.textContent = `${i.symbol}: ${i.name} ($${i.point_value}/pt)`;
        instrumentSelect.appendChild(opt);
      });
    } catch (e) {
      console.error("Failed to load instruments:", e);
    }
  }

  instrumentSelect.addEventListener("change", () => applyInstrument(instrumentSelect.value));

  datasetSelect.addEventListener("change", () => {
    const meta = datasetMeta[datasetSelect.value] || {};
    applyInstrument(meta.instrument || "");
    try { localStorage.setItem(PROPS_KEY, JSON.stringify(readProperties())); } catch (e) { /* storage unavailable */ }
    // Big intraday files: default to 15m so the first run stays fast
    if (meta.size_kb > 20000 && timeframeSelect.value === "raw") timeframeSelect.value = "15m";
    if (meta.instrument) showToast(`Detected ${meta.instrument}: point value and avg-trade threshold set`);
    runBacktest();  // the chart must always show the selected data
  });

  // Timeframe and date range change the bars, so they re-run too
  [timeframeSelect, document.getElementById("input-start"), document.getElementById("input-end")]
    .forEach((el) => el.addEventListener("change", () => runBacktest()));

  function requestBody(extra = {}) {
    return JSON.stringify({
      filename: datasetSelect.value,
      strategy_code: editor.getCode(),
      timeframe: timeframeSelect.value,
      start_date: document.getElementById("input-start").value || null,
      end_date: document.getElementById("input-end").value || null,
      oos_pct: parseFloat(document.getElementById("input-oos").value) || 0,
      label: document.getElementById("input-label").value.trim() || null,
      ...readProperties(),
      skip_event_days: skippedEventDays().join(","),
      ...extra,
    });
  }

  // ---------------------------------------------------------------- light / dark theme
  const inkColor = () => getComputedStyle(document.documentElement).getPropertyValue("--text").trim() || "#131722";
  const themeBtn = document.getElementById("btn-theme");
  function setTheme(dark) {
    if (dark) document.documentElement.dataset.theme = "dark";
    else delete document.documentElement.dataset.theme;
    themeBtn.innerHTML = `<i class="ph ph-${dark ? "sun" : "moon"}"></i>`;
    themeBtn.title = dark ? "Light mode" : "Dark mode";
    try { localStorage.setItem("bf.theme", dark ? "dark" : "light"); } catch (e) { /* storage unavailable */ }
    if (editor) editor.setTheme(dark);
    chartManager.applyTheme();
    if (lastResult) chartManager.renderData(lastResult, { fit: false });  // volume and markers take the new ink
    if (!document.getElementById("opt-3d").hidden) draw3D();
    if (lastMc) { renderMonteCarloCone(lastMc); renderFitPlot(lastMc.model_fit); }
    if (!document.getElementById("opt-heat").hidden) drawHeat();
    if (!document.getElementById("ma-heat").hidden) drawMaHeat();
  }
  themeBtn.addEventListener("click", () => {
    const go = () => setTheme(document.documentElement.dataset.theme !== "dark");
    if (!document.startViewTransition || document.hidden) return go();
    const t = document.startViewTransition(go);  // crossfade between themes
    t.updateCallbackDone.catch(go); t.ready.catch(() => {}); t.finished.catch(() => {});
  });
  themeBtn.innerHTML = `<i class="ph ph-${document.documentElement.dataset.theme === "dark" ? "sun" : "moon"}"></i>`;

  // Event-day chips: ticked = trade those days as usual; unticked = no trading on those release days
  const EVENT_DAYS = [["fomc", "FOMC"], ["cpi", "CPI"], ["nonfarm_payrolls", "NFP"], ["ppi", "PPI"],
    ["fed_minutes", "Fed minutes"], ["jobless_claims", "Jobless claims"], ["retail_sales", "Retail sales"],
    ["gdp", "GDP"], ["ism", "ISM"], ["jolts", "JOLTS"], ["consumer_confidence", "Conf. board"],
    ["consumer_sentiment", "UMich"]];
  const EVENT_KEY = "bf.skipEventDays";
  let skipped = new Set();
  try { skipped = new Set(JSON.parse(localStorage.getItem(EVENT_KEY) || "[]")); } catch (e) { /* storage unavailable */ }
  const eventBox = document.getElementById("event-days");
  const eventSummary = document.getElementById("event-summary");
  const updateEventSummary = () => {
    eventSummary.textContent = skipped.size ? `Event days · ${skipped.size} skipped` : "Event days · all";
    eventSummary.classList.toggle("skipping", skipped.size > 0);
  };
  EVENT_DAYS.forEach(([id, label]) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "event-chip" + (skipped.has(id) ? "" : " on");
    chip.textContent = label;
    chip.setAttribute("aria-pressed", String(!skipped.has(id)));
    chip.addEventListener("click", () => {
      skipped.has(id) ? skipped.delete(id) : skipped.add(id);
      chip.classList.toggle("on", !skipped.has(id));
      chip.setAttribute("aria-pressed", String(!skipped.has(id)));
      try { localStorage.setItem(EVENT_KEY, JSON.stringify([...skipped])); } catch (e) { /* storage unavailable */ }
      updateEventSummary();
      runBacktest();
    });
    eventBox.appendChild(chip);
  });
  updateEventSummary();
  eventBox.closest("details").addEventListener("toggle", () => {  // fixed panel: the tab bar scrolls and would clip it
    const r = eventSummary.getBoundingClientRect();
    eventBox.style.top = `${r.bottom + 6}px`;
    eventBox.style.right = `${Math.max(8, window.innerWidth - r.right)}px`;
  });
  document.addEventListener("click", (ev) => {  // close the event menu on an outside click
    const menu = eventBox.closest("details");
    if (menu.open && !menu.contains(ev.target)) menu.open = false;
  });
  function skippedEventDays() { return [...skipped]; }
  function setSkippedEventDays(ids) {
    skipped = new Set(ids);
    eventBox.querySelectorAll(".event-chip").forEach((chip, k) => {
      const on = !skipped.has(EVENT_DAYS[k][0]);
      chip.classList.toggle("on", on);
      chip.setAttribute("aria-pressed", String(on));
    });
    try { localStorage.setItem(EVENT_KEY, JSON.stringify([...skipped])); } catch (e) { /* storage unavailable */ }
    updateEventSummary();
  }
  const eventLabel = (id) => (EVENT_DAYS.find(([k]) => k === id) || [id, id])[1];

  // ---------------------------------------------------------------- multi-data compare
  const addDataBtn = document.getElementById("btn-add-data");
  const addDataSelect = document.getElementById("select-add-data");
  const multiBox = document.getElementById("multi-results");
  const COMPARE_KEY = "bf.compareData";
  let compareList = [];
  try { compareList = JSON.parse(localStorage.getItem(COMPARE_KEY) || "[]"); } catch (e) { /* storage unavailable */ }
  let multi = [];      // [{filename, result} | {filename, error}], index 0 = the Data select
  let activeIdx = 0;
  const shortName = (f) => {
    const meta = datasetMeta[f] || {};
    return meta.instrument ? `${meta.instrument} · ${f.split("/").pop()}` : f.split("/").pop();
  };

  function instrumentOverrides(filename) {
    const inst = instruments.find((i) => i.symbol === (datasetMeta[filename] || {}).instrument);
    if (!inst) return { point_value: 1, min_avg_trade: null };
    return { point_value: inst.point_value, tick_size: inst.tick_size, min_avg_trade: inst.min_avg_trade ?? null };
  }

  function saveCompare() {
    try { localStorage.setItem(COMPARE_KEY, JSON.stringify(compareList)); } catch (e) { /* storage unavailable */ }
  }

  function renderCompareChips() {
    compareList = compareList.filter((f) => datasetMeta[f]);  // files that no longer exist drop out
    document.querySelectorAll(".compare-chip").forEach((c) => c.remove());
    compareList.forEach((f) => {
      const chip = document.createElement("span");
      chip.className = "compare-chip";
      chip.title = f;
      chip.innerHTML = `${esc((datasetMeta[f] || {}).instrument || f.split("/").pop())}<button type="button" aria-label="Remove">×</button>`;
      chip.querySelector("button").addEventListener("click", () => {
        compareList = compareList.filter((x) => x !== f);
        saveCompare();
        renderCompareChips();
        runBacktest();
      });
      addDataBtn.before(chip);
    });
    document.getElementById("opt-mode")?.dispatchEvent(new Event("change"));  // refresh the multi-asset file list
  }

  addDataBtn.addEventListener("click", () => {
    addDataSelect.hidden = !addDataSelect.hidden;
    if (!addDataSelect.hidden) addDataSelect.focus();
  });
  addDataSelect.addEventListener("change", () => {
    const f = addDataSelect.value;
    addDataSelect.hidden = true;
    addDataSelect.value = "";
    if (!f || compareList.includes(f) || f === datasetSelect.value) return;
    compareList.push(f);
    saveCompare();
    renderCompareChips();
    runBacktest();
  });

  function renderMultiTable() {
    const pct = (v) => (v === null || v === undefined ? "–" : `${v >= 0 ? "+" : ""}${v.toFixed(2)}%`);
    const num = (v, d = 2) => (v === null || v === undefined ? "–" : Number(v).toFixed(d));
    const cls = (v) => (v === null || v === undefined ? "" : v >= 0 ? "text-success" : "text-danger");
    multiBox.hidden = multi.length < 2;
    multiBox.innerHTML = `<table class="trades-table multi-table"><thead><tr><th>Data</th><th>Net profit</th><th>Net return</th>
      <th>Sharpe</th><th>Max DD</th><th>Win rate</th><th>Trades</th><th>PF</th><th>Checks</th></tr></thead><tbody>${
      multi.map((m, k) => {
        if (m.error) return `<tr><td>${esc(shortName(m.filename))}</td><td colspan="8" class="text-danger">${esc(m.error)}</td></tr>`;
        const x = m.result.metrics;
        const checks = m.result.checks || [];
        return `<tr class="multi-row${k === activeIdx ? " active" : ""}" data-idx="${k}" title="Show this data in the tabs below">
          <td>${esc(shortName(m.filename))}</td><td class="${cls(x.net_profit)}">${formatCurrency(x.net_profit)}</td>
          <td class="${cls(x.total_return_pct)}">${pct(x.total_return_pct)}</td><td>${num(x.sharpe_ratio)}</td>
          <td class="text-danger">${pct(-Math.abs(x.max_drawdown_pct || 0))}</td><td>${num(x.win_rate_pct, 1)}%</td>
          <td>${x.total_trades}</td><td>${num(x.profit_factor)}</td>
          <td>${checks.filter((c) => c.status === "PASS").length}/${checks.length}</td></tr>`;
      }).join("")}</tbody></table>`;
    multiBox.querySelectorAll("tr.multi-row").forEach((row) => row.addEventListener("click", () => {
      activeIdx = +row.dataset.idx;
      showResult(activeIdx);
      renderMultiTable();
    }));
  }

  // ---------------------------------------------------------------- portfolio (own tab; reads the compare runs)
  const pfOut = document.getElementById("portfolio-summary");
  const COLORS = ["#3d77ff", "#e8a33d", "#9c27b0", "#00897b", "#e91e63", "#795548", "#607d8b"];
  async function buildPortfolio() {
    const ok = multi.filter((m) => m.result && m.result.daily_equity);
    if (ok.length < 2) {
      pfOut.textContent = "Run a backtest with two or more datasets (+ Compare next to Data), then build the portfolio.";
      return;
    }
    const capitalEl = document.getElementById("pf-capital");
    if (!capitalEl.value) capitalEl.value = ok[0].result.metrics.initial_capital;
    const names = ok.map((m) => (datasetMeta[m.filename] || {}).instrument || m.filename.split("/").pop());
    const res = await fetch("/api/portfolio", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ capital: parseFloat(capitalEl.value), ...pfSettings(), assets: ok.map((m, k) => ({
        name: names[k], initial_capital: m.result.metrics.initial_capital,
        days: m.result.daily_equity.days, equity: m.result.daily_equity.equity })) }),
    });
    const d = await res.json();
    if (!res.ok) { pfOut.textContent = `Error: ${formatError(d.detail)}`; return; }
    renderPortfolio(d);
  }
  function pfSettings() {
    const v = (id) => document.getElementById(id).value;
    return { weighting: v("pf-weighting"), rebalance: v("pf-rebalance"), lookback_days: parseInt(v("pf-lookback"), 10) || 60,
      vol_target_pct: parseFloat(v("pf-vol")) || 0, max_multiplier: parseFloat(v("pf-max")) || 3, max_gross: parseFloat(v("pf-gross")) || 0 };
  }
  let pfRunIds = null;  // set when the portfolio shown comes from saved runs: Build then rebuilds those
  async function combineRuns(ids) {
    const res = await fetch("/api/portfolio/runs", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_ids: ids, capital: parseFloat(document.getElementById("pf-capital").value) || 0, ...pfSettings() }),
    });
    const d = await res.json();
    if (!res.ok) throw new Error(formatError(d.detail));
    pfRunIds = ids;
    document.getElementById("pf-capital").value = d.capital;
    renderPortfolio(d);
  }
  function renderPortfolio(d) {
    const names = d.assets.map((a) => a.name);
    const x = d.metrics;
    const cls = (v) => (v === null || v === undefined ? "" : v >= 0 ? "text-success" : "text-danger");
    const num = (v, k = 2) => (v === null || v === undefined ? "–" : Number(v).toFixed(k));
    pfOut.className = "result-box";
    const ruined = d.ruined_day ? String(d.ruined_day).replace(/(\d{4})(\d{2})(\d{2})/, "$1-$2-$3") : null;
    pfOut.innerHTML = `${ruined ? `<div class="text-danger">⚠ Combined equity hit zero on ${ruined}: with
      ${formatCurrency(d.capital)} this account would have been wiped out. Raise the capital or size down.</div>` : ""}
      <div class="pf-kpis">
      <div><span>Net profit</span><b class="${cls(x.net_profit)}">${formatCurrency(x.net_profit)}</b></div>
      <div><span>Return</span><b class="${cls(x.return_pct)}">${num(x.return_pct)}%</b></div>
      <div><span>Max drawdown</span><b class="text-danger">${formatCurrency(-x.max_drawdown)} (${num(x.max_drawdown_pct)}%)</b></div>
      <div><span>Sharpe (daily)</span><b>${num(x.sharpe)}</b></div>
      <div><span>Profitable days</span><b>${num(x.profitable_days_pct, 1)}%</b></div>
      <div><span>Diversification</span><b>${x.diversification_ratio === null ? "–" : `${num(x.diversification_ratio)}×`}</b></div></div>
      <p class="hint">Diversification = sum of each symbol's own max drawdown / the portfolio's max drawdown
        (${formatCurrency(x.sum_of_asset_drawdowns)} vs ${formatCurrency(x.max_drawdown)}). Above 1 means the symbols
        did not all lose at the same time. ${d.days.length} trading days.</p>`;
    const t = (day) => Date.UTC(Math.floor(day / 10000), Math.floor(day / 100) % 100 - 1, day % 100) / 1000;
    chartManager.renderLine("portfolio-chart", [
      { points: d.days.map((day, i) => [t(day), d.equity[i] - d.capital]), color: inkColor(), title: "Portfolio P&L" },
      ...d.assets_pnl.map((row, k) => ({ points: d.days.map((day, i) => [t(day), row[i]]), color: COLORS[k % COLORS.length], title: names[k] })),
    ]);
    document.getElementById("portfolio-tables").innerHTML = `
      <table class="trades-table"><thead><tr><th>Symbol</th><th>Net profit</th><th>Share of profit</th><th>Own max DD</th>
        <th>Sharpe (daily)</th><th>Avg size ×</th><th>Current size ×</th></tr></thead><tbody>${d.assets.map((a) => `<tr><td>${esc(a.name)}</td>
        <td class="${cls(a.net_profit)}">${formatCurrency(a.net_profit)}</td><td>${a.share_of_profit_pct === null ? "–" : `${a.share_of_profit_pct}%`}</td>
        <td>${formatCurrency(-a.max_drawdown)}</td><td>${num(a.sharpe)}</td><td>${num(a.avg_multiple)}</td><td>${num(a.last_multiple)}</td></tr>`).join("")}</tbody></table>
      <h4>Correlation of daily P&amp;L</h4>
      <table class="trades-table corr-table"><thead><tr><th></th>${names.map((n) => `<th>${esc(n)}</th>`).join("")}</tr></thead>
        <tbody>${d.correlation.map((row, i) => `<tr><th>${esc(names[i])}</th>${row.map((v) => `<td style="background:${
          v === null ? "transparent" : v >= 0 ? `rgba(194,59,51,${Math.abs(v) * 0.35})` : `rgba(30,127,79,${Math.abs(v) * 0.35})`}">${
          v === null ? "–" : v.toFixed(2)}</td>`).join("")}</tr>`).join("")}</tbody></table>
      <p class="hint">Red = symbols lose together (little diversification); green = they offset each other.</p>
      ${portfolioHealth(d)}
      ${portfolioInsight(d)}`;
  }

  // Health of each strategy in the book (core/strategy_health.py): Kalman edge now, HMM state, streaks, drawdown
  function portfolioHealth(d) {
    const h = d.health;
    if (!h || h.error || !h.strategies) return "";
    const f = (v, k = 2) => (v == null || !isFinite(v) ? "–" : Number(v).toFixed(k));
    const cls = (v) => (v == null ? "" : v >= 0 ? "text-success" : "text-danger");
    const TAG = { ok: ["Đang chạy tốt", "#1e7f4f"], watch: ["Theo dõi", "#b7791f"], stop: ["Dừng xem lại", "#c23b33"] };
    const row = (r) => {
      const k = r.kalman, s = r.streaks, [lab, col] = TAG[r.status];
      return `<tr><td>${esc(r.name)}</td><td><b style="color:${col}">${lab}</b></td>
        <td class="${cls(k.now)}" title="khoảng 95%: ${f(k.now_lo, 0)} … ${f(k.now_hi, 0)}">${formatCurrency(k.now)}/ngày (z ${f(k.z)})</td>
        <td class="${cls(r.recent_z)}">${formatCurrency(r.recent_mean)} vs ${formatCurrency(r.history_mean)} (z ${f(r.recent_z)})</td>
        <td>${formatCurrency(-r.dd_now)} / ${formatCurrency(-r.dd_max_before)}</td>
        <td>${f(r.corr_rest)}</td><td>${f(r.risk_share * 100, 0)}%</td>
        <td>${s.p_value == null ? "–" : `${f(s.p_win_after_win * 100, 0)}% / ${f(s.p_win_after_loss * 100, 0)}%${s.dependent ? " *" : ""}`}</td>
        <td>${r.hmm ? `${f(r.hmm.p_high_vol_now * 100, 0)}%` : "–"}</td></tr>`;
    };
    const bad = h.strategies.filter((r) => r.status !== "ok");
    const dep = h.strategies.filter((r) => r.streaks.dependent);
    const hi = h.strategies.filter((r) => r.corr_rest != null && r.corr_rest > 0.5);
    return `<h4>Sức khỏe từng chiến lược (đang vận hành ra sao)</h4>
      <table class="trades-table"><thead><tr><th>Chiến lược</th><th>Trạng thái</th><th title="Bộ lọc Kalman: lợi nhuận kỳ vọng mỗi ngày hiện tại, chỉ dùng dữ liệu quá khứ">Lợi thế hiện tại (Kalman)</th>
        <th>${h.strategies[0].recent_days} ngày gần nhất vs trước đó</th><th>Sụt hiện tại / sụt tệ nhất trước đó</th><th title="tương quan với phần còn lại của danh mục (không tính chính nó)">ρ với phần còn lại</th>
        <th title="cov(chiến lược, danh mục) / var(danh mục)">Phần rủi ro</th><th title="xích Markov: P(thắng | hôm trước thắng) / P(thắng | hôm trước thua); * = phụ thuộc có ý nghĩa">Thắng sau thắng / sau thua</th>
        <th title="HMM 2 trạng thái: xác suất đang ở chế độ biến động cao">P(biến động cao)</th></tr></thead>
        <tbody>${h.strategies.map(row).join("")}</tbody></table>
      <div class="mc-mean"><b>Ý nghĩa</b><ul>
        <li>${bad.length ? `${bad.map((r) => `<b>${esc(r.name)}</b> (${TAG[r.status][0].toLowerCase()})`).join(", ")}: lợi thế hiện tại âm, phong độ gần đây kém hơn lịch sử quá 2 sai số chuẩn, sụt giảm vượt mức tệ nhất trước đó (theo dõi) hoặc chạm 150% mức đó (dừng).` : "Mọi chiến lược đều đang vận hành trong biên độ lịch sử."}</li>
        <li>Lợi thế Kalman: ước lượng lợi nhuận kỳ vọng mỗi ngày ở thời điểm hiện tại, tự thích nghi khi lợi thế thay đổi (độ nhạy chọn bằng hợp lý cực đại; bằng 0 nghĩa là lợi thế không đổi theo thời gian).</li>
        <li>${hi.length ? `${hi.map((r) => esc(r.name)).join(", ")} tương quan &gt; 0.5 với phần còn lại: thêm vào gần như không đa dạng hóa.` : "Không chiến lược nào tương quan &gt; 0.5 với phần còn lại."}</li>
        <li>${dep.length ? `${dep.map((r) => esc(r.name)).join(", ")}: ngày thắng/thua có phụ thuộc nhau, chuỗi thua có thể dài hơn Monte Carlo xáo trộn ngẫu nhiên giả định.` : "Thắng/thua các ngày độc lập nhau (xích Markov), Monte Carlo xáo trộn ngẫu nhiên là hợp lệ."}</li>
        <li>Độ tin cậy: trên chiến lược khỏe mạnh giả lập (Sharpe ≈ 2), khoảng 7% bị gắn nhầm “theo dõi/dừng”. Đây là tín hiệu để xem lại, không phải lệnh tắt.</li></ul></div>`;
  }

  // Portfolio: meaning of each number, the ML view (core/portfolio.py portfolio_ml) and one summary box
  function portfolioInsight(d) {
    const x = d.metrics, m = d.ml, f = (v, k = 2) => (v == null || !isFinite(v) ? "–" : Number(v).toFixed(k));
    const mean = [], good = [], bad = [];
    const judge = (ok, area, text) => (ok ? good : bad).push(`<li><b>${area}:</b> ${text}</li>`);
    if (x.diversification_ratio != null) {
      mean.push(`Đa dạng hóa ${f(x.diversification_ratio)}×: ${x.diversification_ratio > 1.3 ? "các mã không lỗ cùng lúc, gộp lại giảm sụt giảm rõ rệt." : "các mã sụt gần như cùng lúc, gộp lại gần như không giảm rủi ro."}`);
      judge(x.diversification_ratio > 1.3, "Đa dạng hóa", `tổng sụt riêng gấp ${f(x.diversification_ratio)}× sụt của danh mục.`);
    }
    const shares = d.assets.map((a) => a.share_of_profit_pct).filter((v) => v != null), top = Math.max(...shares);
    if (shares.length) { mean.push(`Mã lớn nhất đóng góp ${f(top, 0)}% lợi nhuận: ${top > 70 ? "danh mục thực chất dựa vào một mã." : "lợi nhuận chia khá đều."}`); judge(top <= 70, "Tập trung lợi nhuận", `mã lớn nhất ${f(top, 0)}%.`); }
    judge(x.sharpe >= Math.max(...d.assets.map((a) => a.sharpe ?? -9)), "Sharpe", `danh mục ${f(x.sharpe)} so với mã tốt nhất ${f(Math.max(...d.assets.map((a) => a.sharpe ?? -9)))}${x.sharpe >= Math.max(...d.assets.map((a) => a.sharpe ?? -9)) ? ": gộp lại tốt hơn từng mã." : ": gộp chưa hơn mã tốt nhất đứng riêng."}`);
    let ml = "";
    if (m) {
      const n = m.names.length;
      mean.push(`PCA: ${n} chiến lược nhưng chỉ tương đương ${f(m.enb, 1)} cược độc lập (Meucci 2009); tương quan trung bình ${f(m.avg_corr)}.`);
      judge(m.enb >= Math.max(1.5, n * 0.5), "Số cược độc lập", `${f(m.enb, 1)} / ${n}.`);
      const worst = m.names.map((nm, i) => ({ nm, risk: m.risk_share[i], profit: (d.assets.find((a) => a.name === nm) || {}).share_of_profit_pct }))
        .filter((r) => r.risk != null && r.profit != null).sort((a, b) => (b.risk * 100 - b.profit) - (a.risk * 100 - a.profit))[0];
      if (worst && worst.risk * 100 - worst.profit > 15) { judge(false, "Hiệu quả rủi ro", `${esc(worst.nm)} gánh ${f(worst.risk * 100, 0)}% rủi ro nhưng chỉ đem ${f(worst.profit, 0)}% lợi nhuận: giảm size mã này.`); }
      ml = `<div class="ml-box"><h4>Học máy · cấu trúc danh mục</h4>
        <div class="ml-row"><div class="ml-vbars">${m.explained.map((v, i) => `<div class="ml-vbar" title="PC${i + 1}: ${f(v * 100, 1)}%"><i style="height:${Math.max(2, v * 100)}%"></i><small>${i + 1}</small></div>`).join("")}</div>
          <p><b>PCA:</b> thành phần đầu chiếm ${f(m.explained[0] * 100, 0)}% biến động chung. Số cược độc lập hiệu dụng <b>${f(m.enb, 1)}</b> trên ${n} (exp entropy của tỉ trọng trị riêng). Càng gần ${n} càng đa dạng.</p></div>
        <table class="trades-table ml-t"><thead><tr><th>Mã</th><th>Phần rủi ro (hồi quy lên danh mục)</th><th>Phần lợi nhuận</th><th>Gần giống nhất (k-NN)</th><th>Ý nghĩa</th></tr></thead><tbody>${m.names.map((nm, i) => {
          const a = d.assets.find((q) => q.name === nm) || {}, r = m.risk_share[i] * 100, pr = a.share_of_profit_pct, nb = m.nearest[i];
          const note = pr == null ? "" : r - pr > 15 ? "Gánh rủi ro nhiều hơn phần lãi: kém hiệu quả." : pr - r > 15 ? "Lãi nhiều hơn phần rủi ro: hiệu quả." : "Cân xứng.";
          return `<tr><td>${esc(nm)}</td><td>${f(r, 0)}%</td><td>${pr == null ? "–" : f(pr, 0) + "%"}</td><td>${esc(nb.partner)} (ρ ${f(nb.corr)})${nb.corr > 0.8 ? " ⚠ gần trùng" : ""}</td><td>${note}</td></tr>`; }).join("")}</tbody></table>
        ${m.groups ? `<p><b>k-means (${m.n_groups} nhóm theo quy tắc Kaiser):</b> ${m.groups.map((g, i) => `<span class="ml-chip">Nhóm ${i + 1}: ${g.map(esc).join(", ")}</span>`).join(" ")} — các mã cùng nhóm lời lỗ cùng nhau; muốn đa dạng hãy thêm mã khác nhóm.</p>` : ""}
        <p class="text-muted">Phần rủi ro = cov(P&amp;L mã, P&amp;L danh mục) / var(danh mục), tức hệ số hồi quy tuyến tính; tổng bằng 100%. Logistic/cây/forest/SVM không dùng ở đây vì danh mục chỉ có vài chuỗi, quá ít để phân loại.</p></div>`;
    }
    const ratio = good.length / Math.max(1, good.length + bad.length), tone = ratio >= 0.7 ? "pos" : ratio >= 0.45 ? "warn" : "neg";
    return `<div class="mc-mean"><b>Ý nghĩa</b><ul>${mean.map((t) => `<li>${t}</li>`).join("")}</ul></div>${ml}
      <div class="vd-head vd-bg-${tone}" style="margin-top:12px"><div class="vd-label">Tổng kết danh mục: ${ratio >= 0.7 ? "gộp có lợi" : ratio >= 0.45 ? "gộp có lợi một phần" : "gộp chưa đem lại nhiều"}</div>
        <div class="vd-sentence">${good.length} điểm mạnh, ${bad.length} điểm yếu.</div></div>
      <div class="vd-cols"><section><h3>Điểm mạnh</h3>${good.length ? `<ul>${good.join("")}</ul>` : '<p class="an-empty">Chưa có.</p>'}</section>
        <section><h3>Điểm yếu</h3>${bad.length ? `<ul>${bad.join("")}</ul>` : '<p class="an-empty">Không phát hiện.</p>'}</section></div>`;
  }
  document.getElementById("btn-portfolio").addEventListener("click", () =>
    (pfRunIds ? combineRuns(pfRunIds) : buildPortfolio()).catch((e) => showToast(e.message, true)));
  document.querySelector('[data-tab="tab-portfolio"]').addEventListener("click", (e) => {
    if (!e.isTrusted) return;  // opened by "Combine selected": keep that portfolio
    pfRunIds = null;
    if (multi.filter((m) => m.result).length >= 2) buildPortfolio().catch((err) => showToast(err.message, true));
  });

  // Monte Carlo, prop firm and optimization run on the dataset currently shown, not always the Data select
  window.bfActiveBody = (extra) => activeBody(extra);
  function activeBody(extra = {}) {
    const shown = multi[activeIdx] && multi[activeIdx].result ? multi[activeIdx].filename : datasetSelect.value;
    const own = shown === datasetSelect.value ? {} : { filename: shown, ...instrumentOverrides(shown) };
    return requestBody({ ...own, ...extra });
  }

  // Compared data: same code, timeframe, dates and Properties; each file keeps its own contract specs
  async function runExtras(seq) {
    const extras = compareList.filter((f) => f !== datasetSelect.value && datasetMeta[f]);
    if (!extras.length) return;
    statusEl.textContent = `Running ${extras.length} compared dataset${extras.length > 1 ? "s" : ""}…`;
    const outs = await Promise.all(extras.map(async (filename) => {
      try {
        const r = await fetch("/api/backtest/run", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: requestBody({ filename, ...instrumentOverrides(filename) }),
        });
        const body = await r.json();
        return r.ok ? { filename, result: body } : { filename, error: formatError(body.detail) || "failed" };
      } catch (e) {
        return { filename, error: e.message };
      }
    }));
    if (seq !== runSeq) return;
    multi.push(...outs);
    renderMultiTable();
    statusEl.textContent = `Completed ${multi.filter((m) => m.result).length}/${multi.length} datasets · showing ${shortName(multi[activeIdx].filename)}`;
  }

  // Everything below the KPI row shows one dataset at a time
  function showResult(k) {
    document.body.classList.remove("result-stale");
    analysisEpoch++;
    const result = multi[k].result;
    updateMetrics(result.metrics, result.execution_time_ms, result.total_bars);
    drawSpark(result.equity_curve || []);
    stopReplay();
    lastResult = result;
    chartManager.renderData(result);
    renderTrades(result.trades);
    const tm = document.getElementById("trades-ml"); if (tm) tm.innerHTML = '<p class="text-muted">Chạy để xem bối cảnh nào lúc vào lệnh dẫn tới lệnh thắng.</p>';
    renderEntryLog(result.metrics);
    renderSummary(result.metrics, result.breakdown);
    renderSummaryML(result.analytics && result.analytics.ml);
    renderChecks(result.checks || [], result.yearly || []);
    renderConfidence(result.confidence);
    renderOos(result.oos);
    window.renderAnalytics(result.analytics, document.getElementById("analytics-body"));
    window.lastVerdict = null; window.lastMC = null;  // a new run invalidates the previous Monte Carlo
    window.renderVerdict(result.verdict, document.getElementById("verdict-body"));
    renderCheckPane(result);
    renderWarnings(result.warnings || [], result.data_quality || {});
    if (multi.length < 2) multiBox.hidden = true;
    const win = result.chart_window;
    statusEl.textContent = `${multi.length > 1 ? `${shortName(multi[k].filename)} · ` : ""}Completed in ${result.execution_time_ms}ms (${result.total_bars} bars${
      win && win.shown_bars < win.total_bars ? `, chart shows last ${win.shown_bars}` : ""})${
      result.run ? ` · run ${result.run.run_id}` : ""}`;
  }

  // Right column (v5): every check as a station, ticked in sequence, then the verdict stamp
  function renderCheckPane(result) {
    const checks = result.checks || [], v = result.verdict, still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const word = { PASS: ["Qua", "ok"], FAIL: ["Trượt", "no"], PENDING: ["Chờ", "wait"] };
    const fmt = (x) => (x === null || x === undefined ? "" : typeof x === "boolean" ? (x ? "có" : "không") : x);
    const box = document.getElementById("pc-stations");
    box.innerHTML = checks.length ? checks.map((c) => { const [w, k] = word[c.status] || [c.status, "wait"];
      return `<div class="sta s-${k}"><span class="n">${esc(c.label)}</span><span class="r ${k}">${w}</span>
        <span class="d">${esc(fmt(c.value))}${c.rule ? ` · ${esc(c.rule)}` : ""}</span></div>`; }).join("") : `<p class="pc-empty">Không có kiểm định.</p>`;
    const stamp = document.getElementById("pc-stamp"), hero = document.getElementById("hero-sentence");
    if (v && !v.error) {
      document.getElementById("pc-verdict").textContent = v.label;
      document.getElementById("pc-note").textContent = `${v.counts.blocker} chặn · ${v.counts.red} nghiêm trọng · ${v.counts.weak} yếu · ${v.counts.strength} điểm sáng`;
      stamp.dataset.c = v.colour; hero.textContent = v.sentence;
    } else hero.textContent = "";
    checksPlayed = false;
    if (step === 3 || step === 4) playChecks();
  }
  // Tick the stations in turn, then press the stamp; once per result
  let checksPlayed = false, checkTimers = [];
  function playChecks() {
    if (checksPlayed || !lastResult) return;
    checksPlayed = true;
    checkTimers.forEach(clearTimeout); checkTimers = [];
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches, v = lastResult.verdict;
    const rows = [...document.querySelectorAll("#pc-stations .sta")], gap = still ? 0 : Math.min(240, 2200 / Math.max(rows.length, 1));
    const stamp = document.getElementById("pc-stamp");
    rows.forEach((e) => e.classList.remove("lit", "scan")); stamp.hidden = true; stamp.classList.remove("press");
    rows.forEach((e, i) => checkTimers.push(setTimeout(() => { e.classList.add("scan", "lit"); setTimeout(() => e.classList.remove("scan"), 900); }, 350 + i * gap)));
    if (v && !v.error) checkTimers.push(setTimeout(() => { stamp.hidden = false; stamp.classList.add("press"); }, 350 + rows.length * gap + 150));
  }
  document.getElementById("pc-open").addEventListener("click", () => document.querySelector('[data-tab="tab-verdict"]').click());

  // Five steps, one screen each. The layout follows the step (body[data-step]); "Tiếp" moves on, running when needed.
  const STEPS = [null,
    { tab: null,             next: "Chạy backtest", hint: "Chọn dữ liệu, khung thời gian ở trên và viết strategy." },
    { tab: "tab-price",      next: "Kiểm định",     hint: "Giá, lệnh vào ra và equity của lần chạy." },
    { tab: "tab-summary",    next: "Phán quyết",    hint: "Từng kiểm định độ tin cậy, qua hay trượt." },
    { tab: "tab-verdict",    next: "Triển khai",    hint: "Điểm sáng, điểm tối và việc nên làm." },
    { tab: "tab-montecarlo", next: "Xuất báo cáo PDF", hint: "Mô phỏng tương lai trước khi mang lên tài khoản." }];
  let step = 1;
  const stepNext = document.getElementById("step-next"), stepBack = document.getElementById("step-back");
  function goStep(n, { fromTab = false } = {}) {
    n = Math.max(1, Math.min(5, n));
    const apply = () => {
      step = n;
      document.body.dataset.step = n;
      document.querySelectorAll("#line .st").forEach((b) => {
        const k = +b.dataset.step; b.classList.toggle("on", k === n); b.classList.toggle("done", k < n); });
      document.getElementById("line").style.setProperty("--progress", `${(n - 1) / 4}`);
      document.getElementById("step-hint").textContent = STEPS[n].hint;
      stepBack.hidden = n === 1;
      stepNext.hidden = !STEPS[n].next;
      if (STEPS[n].next) stepNext.querySelector("span").textContent = STEPS[n].next;
      if (STEPS[n].tab && !fromTab) document.querySelector(`[data-tab="${STEPS[n].tab}"]`).click();
      if (n === 3 || n === 4) playChecks();
      // Panes animate their width for ~0.9s; refit the charts once they have their final size
      clearTimeout(goStep.fit);
      goStep.fit = setTimeout(() => { if (lastResult && n > 1) chartManager.renderData(lastResult, { fit: true }); }, 950);
    };
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (n === step || still || !document.startViewTransition || document.hidden) return apply();
    document.documentElement.dataset.dir = n > step ? "fwd" : "back";
    const t = document.startViewTransition(apply);
    const rescue = () => { if (step !== n) apply(); };  // a skipped transition must still change the step
    t.updateCallbackDone.catch(rescue); t.ready.catch(() => {}); t.finished.catch(() => {});
  }
  // Step 1 -> 2 means "run it": no result yet, or the code changed since
  stepNext.addEventListener("click", async () => {
    if (step === 5) { document.getElementById("btn-report").click(); return; }
    if (step === 1) { stepNext.classList.add("busy"); await runBacktest(); stepNext.classList.remove("busy"); if (lastResult) goStep(2); return; }
    goStep(step + 1);
  });
  stepBack.addEventListener("click", () => goStep(step - 1));
  document.querySelectorAll("#line .st").forEach((b) => b.addEventListener("click", () => goStep(+b.dataset.step)));
  document.querySelectorAll(".tab-btn").forEach((b) => b.addEventListener("click", () => {
    const k = STEPS.findIndex((x) => x && x.tab === b.dataset.tab);
    if (k > 0 && k !== step) goStep(k, { fromTab: true });
  }));
  document.addEventListener("keydown", (e) => {
    if (!(e.altKey && (e.key === "ArrowRight" || e.key === "ArrowLeft"))) return;
    e.preventDefault(); (e.key === "ArrowRight" ? stepNext : stepBack).click();
  });
  goStep(1);

  // Run backtest
  async function runBacktest() {
    if (!editor) return;
    const seq = ++runSeq;
    saveSession();

    // Stays clickable: a new click supersedes the running request (runSeq drops the stale response)
    runBtn.classList.add("is-running");
    runBtn.innerHTML = `Running...`;
    const started = Date.now();
    const tick = () => {
      if (seq === runSeq) statusEl.textContent = `Loading data and simulating orders… ${Math.round((Date.now() - started) / 1000)} s`;
    };
    tick();
    const ticker = setInterval(tick, 1000);

    try {
      const res = await fetch("/api/backtest/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: requestBody(),
      });

      if (!res.ok) {
        const errData = await res.json();
        throw new Error(formatError(errData.detail) || "Backtest calculation failed");
      }

      const result = await res.json();
      if (seq !== runSeq) return;  // a newer request (e.g. another dataset) superseded this one
      const strategyKey = Object.keys((result.run && result.run.parameters) || {}).sort().join(",");
      if (strategyChanged || (lastStrategyKey !== null && strategyKey !== lastStrategyKey)) resetAnalysis();
      strategyChanged = false;
      lastStrategyKey = strategyKey;
      multi = [{ filename: datasetSelect.value, result }];
      activeIdx = 0;
      showResult(0);
      if (step === 1) goStep(2);
      showToast(`Backtest completed in ${result.execution_time_ms}ms!`);

      await runExtras(seq);
    } catch (err) {
      if (seq !== runSeq) return;
      statusEl.textContent = `Error: ${err.message}`;
      showToast(err.message, true);
      // The compared datasets do not depend on the main one: still run them and show the first that worked
      multi = [{ filename: datasetSelect.value, error: err.message }];
      activeIdx = 0;
      lastResult = null;  // the screen no longer matches the settings: stop the report and steps using the old run
      document.body.classList.add("result-stale");
      await runExtras(seq);
      const first = multi.findIndex((m) => m.result);
      if (seq === runSeq && first > 0) {
        activeIdx = first;
        showResult(first);
        renderMultiTable();
      }
    } finally {
      clearInterval(ticker);
      if (seq === runSeq) {
        runBtn.classList.remove("is-running");
        runBtn.innerHTML = `Run Backtest <span class="shortcut-pill">⌘↵</span>`;
      }
    }
  }

  function renderWarnings(warnings, q) {
    const el = document.getElementById("warnings-banner");
    const chip = document.getElementById("btn-notes");
    // Results-invalidating problems stay expanded; data notes (back-adjusted, duplicates) collapse to a chip
    const serious = warnings.some((w) => /^(LOOKAHEAD|Account wiped|Entries skipped|fill\(\) order)/.test(w));
    chip.hidden = warnings.length === 0;
    chip.querySelector("span").textContent = `${warnings.length} data note${warnings.length === 1 ? "" : "s"}`;
    el.hidden = warnings.length === 0 || !serious;
    el.innerHTML = warnings.map((w) => `<div class="${w.startsWith("LOOKAHEAD") ? "text-danger" : "text-warning"}">⚠ ${
      w.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]))}</div>`).join("");
    if (q.bars) {
      statusEl.title = `Data: ${q.bars} bars ${q.first_bar} → ${q.last_bar}; ${q.nan_rows_dropped ?? 0} NaN rows and ${
        q.duplicate_timestamps_dropped ?? 0} duplicates dropped; largest gap ${q.largest_gap_hours} h`;
    }
  }

  document.getElementById("btn-notes").addEventListener("click", () => {
    const el = document.getElementById("warnings-banner");
    el.hidden = !el.hidden;
  });

  // FastAPI validation errors arrive as a list of {loc, msg}
  function formatError(detail) {
    if (Array.isArray(detail)) return detail.map((d) => `${d.loc?.slice(-1)[0]}: ${d.msg}`).join("; ");
    return detail;
  }

  // Plotly (3D views, Monte Carlo cone, heatmaps) loads on first use
  let plotlyReady = null;
  const loadPlotly = () => plotlyReady ||= new Promise((ok, fail) => {
    const s = document.createElement("script");
    s.src = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js";
    const amd = window.define;  // Monaco's AMD loader would capture Plotly as a module instead of window.Plotly
    window.define = undefined;
    s.onload = () => { window.define = amd; window.onPlotlyLoad?.(); ok(); };
    s.onerror = () => { window.define = amd; plotlyReady = null; fail(new Error("Could not load the 3D library (needs internet).")); };
    document.head.appendChild(s);
  });

  // Monte Carlo
  let lastMc = null;
  const mcBtn = document.getElementById("btn-mc");
  const mcSummary = document.getElementById("mc-summary");

  async function runMonteCarlo() {
    if (!editor) return;
    mcBtn.disabled = true;
    mcBtn.textContent = "Simulating...";
    mcSummary.className = "result-box";
    mcSummary.textContent = "Running simulations...";
    const epoch = analysisEpoch;
    try {
      const res = await fetch("/api/backtest/montecarlo", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: activeBody({
          method: document.getElementById("mc-method").value,
          n_sims: parseInt(document.getElementById("mc-sims").value, 10) || 200,
          seed: parseInt(document.getElementById("mc-seed").value, 10) || 0,
          ruin_drawdown_pct: parseFloat(document.getElementById("mc-ruin").value) || 50,
          haircut: document.getElementById("mc-haircut").checked,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(formatError(data.detail) || "Monte Carlo failed");
      if (epoch !== analysisEpoch) return;  // a new run or strategy since: this reply belongs to the old one
      renderMonteCarloSummary(data);
      lastMc = data;
      await renderMonteCarloCone(data);
      await renderFitPlot(data.model_fit);
    } catch (err) {
      mcSummary.textContent = `Error: ${err.message}`;
      showToast(err.message, true);
    } finally {
      mcBtn.disabled = false;
      mcBtn.textContent = "Run Monte Carlo";
    }
  }

  // Monte Carlo paths through the eight ML methods (core/analytics_ml.py mc_ml)
  function mcMlBlock(m, d) {
    if (!m) return "";
    if (m.error) return `<p class="text-muted">ML view unavailable: ${esc(m.error)}</p>`;
    const f = (v, k = 2) => (v == null || !isFinite(v) ? "–" : Number(v).toFixed(k));
    const best = m.classifiers ? [...m.classifiers].sort((a, b) => b.auc - a.auc)[0] : null;
    const mini = (path, color) => { const lo = Math.min(...path, 1), hi = Math.max(...path, 1), X = (i) => (i / (path.length - 1)) * 200, Y = (v) => 70 - (v - lo) / ((hi - lo) || 1) * 66;
      return `<svg viewBox="0 0 200 74" class="ml-mini"><line x1="0" x2="200" y1="${Y(1)}" y2="${Y(1)}" stroke="var(--line-strong)" stroke-dasharray="3 3"/><path d="${path.map((v, i) => `${i ? "L" : "M"}${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join("")}" fill="none" stroke="${color}" stroke-width="1.8"/></svg>`; };
    const cols = ["var(--pos)", "var(--accent)", "var(--warn)", "var(--neg)"];
    const pc = m.pca;
    return `<div class="ml-box"><h4>Học máy trên ${m.n_sims} đường mô phỏng</h4>
      <p><b>Cảnh báo sớm.</b> Đường "xấu" = sụt giảm lớn nhất thuộc 20% tệ nhất (≥ ${f(m.bad_threshold_dd, 1)}%). ${f(m.already_bad_share * 100, 0)}% đường đã vượt ngưỡng ngay ở mốc (xấu hiển nhiên, không tính).
        Với ${m.n_open} đường chưa vượt, chỉ nhìn ${m.checkpoint_trades}/${m.total_trades} lệnh đầu,
        ${best ? `${esc(best.name)} nhận ra đường xấu với AUC <b>${f(best.auc)}</b> (p Holm ${f(best.auc_p_holm, 3)}).` : "không đủ đường xấu/tốt để học."}
        ${m.n_sims < 600 ? '<span class="text-muted">Dưới 600 mô phỏng: phần kiểm nhỏ, AUC còn nhiễu; tăng số mô phỏng để chắc hơn.</span>' : ""}</p>
      ${m.classifiers ? `<table class="trades-table ml-t"><thead><tr><th>Mô hình (học 1/2 mô phỏng, kiểm 1/2 còn lại)</th><th>AUC</th><th>p Holm</th></tr></thead><tbody>${m.classifiers.map((c) => `<tr><td>${esc(c.name)}</td><td>${f(c.auc)}</td><td>${f(c.auc_p_holm, 3)}</td></tr>`).join("")}</tbody></table>` : ""}
      ${m.warning_rule ? `<p><b>Luật dừng giao dịch (cây độ sâu 2)</b>, đọc ở lá: [đường tốt, đường xấu]. Dùng làm ngưỡng theo dõi khi chạy thật.</p><pre class="ml-pre">${esc(m.warning_rule)}</pre>` : ""}
      <p><b>Linear regression:</b> các chỉ số ở mốc giải thích ${f(m.linear.r2 * 100, 0)}% biến thiên của sụt giảm lớn nhất cuối cùng.
        ${m.linear.coef.map((c) => `<span class="ml-chip ${Math.abs(c.t) >= 2 ? (c.b > 0 ? "neg" : "pos") : ""}">${esc(m.labels[c.feature])} ${c.b > 0 ? "+" : ""}${f(c.b, 2)} (t ${f(c.t, 1)})</span>`).join(" ")}</p>
      <p><b>k-means · 4 kịch bản điển hình</b> (đường đại diện của mỗi cụm, vốn = 1 ở vạch đứt):</p>
      <div class="ml-arch">${m.archetypes.map((a, i) => `<div>${mini(a.path, cols[i])}<b>${f(a.share * 100, 0)}% mô phỏng</b><small>cuối ${f(a.median_final_pct, 0)}% · sụt ${f(a.median_maxdd_pct, 0)}%</small></div>`).join("")}</div>
      <p><b>PCA hình dạng đường:</b> PC1 ${f(pc.explained[0] * 100, 0)}% (mức cuối), PC2 ${f((pc.explained[1] || 0) * 100, 0)}% (thời điểm sụt giảm)${pc.real_percentile ? `; đường backtest thật nằm ở phân vị ${f(pc.real_percentile[0] * 100, 0)}% trên PC1 và ${f(pc.real_percentile[1] * 100, 0)}% trên PC2` : ""}.
        ${pc.real_percentile && (pc.real_percentile[0] > 0.95) ? '<span class="text-danger">Đường thật tốt hơn 95% mô phỏng: may mắn về thứ tự lệnh có thể đã làm backtest đẹp hơn thực tế.</span>' : ""}</p>
    </div>`;
  }

  function renderMonteCarloSummary(d) {
    window.lastMC = d;  // for the PDF report
    if (lastResult) window.refreshVerdictWithMC(lastResult.verdict_inputs, d, document.getElementById("verdict-body"));
    const row = (label, dist, real, suffix = "%") => dist ? `
      <tr><td colspan="2"><b>${label}</b> (real ${real}${suffix})</td></tr>
      <tr><td>p5 / p50 / p95</td><td>${dist.p5} / ${dist.p50} / ${dist.p95}</td></tr>` : "";
    let verdict = "";
    if (d.p_value !== undefined) {
      const strong = d.p_value < 0.05;
      verdict = `<p class="${strong ? "text-success" : "text-warning"}">p-value ${d.p_value}: ${
        strong ? "random markets rarely match this Sharpe." : "random markets often match this Sharpe, so the edge is doubtful."}</p>`;
    }
    const f = d.model_fit;
    const fit = f ? `<p class="${f.fits ? "text-success" : "text-warning"}">Model fit: ${f.fits ? "looks like the real returns."
      : `does not match on ${f.failed.join(", ")}, so read this p-value with care.`}
      <span class="text-muted">Largest distribution gap ${f.ks} (limit 0.05), tails ${f.tail_ratio}× real, volatility clustering ${f.acf_abs_model} vs ${f.acf_abs_real}. Limits are a rule of thumb.</span></p>` : "";
    const gf = d.garch;
    const garch = gf ? `<p class="text-muted">GJR-GARCH(1,1) by quasi-maximum likelihood on ${gf.n.toLocaleString()} bar returns:
      σ²ₜ = ω + (α + γ·1[eₜ₋₁ &lt; 0])·e²ₜ₋₁ + β·σ²ₜ₋₁ with α = ${gf.alpha.toFixed(4)}, γ = ${gf.gamma.toFixed(4)}, β = ${gf.beta.toFixed(4)}
      (persistence α + β + γ/2 = ${gf.persistence.toFixed(4)}${gf.converged ? "" : ", <span class=\"text-warning\">optimizer did not converge</span>"}).
      Each path resamples the fitted standardised residuals (filtered historical simulation, Barone-Adesi et al. 1999).</p>` : "";
    const mlEl = document.getElementById("mc-ml"); if (mlEl) mlEl.innerHTML = mcMlBlock(d.ml, d);
    mcSummary.innerHTML = `${d.ml && !d.ml.error ? '<p class="text-muted">Học máy trên các đường mô phỏng: xem bên dưới biểu đồ.</p>' : ""}${haircutLine(d.haircut)}${fit}${garch}
      <div>${d.n_sims} sims · ${d.execution_time_ms} ms${d.failed_sims ? ` · ${d.failed_sims} failed` : ""}${
        d.floored_paths ? ` · <span class="text-warning">${d.floored_paths} paths hit the price floor (model crossed zero)</span>` : ""}</div>
      ${verdict}
      <table>
        ${row("Return", d.total_return_pct, d.real.total_return_pct)}
        ${row("Max drawdown", d.max_drawdown_pct, d.real.max_drawdown_pct)}
        ${row("Sharpe", d.sharpe_ratio, d.real.sharpe_ratio, "")}
        <tr><td>P(loss)</td><td>${d.prob_loss_pct}%</td></tr>
        <tr><td>Risk of ruin</td><td>${d.risk_of_ruin_pct}%</td></tr>
      </table>
      ${mcMeaning(d)}
      ${d.x_axis === "trade" ? `<p class="text-muted">Closed-trade equity only; intrabar and open-trade drawdown are not included. A path that reaches zero equity stays there (a wiped-out account cannot take the next trade).</p>` : ""}
      ${d.method === "trade_shuffle" ? `<p class="text-muted">Shuffle keeps the same trades in a new order, so the final return is the same in every run (unless the account is wiped out on the way): read the drawdown and ruin numbers, not P(loss). Use bootstrap to see how the total could differ.</p>` : ""}`;
  }

  // one line per Monte Carlo number: what it means for trading this strategy
  function mcMeaning(d) {
    const r = d.total_return_pct, m = d.max_drawdown_pct, real = d.real || {}, out = [];
    const r1 = (v) => Number(v).toFixed(1);
    if (r && d.method !== "trade_shuffle") {
      out.push(r.p5 < 0 ? `Kịch bản xấu 5%: kết thúc lỗ ${Math.abs(r.p5).toFixed(1)}%. Cứ 20 lần làm lại thì khoảng 1 lần lỗ cỡ đó.`
        : `Ngay cả kịch bản xấu 5% vẫn lãi ${r.p5.toFixed(1)}%: lợi nhuận không phụ thuộc vào vài lệnh may mắn.`);
      if (real.total_return_pct > r.p95) out.push("Kết quả backtest cao hơn 95% mô phỏng: backtest có thể là phiên bản may mắn; kỳ vọng thực tế gần trung vị hơn.");
      else if (real.total_return_pct < r.p5) out.push("Kết quả backtest thấp hơn 95% mô phỏng: thứ tự lệnh thật kém may.");
    }
    if (m) {
      out.push(`Sụt giảm: trung vị ${r1(m.p50)}%, xấu 5% là ${r1(m.p95)}% (backtest ${r1(real.max_drawdown_pct)}%). Khi chạy thật nên chuẩn bị tinh thần và vốn cho mức ${r1(m.p95)}%, không phải mức của backtest.`);
      if (real.max_drawdown_pct < m.p50) out.push("Sụt giảm của backtest nhẹ hơn trung vị: đường thật đã may mắn về thứ tự lệnh.");
    }
    if (d.method === "trade_bootstrap" && d.prob_loss_pct != null) out.push(`P(lỗ) ${d.prob_loss_pct}%: ${d.prob_loss_pct > 20 ? "lãi hiện tại khá mong manh, một bộ lệnh khác có thể ra lỗ." : d.prob_loss_pct < 5 ? "gần như luôn có lãi với bộ lệnh tương tự." : "đa số kịch bản có lãi."}`);
    if (d.risk_of_ruin_pct != null) out.push(`Risk of ruin ${d.risk_of_ruin_pct}%: ${d.risk_of_ruin_pct > 5 ? "quá cao, giảm khối lượng mỗi lệnh." : d.risk_of_ruin_pct > 0 ? "có nhưng thấp." : "không mô phỏng nào chạm ngưỡng cháy bạn đặt."}`);
    const sr = d.stop_rule;
    if (sr) out.push(`Ngưỡng dừng khi chạy thật: quy tắc 150% MDD backtest = ${r1(sr.stop_at_pct)}%; ${r1(sr.false_alarm_pct)}% mô phỏng của chính chiến lược này vẫn vượt mức đó. ${sr.advice === "mc_p95" ? `Báo động giả quá nhiều, nên dừng ở ${r1(sr.recommended_stop_pct)}% (p95 Monte Carlo ${r1(sr.mc_p95_pct)}%).` : `Đủ chặt, dùng ${r1(sr.stop_at_pct)}%.`}`);
    if (d.p_value !== undefined) out.push(d.p_value < 0.05 ? "Thị trường ngẫu nhiên hiếm khi cho Sharpe này: tín hiệu có cấu trúc thật." : "Thị trường ngẫu nhiên thường cho Sharpe tương đương: lợi thế đáng ngờ.");
    return out.length ? `<div class="mc-mean"><b>Ý nghĩa</b><ul>${out.map((x) => `<li>${x}</li>`).join("")}</ul></div>` : "";
  }

  function renderSummaryML(m) {
    const el = document.getElementById("summary-ml"); if (!el) return;
    if (!m || m.error) { el.innerHTML = m && m.error ? `<p class="text-muted">Học máy: ${esc(m.error)}</p>` : ""; return; }
    const a = m.attribution, f = (v, k = 2) => (v == null || !isFinite(v) ? "–" : Number(v).toFixed(k));
    const sig = (t) => Math.abs(t) >= 2;
    const unstable = (m.regimes || []).filter((g) => g.test_days >= 30 && g.train_sharpe != null && g.test_sharpe != null && Math.sign(g.train_sharpe) !== Math.sign(g.test_sharpe)).length;
    const cl = m.classifiers ? m.classifiers.some((c) => c.auc_p_holm < 0.05) : null;
    const rows = [
      ["Alpha / năm", `${f(a.alpha_ann * 100, 1)}% (t ${f(a.alpha_t, 1)})`, sig(a.alpha_t) && a.alpha_ann > 0 ? "Lãi vượt phần đến từ thị trường." : "Chưa có ý nghĩa: lãi giải thích được bằng beta."],
      ["Beta", `${f(a.beta)} (R² ${f(a.r2)})`, a.beta > 0.7 ? "Đi theo thị trường mạnh: thị trường sập thì chiến lược cũng sập." : a.beta < 0.3 ? "Ít phụ thuộc thị trường." : "Phụ thuộc vừa phải."],
      ["Market timing γ", `${f(a.timing_gamma, 1)} (t ${f(a.timing_t, 1)})`, sig(a.timing_t) ? (a.timing_gamma > 0 ? "Như mua quyền chọn: lãi khi thị trường biến động mạnh." : "Như bán quyền chọn: thiệt khi thị trường biến động mạnh.") : "Không có kỹ năng chọn thời điểm."],
      ["Chế độ thị trường (k-means)", `${unstable} chế độ đổi dấu`, unstable ? "Hiệu quả trong cùng một chế độ đổi dấu giữa giai đoạn học và kiểm: đừng bật/tắt theo chế độ." : "Hiệu quả theo chế độ giữ cùng dấu giữa hai giai đoạn."],
      ["Dự báo ngày lãi (5 mô hình)", cl == null ? "–" : cl ? "có tín hiệu" : "không", cl ? "Trạng thái thị trường hôm trước có báo trước ngày lãi; thử bộ lọc, kiểm ngoài mẫu." : "Không đoán được: bộ lọc theo thị trường khó cải thiện."]];
    el.innerHTML = `<div class="ml-box"><h4>Học máy · tóm tắt (chi tiết ở tab Analytics)</h4><table class="trades-table ml-t"><thead><tr><th>Đo</th><th>Kết quả</th><th>Ý nghĩa</th></tr></thead><tbody>${rows.map((r) => `<tr><td>${r[0]}</td><td>${r[1]}</td><td>${r[2]}</td></tr>`).join("")}</tbody></table></div>`;
  }

  function haircutLine(c) {
    if (!c) return "";
    return `<p class="hint">Edge after haircut: keeps ${(c.factor * 100).toFixed(0)}% of the average profit
      (Sharpe ${c.sharpe} → ${c.haircut_sharpe ?? "–"}, ${c.n_trials} effective trials).${c.factor === 1 ? " Nothing to take off yet: no search recorded, or no positive edge." : ""}</p>`;
  }

  async function renderFitPlot(f) {
    const el = document.getElementById("mc-fit-plot");
    el.hidden = !f;
    if (!f) return;
    const p = palette();
    const axis = (t) => ({ title: { text: t }, range: [0, 1], color: p.text2, gridcolor: p.inkA(0.06), zerolinecolor: p.inkA(0.12) });
    await Plotly.react(el, [
      { x: [0, 1], y: [0, 1], mode: "lines", line: { color: p.inkA(0.3), dash: "dot", width: 1 }, name: "perfect fit", hoverinfo: "skip" },
      { x: f.pp.real, y: f.pp.model, mode: "lines", line: { color: p.accent, width: 2 }, name: "model vs real" },
    ], { paper_bgcolor: p.bg, plot_bgcolor: p.bg, font: { color: p.text2, size: 11, family: "Geist, ui-sans-serif, system-ui" },
      margin: { l: 56, r: 12, t: 28, b: 40 }, legend: { orientation: "h", x: 0, y: 1, yanchor: "bottom", bgcolor: "rgba(0,0,0,0)" },
      xaxis: axis("Real returns: share below"), yaxis: axis("Model returns: share below") }, { displaylogo: false, responsive: true });
  }

  // Cone: 5-95% and 25-75% bands of the simulated equity, median, real path; right: max drawdown distribution
  async function renderMonteCarloCone(d) {
    const el = document.getElementById("mc-chart-container");
    await loadPlotly();
    const p = palette();
    const x = d.fan.x;
    const band = (lo, hi, alpha, name) => [
      { x, y: d.fan.bands[lo], mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false },
      { x, y: d.fan.bands[hi], mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: p.inkA(alpha), name, hoverinfo: "skip" }];
    const samples = d.fan.samples.map((y) => ({ x, y, mode: "lines", line: { width: 1, color: p.inkA(0.12) },
      hoverinfo: "skip", showlegend: false }));
    const h = d.dd_hist;
    const mids = h.edges.slice(0, -1).map((e, i) => (e + h.edges[i + 1]) / 2);
    const traces = [...band("p5", "p95", 0.10, "5–95% of runs"), ...band("p25", "p75", 0.18, "25–75% of runs"), ...samples,
      { x, y: d.fan.bands.p50, mode: "lines", line: { width: 1.5, color: p.text2, dash: "dot" }, name: "median" },
      { x, y: d.fan.real, mode: "lines", line: { width: 2, color: p.accent }, name: "actual" },
      { type: "bar", x: mids, y: h.counts, xaxis: "x2", yaxis: "y2", marker: { color: "rgba(194,59,51,0.7)" },
        name: "max DD (runs)", hovertemplate: "DD %{x:.1f}%: %{y} runs<extra></extra>" }];
    traces.forEach((t) => { if (!t.type) t.line = { ...t.line, shape: "spline", smoothing: 0.6 }; });  // smooth curves
    const axis = { gridcolor: p.inkA(0.06), zerolinecolor: p.inkA(0.12), color: p.text2, linecolor: "rgba(0,0,0,0)" };
    const layout = { paper_bgcolor: p.bg, plot_bgcolor: p.bg, font: { color: p.text2, size: 11, family: "Geist, ui-sans-serif, system-ui" },
      margin: { l: 56, r: 12, t: 36, b: 40 }, bargap: 0.05,
      legend: { orientation: "h", x: 0, y: 1, yanchor: "bottom", bgcolor: "rgba(0,0,0,0)", font: { size: 10 } },
      xaxis: { ...axis, domain: [0, 0.66], title: { text: d.x_axis === "trade" ? "Trade #" : "Bar" } },
      yaxis: { ...axis, title: { text: "Equity" } },
      xaxis2: { ...axis, domain: [0.74, 1], anchor: "y2", title: { text: "Max drawdown %" } },
      yaxis2: { ...axis, anchor: "x2", title: { text: "Runs" } },
      shapes: [{ type: "line", xref: "x2", yref: "paper", x0: h.real, x1: h.real, y0: 0, y1: 1,
        line: { color: p.accent, width: 2 } }],
      annotations: [{ xref: "x2", yref: "paper", x: h.real, y: 1, text: `actual ${h.real.toFixed(1)}%<br>${h.pct_worse_than_real}% of runs worse`,
        showarrow: false, yanchor: "top", xanchor: "left", font: { size: 10, color: p.accent } }] };
    await Plotly.react(el, traces, layout, { displaylogo: false, responsive: true });
  }

  mcBtn.addEventListener("click", runMonteCarlo);


  // Prop firm evaluation Monte Carlo
  const pfBtn = document.getElementById("btn-pf");
  pfBtn.addEventListener("click", async () => {
    const num = (id) => (document.getElementById(id).value === "" ? null : parseFloat(document.getElementById(id).value));
    const out = document.getElementById("pf-summary");
    pfBtn.disabled = true;
    pfBtn.textContent = "Simulating...";
    out.textContent = "Simulating evaluations...";
    out.scrollIntoView({ block: "nearest", behavior: "smooth" });
    try {
      const res = await fetch("/api/backtest/propfirm", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: activeBody({
          start_balance: num("pf-start"), profit_target: num("pf-target"), max_drawdown: num("pf-dd"),
          haircut: document.getElementById("mc-haircut").checked,
          daily_loss_limit: num("pf-dll"), max_days: parseInt(document.getElementById("pf-days").value, 10) || 60,
          contracts: document.getElementById("pf-contracts").value.split(",").map(parseFloat).filter((x) => x > 0),
          n_sims: Math.max(1000, parseInt(document.getElementById("mc-sims").value, 10) || 0),  // cheap: under 1,000 the pass rate is only good to ±3 points
          seed: parseInt(document.getElementById("mc-seed").value, 10) || 0,
        }),
      });
      const d = await res.json();
      if (!res.ok) throw new Error(formatError(d.detail) || "Prop firm simulation failed");
      out.innerHTML = `${haircutLine(d.haircut)}${streakLine(d)}<div>${d.n_sims} sims · ${d.trading_days} sessions (${d.days_with_trades} with trades) · best size <b>${d.best_contracts}</b></div>
        <table><tr><td><b>Size</b></td><td>Pass</td><td>Fail</td><td>Timeout</td><td>Days</td></tr>${d.by_contracts.map((r) =>
          `<tr><td>${r.contracts}</td><td class="text-success" title="± one standard error of the simulation; more simulations narrow it">${r.pass_pct}% <span class="text-muted">±${r.pass_se_pct}</span></td><td class="text-danger">${r.fail_pct}%</td>
           <td>${r.timeout_pct}%</td><td>${r.median_days_to_pass ?? "–"}</td></tr>`).join("")}</table>
        <p class="text-muted">Use fixed contracts in Properties so P&amp;L scales per contract.</p>`;
      out.scrollIntoView({ block: "nearest", behavior: "smooth" });
    } catch (err) {
      out.textContent = `Error: ${err.message}`;
      showToast(err.message, true);
    } finally {
      pfBtn.disabled = false;
      pfBtn.textContent = "Run prop firm simulation";
    }
  });

  // Days are drawn independently: say so when the backtest's days are not
  function streakLine(d) {
    if (!d.day_autocorr_significant) return "";
    return `<div class="text-warning">Daily P&amp;L is ${d.day_autocorr > 0 ? "streaky" : "mean-reverting"} (lag-1 correlation ${d.day_autocorr.toFixed(2)}).
      The simulation draws days independently, so real ${d.day_autocorr > 0 ? "losing runs can be longer and the fail rate higher" : "runs are shorter and the fail rate lower"} than shown.</div>`;
  }

  // ---------------------------------------------------------------- Prop scan: many firms' plans on the same paths
  const pscanBtn = document.getElementById("btn-pscan");
  const pscanBox = document.getElementById("pscan-box");
  let propPlans = [];
  async function loadPropPlans() {
    propPlans = (await (await fetch("/api/propfirm/plans")).json()).plans;
    const firms = [...new Set(propPlans.map((p) => p.firm))];
    document.getElementById("pscan-plans").innerHTML = firms.map((f) => `<div class="pscan-firm"><b>${esc(f)}</b>${
      propPlans.filter((p) => p.firm === f).map((p) => `<label class="check" title="${esc(p.confidence)}${p.fee ? ` · $${p.fee} ${esc(p.fee_note)}` : ""}">
        <input type="checkbox" value="${esc(p.id)}"${p.size === 50000 ? " checked" : ""}> ${esc(p.name.replace(`${f} `, ""))}</label>`).join("")}</div>`).join("");
  }
  loadPropPlans().catch(() => {});

  pscanBtn.addEventListener("click", async () => {
    const plans = [...document.querySelectorAll("#pscan-plans input:checked")].map((el) => el.value);
    if (!plans.length) return showToast("Tick at least one plan.", true);
    pscanBtn.disabled = true;
    pscanBtn.textContent = "Scanning...";
    pscanBox.hidden = false;
    pscanBox.textContent = `Simulating ${plans.length} plans…`;
    try {
      const res = await fetch("/api/backtest/propscan", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: activeBody({
          plans,
          haircut: document.getElementById("mc-haircut").checked,
          contracts: document.getElementById("pf-contracts").value.split(",").map(parseFloat).filter((x) => x > 0),
          n_sims: parseInt(document.getElementById("mc-sims").value, 10) || 1000,
          seed: parseInt(document.getElementById("mc-seed").value, 10) || 0,
        }),
      });
      const d = await res.json();
      if (!res.ok) throw new Error(formatError(d.detail) || "Prop scan failed");
      const money = (v) => (v === null || v === undefined ? "–" : formatCurrency(v));
      pscanBox.innerHTML = `${haircutLine(d.haircut)}${streakLine(d)}<p class="hint">${d.n_sims} paths per plan, same paths for every plan · ${d.trading_days} sessions in the backtest ·
        ${(d.execution_time_ms / 1000).toFixed(1)} s · rules checked ${esc(d.checked)}. Cost per pass = evaluation fees per funded account
        (activation fees not included). Firms change rules often: confirm on their site.</p>
        <table class="trades-table"><thead><tr><th>Plan</th><th>Contracts</th><th>Pass %</th><th>Fail %</th><th>Timeout %</th>
        <th>Median sessions to pass</th><th>Fee</th><th>Cost per pass</th></tr></thead><tbody>${d.rows.map((r) => `
        <tr class="${r.over_max_contracts ? "row-muted" : ""}"><td title="${esc(r.confidence)}">${esc(r.name)}${
          r.confidence !== "official" ? ' <span class="tag">unverified</span>' : ""}</td>
        <td>${r.contracts}${r.over_max_contracts ? ' <span class="tag">over limit</span>' : ""}</td>
        <td class="text-success">${r.pass_pct}% <span class="text-muted">±${r.pass_se_pct}</span></td><td class="text-danger">${r.fail_pct}%</td><td>${r.timeout_pct}%</td>
        <td>${r.median_days_to_pass ?? "–"}</td><td title="${esc(r.fee_note)}">${r.fee ? `$${r.fee}` : "–"}</td>
        <td>${money(r.cost_per_pass)}</td></tr>`).join("")}</tbody></table>`;
    } catch (err) {
      pscanBox.textContent = `Error: ${err.message}`;
      showToast(err.message, true);
    } finally {
      pscanBtn.disabled = false;
      pscanBtn.textContent = "Run prop scan";
    }
  });

  // ---------------------------------------------------------------- Optimization / walk-forward
  const optMode = document.getElementById("opt-mode");
  const optBtn = document.getElementById("btn-opt");
  const optSummary = document.getElementById("opt-summary");
  // one summary box for a grid optimization, in the Kết luận style
  function optimizeVerdict(d, best, show) {
    const good = [], bad = [], f = (v, k = 2) => (v == null || !isFinite(v) ? "–" : Number(v).toFixed(k));
    const judge = (ok, area, text) => (ok ? good : bad).push(`<li><b>${area}:</b> ${text}</li>`);
    if (best && best.dsr_pct != null) judge(best.dsr_pct >= 95, "Đa kiểm định", `DSR ô tốt nhất ${f(best.dsr_pct, 1)}% ${best.dsr_pct >= 95 ? "(≥ 95%: vượt được phần may mắn do thử nhiều)" : "(< 95%: có thể chỉ là ô may mắn nhất)"}.`);
    if (best && best.luck) judge(best.luck.sharpe_net_of_luck > 0, "Sharpe trừ may mắn", `${f(best.luck.sharpe_net_of_luck)}: ${best.luck.sharpe_net_of_luck > 0 ? "còn lợi thế sau khi trừ mức may mắn kỳ vọng." : "không còn gì sau khi trừ may mắn."}`);
    if (best && best.holdout && best.metrics) judge((best.holdout.net_profit ?? 0) > 0, "Holdout", `ô tốt nhất ${(best.holdout.net_profit ?? 0) > 0 ? "vẫn lãi" : "lỗ"} trên phần dữ liệu chưa dùng để xếp hạng (${formatCurrency(best.holdout.net_profit ?? 0)}).`);
    const pbo = d.pbo && (d.pbo.pbo ?? d.pbo.pbo_pct / 100);
    if (pbo != null && isFinite(pbo)) judge(pbo < 0.2, "PBO", `${f(pbo * 100, 0)}% ${pbo < 0.2 ? "(việc chọn ô tốt nhất đáng tin)." : "(chọn ô tốt nhất gần như tung đồng xu; chọn theo vùng/họ)."}`);
    if (d.spp) judge(d.spp.profitable_pct >= 60, "Cả lưới (SPP)", `${d.spp.profitable_pct}% số ô có lãi: ${d.spp.profitable_pct >= 60 ? "lợi thế không phụ thuộc chọn tham số khéo." : "phần lớn ô lỗ, lợi thế nằm ở vài ô."}`);
    if (d.min_backtest) judge(d.min_backtest.enough, "Độ dài dữ liệu", `cần ${d.min_backtest.years_needed} năm, có ${d.min_backtest.years_in_sample} năm.`);
    const st = d.structure;
    if (st && st.pca) judge(st.pca.k90 <= Math.max(3, st.pca.n / 10), "Cấu trúc lưới", `${st.pca.k90} thành phần chứa 90% biến thiên: ${st.pca.n} ô thực chất là ${st.pca.k90} chiến lược.`);
    if (st && st.regression) { const border = st.regression.terms.filter((t) => t.term.endsWith("²") && t.b > 0 && Math.abs(t.t) >= 2).map((t) => t.term.slice(0, -1));
      judge(!border.length, "Khoảng quét", border.length ? `tối ưu nằm ở biên của ${border.join(", ")}: mở rộng khoảng quét.` : "không tham số nào có tối ưu ở biên."); }
    if (!good.length && !bad.length) return "";
    const ratio = good.length / (good.length + bad.length), tone = ratio >= 0.7 ? "pos" : ratio >= 0.45 ? "warn" : "neg";
    const pick = st && st.knn ? `Nếu dùng, ưu tiên ô ở giữa vùng phẳng (k-NN): <b>${show(st.knn.best_smoothed.params)}</b> thay vì ô cao nhất đứng một mình.` : "";
    return `<div class="vd-head vd-bg-${tone}" style="margin-top:14px"><div class="vd-label">Tổng kết Optimize: ${ratio >= 0.7 ? "kết quả tối ưu đáng tin" : ratio >= 0.45 ? "dùng được nhưng thận trọng" : "khả năng cao là overfit"}</div>
      <div class="vd-sentence">${good.length} điểm mạnh, ${bad.length} điểm yếu. ${pick}</div></div>
      <div class="vd-cols"><section><h3>Điểm mạnh</h3>${good.length ? `<ul>${good.join("")}</ul>` : '<p class="an-empty">Chưa có.</p>'}</section>
        <section><h3>Điểm yếu</h3>${bad.length ? `<ul>${bad.join("")}</ul>` : '<p class="an-empty">Không phát hiện.</p>'}</section></div>`;
  }

  // PCA / k-means / regression / k-NN on the grid (core/result_ml.py grid_structure)
  function structureBlock(st, show) {
    if (!st || st.error) return st && st.error ? `<p class="text-muted">Grid structure unavailable: ${esc(st.error)}</p>` : "";
    const f2 = (v, d = 2) => (v == null || !isFinite(v) ? "–" : Number(v).toFixed(d));
    const pca = st.pca, fam = st.families || [], reg = st.regression, knn = st.knn;
    const bars = pca ? pca.explained.map((v, i) => `<div class="ml-vbar" title="PC${i + 1}: ${(v * 100).toFixed(1)}%"><i style="height:${Math.max(2, v * 100)}%"></i><small>${i + 1}</small></div>`).join("") : "";
    return `<div class="ml-box"><h4>Grid structure · machine learning on the search itself</h4>
      ${pca ? `<div class="ml-row"><div class="ml-vbars">${bars}</div><p><b>PCA</b> of the ${pca.n} kept combinations' daily P&amp;L: <b>${pca.k90}</b> component${pca.k90 > 1 ? "s" : ""} carry 90% of the variance
        (first one ${(pca.explained[0] * 100).toFixed(0)}%, average pairwise correlation ${f2(pca.avg_corr)}). The grid is really about ${pca.k90} different strateg${pca.k90 > 1 ? "ies" : "y"}, not ${pca.n}.</p></div>` : ""}
      ${fam.length ? `<p><b>k-means families</b> (on the principal-component positions): each family trades almost the same P&amp;L, so pick by family, not by cell.</p>
        <table class="trades-table ml-t"><thead><tr><th>Family</th><th>Cells</th><th>Median fitness</th><th>Best</th><th>Corr inside</th><th>Representative</th><th></th></tr></thead><tbody>
        ${fam.map((f, i) => `<tr><td>${i + 1}</td><td>${f.n}</td><td>${f2(f.median_fitness, 3)}</td><td>${f2(f.best_fitness, 3)}</td><td>${f2(f.within_corr)}</td><td>${show(f.representative)}</td>
          <td><button class="btn-small" data-fam="${i}">Use</button></td></tr>`).join("")}</tbody></table>` : ""}
      ${reg ? `<p><b>Linear regression</b> of fitness on standardized parameters and their squares (R² ${f2(reg.r2)}, White t): ${reg.terms.map((t) =>
        `<span class="ml-chip ${Math.abs(t.t) >= 2 ? (t.b > 0 ? "pos" : "neg") : ""}">${esc(t.term)} ${t.b > 0 ? "+" : ""}${f2(t.b, 3)} (t ${f2(t.t, 1)})</span>`).join(" ")}
        <br><span class="text-muted">|t| ≥ 2 = the parameter really moves the result; a negative square term = an optimum inside the range, a positive one = the edge is at a border (extend the range).</span></p>` : ""}
      ${knn ? `<p><b>k-NN smoothing</b> (k = ${knn.k}, standardized parameter space): best smoothed cell <b>${show(knn.best_smoothed.params)}</b> averages ${f2(knn.best_smoothed.smoothed, 3)} with its neighbours;
        the raw best <b>${show(knn.best_raw.params)}</b> scores ${f2(knn.best_raw.raw, 3)} alone but ${f2(knn.best_raw.smoothed, 3)} smoothed. <button class="btn-small" id="btn-apply-knn">Use smoothed best</button></p>` : ""}
    </div>`;
  }
  const optHead = document.getElementById("opt-results-head");
  const optBody = document.getElementById("opt-results-tbody");
  const esc = (v) => String(v).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  // Stop / target grid: value lists from start..stop by step (step 0 or empty = start only)
  const stRange = (k) => {
    const g = (x) => parseFloat(document.getElementById(`st-${k}-${x}`).value);
    const [a, b, st] = [g("start"), g("stop"), g("step")];
    if (!(a >= 0)) return [];
    if (!(st > 0) || !(b >= a)) return [a];
    const out = [];
    for (let k2 = 0; a + k2 * st <= b + st * 1e-9 && out.length <= 40; k2++) out.push(+(a + k2 * st).toFixed(10));
    return out;
  };
  const BASIS_UNITS = { price: "% of entry price", capital: "% of initial capital", points: "price points",
    atr: "× ATR (Properties ATR period)" };
  let stEdited = false;
  const stBasis = document.getElementById("st-basis");
  stBasis.addEventListener("change", () => { stEdited = false; updateStCount(); });
  const ST_DEFAULTS = { points: [0, 50, 10, 0, 100, 20], price: [0, 5, 1, 0, 10, 2], capital: [0, 5, 1, 0, 10, 2],
    atr: [0, 4, 0.5, 0, 8, 1] };
  function updateStCount() {
    if (!stEdited) {  // sensible ranges for the chosen units until the user types their own
      const v = ST_DEFAULTS[stBasis.value] || ST_DEFAULTS.price;
      ["sl-start", "sl-stop", "sl-step", "tp-start", "tp-stop", "tp-step"].forEach((k, i) => (document.getElementById(`st-${k}`).value = v[i]));
    }
    const cells = stRange("sl").length * stRange("tp").length;
    const el = document.getElementById("st-count");
    el.textContent = `${cells} cells${cells > 400 ? " (limit 400: widen the steps)" : ""}`;
    el.className = cells > 400 ? "hint text-danger" : "hint";
    document.getElementById("st-units").textContent =
      `Same entries; every stop loss × take profit pair, in ${BASIS_UNITS[stBasis.value]}. 0 = off. Use writes the pair into the code as exits().`;
  }
  document.querySelectorAll("[id^=st-sl-], [id^=st-tp-]").forEach((el) => el.addEventListener("input", () => {
    stEdited = true;
    updateStCount();
  }));

  optMode.addEventListener("change", () => {
    document.querySelector(".wfo-only").style.display = ["walkforward", "wfm"].includes(optMode.value) ? "" : "none";
    document.querySelector(".wfo-win").style.display = optMode.value === "walkforward" ? "" : "none";
    document.querySelectorAll(".wfm-only").forEach((el) => (el.style.display = optMode.value === "wfm" ? "" : "none"));
    document.querySelectorAll(".stress-only").forEach((el) => (el.style.display = optMode.value === "stress" ? "" : "none"));
    document.querySelectorAll(".grid-only").forEach((el) => (el.style.display = optMode.value === "grid" ? "" : "none"));
    document.querySelectorAll(".sens-only").forEach((el) => (el.style.display = optMode.value === "sensitivity" ? "" : "none"));
    document.querySelectorAll(".st-only").forEach((el) => (el.style.display = optMode.value === "stoptarget" ? "" : "none"));
    document.querySelectorAll(".fa-only").forEach((el) => (el.style.display = ["signallab", "overlay"].includes(optMode.value) ? "" : "none"));
    document.getElementById("fa-hint").textContent = optMode.value === "signallab"
      ? "Scans short-horizon signals on the fine bars (streaks, last bar, close location, VWAP distance, volume spikes) over 1-10 bars ahead, with Newey-West t-stats and FDR over every test. Edge below the round-turn cost from Properties = informational: use it to time orders, not to trade it."
      : "Keeps the strategy's decisions and times each order on the fine bars: wait for N bars against the order (pullback) or a limit N ticks better, with a maximum wait and a chase cap. Needs signal-driven exits (no exits() / Properties stops). Ranked on in-sample, checked on the holdout.";
    document.querySelectorAll(".rb-only").forEach((el) => (el.style.display = optMode.value === "robustness" ? "" : "none"));
    document.querySelectorAll(".ma-only").forEach((el) => (el.style.display = optMode.value === "multiasset" ? "" : "none"));
    if (optMode.value === "multiasset") {
      const fit = document.getElementById("opt-fitness");
      if (fit.value === "net_profit") fit.value = "profit_factor";  // $ is not comparable across markets
      const files = [datasetSelect.value, ...compareList.filter((f) => f !== datasetSelect.value)];
      document.getElementById("ma-files").innerHTML = files.length > 1
        ? `Assets: ${files.map((f) => esc(f.split("/").pop())).join(", ")}`
        : `<span class="text-danger">Add at least one file with Compare (next to the data picker).</span>`;
    }
    document.querySelectorAll(".holdout-field").forEach((el) =>
      (el.style.display = ["grid", "stoptarget", "news"].includes(optMode.value) ? "" : "none"));
    updateStCount();
  });
  optMode.dispatchEvent(new Event("change"));
  const optFitness = document.getElementById("opt-fitness");
  const showCustom = () => document.querySelectorAll(".custom-only").forEach((el) =>
    (el.style.display = optFitness.value === "custom" ? "" : "none"));
  optFitness.addEventListener("change", showCustom);
  showCustom();
  const numList = (id) => document.getElementById(id).value.split(/[,\s]+/).map(Number).filter((x) => x > 0);

  async function loadOptParams(code = editor.getCode()) {
    const res = await fetch("/api/strategy/params", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ strategy_code: code }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(formatError(data.detail));
    const tbody = document.getElementById("opt-params-tbody");
    const names = Object.keys(data.parameters);
    if (!names.length) {
      tbody.innerHTML = `<tr><td colspan="4" class="text-muted">No keyword parameters with numeric defaults in generate_signals.</td></tr>`;
      return;
    }
    // Suggested sweep: about -50% .. +50% of the current value in 5 steps. Small integers (modes, flags)
    // stay fixed; widen or narrow any range by hand.
    const round = (x) => +x.toPrecision(4);
    tbody.innerHTML = names.map((name) => {
      const v = data.parameters[name];
      const isInt = (data.types || {})[name] ? data.types[name] === "int" : Number.isInteger(v);
      let start = v, stop = v, step = "";
      if (!(isInt && Math.abs(v) <= 2) && v !== 0) {
        step = isInt ? Math.max(1, Math.round(Math.abs(v) * 0.25)) : round(Math.abs(v) * 0.25);
        // keep the sweep on the default's side of zero: a period stays >= 1, a negative level (Williams %R -80) stays < 0
        start = v > 0 ? (isInt ? Math.max(1, v - 2 * step) : round(Math.max(step, v - 2 * step))) : (isInt ? v - 2 * step : round(v - 2 * step));
        stop = v > 0 ? (isInt ? v + 2 * step : round(v + 2 * step)) : (isInt ? Math.min(-1, v + 2 * step) : round(Math.min(-step, v + 2 * step)));
      }
      return `<tr data-param="${esc(name)}"><td title="${esc(name)}">${esc(name)}</td>
        <td><input type="number" step="any" data-k="start" value="${start}"></td>
        <td><input type="number" step="any" data-k="stop" value="${stop}"></td>
        <td><input type="number" step="any" data-k="step" value="${step}" placeholder="fixed"></td></tr>`;
    }).join("");
    updateComboCount();
  }

  function updateComboCount() {
    let total = 1;
    document.querySelectorAll("#opt-params-tbody tr[data-param]").forEach((row) => {
      const get = (k) => parseFloat(row.querySelector(`[data-k="${k}"]`).value);
      const step = get("step");
      if (step > 0 && get("stop") >= get("start")) total *= Math.floor((get("stop") - get("start")) / step + 1e-9) + 1;
    });
    const el = document.getElementById("opt-combo-count");
    el.textContent = `${total.toLocaleString()} combination${total === 1 ? "" : "s"}${total > 20000 ? " (limit 20,000: widen the steps)" : ""}`;
    el.className = total > 20000 ? "hint text-danger" : "hint";
  }
  document.getElementById("opt-params-tbody").addEventListener("input", updateComboCount);

  document.getElementById("btn-opt-load").addEventListener("click", () =>
    loadOptParams().catch((e) => showToast(e.message, true)));

  function readRanges() {
    const ranges = {};
    document.querySelectorAll("#opt-params-tbody tr[data-param]").forEach((row) => {
      const get = (k) => parseFloat(row.querySelector(`[data-k="${k}"]`).value);
      const step = get("step");
      if (!step || step <= 0) return;  // fixed parameter
      ranges[row.dataset.param] = { start: get("start"), stop: get("stop"), step };
    });
    return ranges;
  }

  function readCriteria() {
    const c = {};
    document.querySelectorAll("[data-crit]").forEach((el) => {
      c[el.dataset.crit] = el.value === "" ? null : parseFloat(el.value);
    });
    return c;
  }

  // Write chosen values back into the generate_signals(...) defaults in the editor
  function applyParamsToCode(params) {
    let code = editor.getCode();
    const header = code.match(/def\s+generate_signals\s*\([\s\S]*?\)\s*(->[^:]*)?:/);
    if (!header) return;
    let sig = header[0];
    for (const [name, value] of Object.entries(params)) {
      sig = sig.replace(new RegExp(`(\\b${name}\\s*=\\s*)[-+0-9.eE]+`), `$1${value}`);
    }
    if (sig === header[0]) {
      showToast("These are already the parameters in your code, so the backtest would not change.");
      return;
    }
    editor.setCode(code.replace(header[0], sig));
    showToast(`Applied ${fmtParams(params)}. Re-running the backtest.`);
    runBacktest();
  }

  function resetAnalysis() {
    analysisEpoch++;
    mcSummary.className = "result-box text-muted";
    mcSummary.textContent = "Pick a method and run.";
    optSummary.className = "result-box text-muted";
    optSummary.textContent = "Uses the data, timeframe, dates and Properties above.";
    optHead.innerHTML = optBody.innerHTML = "";
    document.getElementById("pf-summary").innerHTML = "";
    ["opt-3d", "opt-heat", "ma-heat"].forEach((id) => (document.getElementById(id).hidden = true));
    chartManager.clear("opt-chart-container");
    lastMc = null;
    if (window.Plotly) Plotly.purge(document.getElementById("mc-chart-container"));
    document.getElementById("mc-fit-plot").hidden = true;
    loadOptParams().catch(() => {});
  }

  async function runOptimization() {
    if (!editor || optBtn.disabled) return;
    optBtn.disabled = true;
    optBtn.textContent = "Optimizing...";
    optSummary.className = "result-box";
    optSummary.textContent = "Running every combination in parallel workers. Large ranges can take a minute.";
    const code = editor.getCode();  // ranges and the job must use the same code even if the editor changes meanwhile
    try {
      // Ranges must belong to the code in the editor; a table left from another strategy is rebuilt
      const paramsRes = await fetch("/api/strategy/params", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ strategy_code: code }),
      });
      const current = await paramsRes.json();
      if (!paramsRes.ok) throw new Error(formatError(current.detail));
      const tableNames = [...document.querySelectorAll("#opt-params-tbody tr[data-param]")].map((r) => r.dataset.param);
      if (tableNames.sort().join(",") !== Object.keys(current.parameters).sort().join(",")) {
        await loadOptParams(code);
        if (tableNames.length) showToast("Parameter table was from another strategy; reloaded from the current code.");
      }
      const ranges = readRanges();
      const mode = optMode.value;
      const res = await fetch(`/api/jobs/${mode}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: activeBody({
          strategy_code: code,
          ranges,
          fitness: document.getElementById("opt-fitness").value,
          custom_metric: document.getElementById("opt-custom").value.trim(),
          ...(mode === "wfm" ? { wfm_runs: numList("wfm-runs").map(Math.round), wfm_oos: numList("wfm-oos") } : {}),
          ...(mode === "stress" ? {
            sims: parseInt(document.getElementById("st-sims").value, 10) || 200,
            cost_max: parseFloat(document.getElementById("st-cost").value) || 1,
            jitter: (parseFloat(document.getElementById("st-jitter").value) || 0) / 100,
            skip_p: (parseFloat(document.getElementById("st-skip").value) || 0) / 100,
            n_random: parseInt(document.getElementById("st-nrandom").value, 10) || null,
            reps: parseInt(document.getElementById("st-reps").value, 10) || 300,
          } : {}),
          min_trades: parseInt(document.getElementById("opt-min-trades").value, 10) || 0,
          is_days: parseInt(document.getElementById("opt-is-days").value, 10) || 365,
          oos_days: parseInt(document.getElementById("opt-oos-days").value, 10) || 91,
          anchored: document.getElementById("opt-anchored").checked,
          criteria: readCriteria(),
          steps: Object.fromEntries(Object.entries(ranges).map(([k, r]) => [k, r.step])),
          n: parseInt(document.getElementById("opt-sens-n").value, 10) || 3,
          holdout_pct: parseFloat(document.getElementById("opt-holdout").value) || 0,
          max_evals: parseInt(document.getElementById("opt-max-evals").value, 10) || null,
          ...(mode === "stoptarget" ? { stop_basis: stBasis.value } : {}),
          fine_timeframe: document.getElementById("fa-tf").value,
          ...(mode === "robustness" ? { lockbox_start: document.getElementById("rb-lockbox").value || null } : {}),
          ...(mode === "multiasset" ? { filename: datasetSelect.value, files: compareList,
            plateau_frac: (parseFloat(document.getElementById("ma-frac").value) || 70) / 100 } : {}),
          stops: stRange("sl"),
          targets: stRange("tp"),
        }),
      });
      const submitted = await res.json();
      if (!res.ok) throw new Error(formatError(submitted.detail) || "Optimization failed");
      // Long sweeps run as a background job; poll instead of holding one HTTP request open
      let job;
      const epoch = analysisEpoch;
      for (;;) {
        await new Promise((r) => setTimeout(r, 1000));
        if (epoch !== analysisEpoch) { optSummary.textContent = "Strategy or data changed: the old optimization result was discarded."; return; }
        job = await (await fetch(`/api/jobs/${submitted.job_id}`)).json();
        if (job.status !== "running") break;
        optSummary.textContent = `Job ${job.job_id} running… ${job.elapsed_s}s (you can keep using other tabs)`;
      }
      if (job.status !== "done") throw new Error(job.error || job.detail || "The job was lost (server restarted?)");
      const data = job.result;
      if (epoch !== analysisEpoch) return;
      document.getElementById("opt-3d").hidden = true;
      document.getElementById("opt-heat").hidden = true;
      document.getElementById("ma-heat").hidden = true;
      optBody.closest("table").classList.remove("wfm-grid");
      if (mode === "stoptarget") renderStopTarget(data);
      else if (mode === "multiasset") renderMultiAsset(data);
      else if (mode === "robustness") renderRobustness(data);
      else if (mode === "wfm") renderWfm(data);
      else if (mode === "stress") renderStress(data);
      else if (mode === "signallab") renderSignalLab(data);
      else if (mode === "overlay") renderOverlay(data);
      else if (mode === "news") renderNews(data);
      else if (mode === "walkforward") renderWalkForward(data);
      else if (mode === "sensitivity") renderSensitivity(data);
      else renderGrid(data);
    } catch (err) {
      optSummary.textContent = `Error: ${err.message}`;
      showToast(err.message, true);
    } finally {
      optBtn.disabled = false;
      optBtn.textContent = "Run optimization";
    }
  }

  const fmtParams = (p) => Object.entries(p || {}).map(([k, v]) => `${k}=${v}`).join(", ");
  const cell = (v, d = 2) => (v === undefined || v === null ? "–" : typeof v === "number" ? v.toFixed(d) : v);

  function renderNews(d) {
    const money = (v) => (v === null || v === undefined ? "–" : formatCurrency(v));
    const pct = (v) => (v === null || v === undefined ? "–" : `${v.toFixed(1)}%`);
    const pf = (v) => (v === null || v === undefined ? "–" : v.toFixed(2));
    const cls = (v) => (v === null || v === undefined ? "" : v >= 0 ? "text-success" : "text-danger");
    const base = d.baseline;
    optSummary.innerHTML = `<div>${d.subsets} event-day combinations · ranked by ${esc(d.fitness)} on the first
      ${d.in_sample_bars} bars · checked on the last ${d.holdout_bars} bars${d.holdout_start ? ` (from ${esc(d.holdout_start)})` : ""}
      · ${(d.execution_time_ms / 1000).toFixed(1)} s</div>
      <p class="hint">Trading as-is ranks #${base.rank}. With ${d.subsets} combinations tried, the top in-sample row is
        partly luck: trust a choice only if its holdout also beats the baseline's holdout.</p>${overfitLine(d)}
      <h4>Trades by release day (full period, trading every day)</h4>
      <table class="trades-table"><thead><tr><th>Release day</th><th>Trades</th><th>Win %</th><th>Avg trade</th>
        <th>PF</th><th>Net profit</th></tr></thead><tbody>${d.attribution.map((a) => `<tr>
        <td>${esc(a.event.startsWith("(") ? a.event : eventLabel(a.event))}</td><td>${a.trades}</td><td>${pct(a.win_rate_pct)}</td>
        <td class="${cls(a.avg_trade)}">${money(a.avg_trade)}</td><td>${pf(a.profit_factor)}</td>
        <td class="${cls(a.net_profit)}">${money(a.net_profit)}</td></tr>`).join("")}</tbody></table>`;
    optHead.innerHTML = `<tr><th>#</th><th>Skip these release days</th><th>IS net</th><th>IS PF</th><th>IS trades</th>
      <th>Holdout net</th><th>Holdout PF</th><th>vs as-is (holdout)</th><th title="Deflated Sharpe over all subsets">DSR %</th><th></th></tr>`;
    const hb = base.holdout ? base.holdout.net_profit : null;
    optBody.innerHTML = d.results.map((r, k) => {
      const h = r.holdout || {};
      const delta = hb === null || h.net_profit === undefined ? null : h.net_profit - hb;
      return `<tr class="${r.skip.length ? "" : "row-best"}${r.qualified ? "" : " row-muted"}"><td>${r.rank}</td>
        <td>${r.skip.length ? r.skip.map((e) => esc(eventLabel(e))).join(", ") : "<b>(trade every day)</b>"}</td>
        <td class="${cls(r.metrics.net_profit)}">${money(r.metrics.net_profit)}</td><td>${pf(r.metrics.profit_factor)}</td>
        <td>${r.metrics.total_trades}</td><td class="${cls(h.net_profit)}">${money(h.net_profit)}</td><td>${pf(h.profit_factor)}</td>
        <td class="${cls(delta)}">${delta === null ? "–" : money(delta)}</td><td>${cell(r.dsr_pct, 1)}</td>
        <td><button class="btn btn-small" data-skip="${k}">Use</button></td></tr>`;
    }).join("");
    optBody.querySelectorAll("button[data-skip]").forEach((b) => b.addEventListener("click", () => {
      const skip = d.results[+b.dataset.skip].skip;
      setSkippedEventDays(skip);
      showToast(skip.length ? `Skipping ${skip.map(eventLabel).join(", ")} days. Re-running the backtest.` : "Trading every day again.");
      runBacktest();
    }));
    document.getElementById("opt-chart-container").style.display = "none";
  }

  // Overfitting summary shared by Grid, Stop / target and News (Bailey, Borwein, Lopez de Prado, Zhu)
  function overfitLine(d) {
    const p = d.pbo, e = d.effective_trials;
    if (!p && !e && !d.spa && !d.ras && !d.trials_registry) return "";
    const pboTxt = p ? `<b class="${p.pbo <= 0.05 ? "check-pass" : "check-fail"}">PBO ${(p.pbo * 100).toFixed(1)}%</b>
      (CSCV, ${p.blocks} blocks, ${p.splits.toLocaleString()} splits, ${p.trials} trials${p.trials < (e ? e.n_total : p.trials) ? " sampled" : ""}):
      how often the in-sample winner lands at or below the median out of sample. ${p.pbo <= 0.05 ? "Low." : "Above the customary 5%: the selection is likely overfit."}` : "";
    const effTxt = e ? ` Effective independent trials ≈ ${e.n_eff.toFixed(1)} of ${e.n_total} (avg. correlation ${e.rho.toFixed(2)}): with no edge at all, the best cell of this search would still show an annual Sharpe of about ${(e.sr0_ann ?? 0).toFixed(2)}, and the DSR measures against that.` : "";
    const s = d.spa;
    const spaTxt = s ? `<br><b class="${s.p_spa < 0.05 ? "check-pass" : "check-fail"}">SPA p = ${s.p_spa.toFixed(3)}</b>
      (Hansen; Reality Check p = ${s.p_rc.toFixed(3)}) against <b>${esc(s.benchmark)}</b>, over ${s.models} candidates and ${s.periods} days:
      ${s.p_spa < 0.05 ? "the best candidate beats the benchmark even after accounting for the whole search."
        : "after accounting for the whole search, no candidate reliably beats the benchmark."}` : "";
    const ra = d.ras;
    const rasTxt = ra ? `<br><b class="${ra.lower_bound_ann > 0 ? "check-pass" : "check-fail"}">RAS lower bound: Sharpe ≥ ${ra.lower_bound_ann.toFixed(2)}</b>
      (best ${ra.best_sharpe_ann.toFixed(2)}, ${ra.candidates} candidates, ${ra.periods} days, 95%; Paleologo): ${ra.lower_bound_ann > 0
        ? "the best candidate's edge stays positive after charging for the search and the sample size."
        : "not provably positive. RAS is strict on short samples: read it with DSR and SPA."}` : "";
    const r = d.trials_registry;
    const regTxt = r ? `<br>Trials on this strategy and data so far: <b>${r.total.toLocaleString()}</b>
      (${Object.entries(r.by_tool).map(([k, v]) => `${esc(k)} ${v.toLocaleString()}`).join(", ")})${
        r.best_dsr_pct_all_searches != null ? `; DSR of this run's best counting all of them: <b>${r.best_dsr_pct_all_searches.toFixed(1)}%</b>` : ""}.
      <a href="#" class="reset-trials">Reset count</a>` : "";
    return `<p class="hint">${pboTxt}${effTxt}${spaTxt}${rasTxt}${regTxt}</p>`;
  }

  // Every search on the same strategy + data adds to one trial count; reset it for a genuinely new idea
  optSummary.addEventListener("click", async (ev) => {
    if (!ev.target.classList.contains("reset-trials")) return;
    ev.preventDefault();
    await fetch("/api/optimize/trials/reset", { method: "POST", headers: { "Content-Type": "application/json" },
      body: activeBody({ strategy_code: editor.getCode() }) });
    ev.target.replaceWith(document.createTextNode("Count reset."));
  });

  function discoveryBlock(x) {
    if (!x) return "";
    const cv = x.cpcv;
    const top = x.stepm && x.stepm.top.length ? ` Top: ${x.stepm.top.slice(0, 3).map((r) => `${esc(fmtParams(r.params))} (t ${r.t})`).join("; ")}.` : "";
    return `<p><b>Which cells beat not trading</b> (${x.tested} cells × ${x.days} in-sample days, one-sided, Newey-West t, α = ${x.alpha}):
      raw ${x.raw_significant} · Holm ${x.holm_significant} · Benjamini-Hochberg ${x.bh_significant} · Benjamini-Yekutieli ${x.by_significant}
      · <b>Romano-Wolf StepM ${x.stepm ? x.stepm.survivors : "–"}</b>.${top}
      Best cell's adjusted p: Holm ${x.best_adjusted_p.holm}, BY ${x.best_adjusted_p.by}.</p>
      ${cv ? `<p><b>CPCV</b> (López de Prado 2018): ${cv.groups} groups, ${cv.k_test} held out, ${cv.splits} splits, purge ${cv.purge} d, embargo ${cv.embargo} d →
        ${cv.paths} out-of-sample paths of "pick the best training cell": annual Sharpe median ${cv.median_sharpe}, worst ${Math.min(...cv.path_sharpes).toFixed(2)},
        ${(cv.share_positive * 100).toFixed(0)}% of paths positive.</p>` : ""}`;
  }

  function renderGrid(d) {
    const best = d.best;
    // Only show the parameters that actually vary across the sweep
    const keys = Object.keys(d.results[0]?.params || {});
    const varied = keys.filter((k) => new Set(d.results.map((r) => r.params[k])).size > 1);
    const show = (p) => esc((varied.length ? varied : keys).map((k) => `${k}=${p[k]}`).join(", "));
    const holdout = d.holdout_bars > 0;
    optSummary.innerHTML = `<div>${d.combinations} combinations${d.grid_size && d.grid_size > d.combinations ? ` (random sample of ${d.grid_size})` : ""} · ${d.qualified} with at least ${d.min_trades} trades · ${(d.execution_time_ms / 1000).toFixed(1)} s · ranked by ${esc(d.fitness)}${d.errors ? ` · ${d.errors} failed` : ""}</div>
      <p class="text-muted">Ranked on ${d.in_sample_bars.toLocaleString()} bars from ${esc(d.in_sample_start.slice(0, 10))}.${holdout
        ? ` The last ${d.holdout_bars.toLocaleString()} bars (from ${esc(d.holdout_start.slice(0, 10))}) were never used for ranking: compare the two column groups.` : ""}</p>
      ${best ? `${optimizeVerdict(d, best, show)}<p>Best qualified: <b>${show(best.params)}</b> <button class="btn-small" id="btn-apply-best">Use these params</button></p>
        ${best.dsr_pct == null ? "" : `<p class="${best.dsr_pct >= 95 ? "check-pass" : "check-fail"}">Deflated Sharpe ${best.dsr_pct.toFixed(1)}%:
        probability its true Sharpe is above 0 after correcting for the ${d.combinations} combinations tried
        (Bailey &amp; López de Prado). ${best.dsr_pct >= 95 ? "Survives the multiple-testing haircut." : "Below 95%: the top row may be the luckiest of many tries."}</p>`}
        ${best.luck ? `<p>Sharpe net of search luck: <b class="${best.luck.sharpe_net_of_luck > 0 ? "check-pass" : "check-fail"}">${best.luck.sharpe_net_of_luck.toFixed(2)}</b>
          = ${best.luck.sharpe_daily.toFixed(2)} in-sample (daily) − ${best.luck.expected_best_of_noise.toFixed(2)} that the best of this many correlated cells shows with no edge.
          <span class="text-muted">A planning number for the next year, not a promise: in this app's 312-fold test the raw in-sample Sharpe overstated the following year by 0.55 on average and this one by −0.08; above an in-sample Sharpe of 1 it still overstated by about 0.3.</span></p>` : ""}
        ${d.robust ? `<p>Most stable: <b>${show(d.robust.params)}</b> (rank ${d.robust.rank}; its neighbours average ${d.robust.neighbour_mean} ${esc(d.fitness)})
          <button class="btn-small" id="btn-apply-robust">Use these params</button><br><span class="text-muted">The cell whose ±1-step neighbours score best on average:
          the middle of a plateau, not the top of a spike. In this app's own test (6 strategies × 4 futures, 312 walk-forward folds) it earned an out-of-sample Sharpe of 0.23
          against 0.19 for the best cell; the gap is inside the noise, so treat it as the safer default, not a proven gain.</span></p>` : ""}
        ${discoveryBlock(d.discovery)}
        ${d.min_backtest ? `<p class="${d.min_backtest.enough ? "" : "text-danger"}">Minimum backtest length (Bailey et al. 2014): with ${d.min_backtest.n_eff} effective tries,
          a true annual Sharpe of ${d.min_backtest.target_sharpe} only stands out from the best try's luck after ${d.min_backtest.years_needed} years of data; this in-sample has ${d.min_backtest.years_in_sample}.
          ${d.min_backtest.enough ? "" : "Shrink the grid or use more data."}</p>` : ""}
        ${d.spp ? `<p>SPP over all ${d.spp.cells} cells (Walton 2014): median net ${cell(d.spp.metrics.net_profit?.p50)}, 25th ${cell(d.spp.metrics.net_profit?.p25)}, 5th ${cell(d.spp.metrics.net_profit?.p5)};
          ${d.spp.profitable_pct}% of cells profitable. The median, not the best row, is the honest expectation for a setting picked from this grid.</p>` : ""}
        ${overfitLine(d)}
        ${structureBlock(d.structure, show)}`
        : `<p class="text-danger">No combination reached ${d.min_trades} in-sample trades. Lower the minimum or widen the data range.</p>`}`;
    if (best) document.getElementById("btn-apply-best").onclick = () => applyParamsToCode(best.params);
    if (best && d.robust) document.getElementById("btn-apply-robust").onclick = () => applyParamsToCode(d.robust.params);
    if (best && d.structure?.knn) document.getElementById("btn-apply-knn").onclick = () => applyParamsToCode(d.structure.knn.best_smoothed.params);
    optSummary.querySelectorAll("[data-fam]").forEach((b) => (b.onclick = () => applyParamsToCode(d.structure.families[+b.dataset.fam].representative)));
    const rs = d.fitness === "robust_sharpe";
    optHead.innerHTML = `<tr><th>#</th><th>Params</th><th>IS net</th><th>IS PF</th><th>IS trades</th>${holdout
      ? "<th>Holdout net</th><th>Holdout PF</th><th>Holdout trades</th>" : ""}<th>Max DD %</th><th title="Deflated Sharpe: P(true Sharpe > 0) after the number of combinations tried">DSR %</th>${rs ? '<th title="min(Sharpe at 2x costs, median Sharpe of the cell and its one-step neighbours)">Robust Sharpe</th><th>Sharpe 2× costs</th><th>Neighbour median</th>' : ""}<th></th></tr>`;
    optBody.innerHTML = d.results.slice(0, 150).map((r, i) => {
      const h = r.holdout || {};
      return `<tr class="${r.qualified ? "" : "row-muted"}">
      <td>${i + 1}</td><td>${show(r.params)}${r.qualified ? "" : ' <span class="tag">few trades</span>'}</td>
      <td class="${r.metrics.net_profit >= 0 ? "text-success" : "text-danger"}">${cell(r.metrics.net_profit)}</td>
      <td>${cell(r.metrics.profit_factor, 3)}</td><td>${r.metrics.total_trades}</td>${holdout ? `
      <td class="${(h.net_profit ?? 0) >= 0 ? "text-success" : "text-danger"}">${cell(h.net_profit)}</td>
      <td>${cell(h.profit_factor, 3)}</td><td>${h.total_trades ?? "–"}</td>` : ""}
      <td>${cell(r.metrics.max_drawdown_pct)}</td><td>${cell(r.dsr_pct, 1)}</td>${rs ? `<td><b>${cell(r.metrics.robust_sharpe, 2)}</b></td><td>${cell(r.metrics.sharpe_2x_costs, 2)}</td><td>${cell(r.metrics.neighbour_median_sharpe, 2)}</td>` : ""}
      <td><button class="btn-small" data-apply="${i}">Use</button></td></tr>`;
    }).join("");
    optBody.querySelectorAll("[data-apply]").forEach((b) =>
      b.addEventListener("click", () => applyParamsToCode(d.results[+b.dataset.apply].params)));
    document.getElementById("opt-chart-container").style.display = "none";
    render3D(d);
  }

  // ---------------------------------------------------------------- 3D optimization view
  // Every evaluated combination (in-sample), not only the ranked table. Plotly loads on first use.
  const O3_LABELS = { net_profit: "Net profit", sharpe_ratio: "Sharpe", profit_factor: "Profit factor",
    max_drawdown_pct: "Max DD %", total_trades: "Trades", win_rate_pct: "Win %" };
  const LOWER_IS_BETTER = new Set(["max_drawdown_pct"]);
  const o3 = Object.fromEntries(["x", "y", "z", "c", "mode", "q"].map((k) => [k, document.getElementById(`o3-${k}`)]));
  let o3Surface = null;

  function render3D(d) {
    const box = document.getElementById("opt-3d");
    const s = d.surface;
    o3Surface = s && s.rows.length ? s : null;
    box.hidden = !o3Surface;
    if (!o3Surface) return;
    const label = (k) => O3_LABELS[k] || k;
    const opts = [...s.params, ...s.metrics].map((k) => `<option value="${esc(k)}">${esc(label(k))}</option>`).join("");
    o3.x.innerHTML = o3.y.innerHTML = o3.z.innerHTML = opts;
    o3.c.innerHTML = s.metrics.map((k) => `<option value="${esc(k)}">${esc(label(k))}</option>`).join("");
    o3.x.value = s.params[0] || "sharpe_ratio";
    o3.y.value = s.params[1] || "sharpe_ratio";
    o3.z.value = "net_profit";
    o3.c.value = "sharpe_ratio";
    o3.mode.value = s.params.length >= 2 ? "surface" : "points";
    o3.q.checked = s.rows.filter((r) => r[r.length - 1]).length >= 4;  // too few qualified rows to draw a shape
    draw3D();
  }

  async function draw3D() {
    const s = o3Surface;
    if (!s) return;
    const plotEl = document.getElementById("opt-3d-plot");
    const note = document.getElementById("o3-note");
    try { await loadPlotly(); } catch (e) { note.textContent = e.message; return; }
    const cols = [...s.params, ...s.metrics];
    const at = (k) => cols.indexOf(k);
    const [xi, yi, zi, ci] = [o3.x.value, o3.y.value, o3.z.value, o3.c.value].map(at);
    const label = (k) => O3_LABELS[k] || k;
    const ok = (v) => v !== null && v !== undefined && Number.isFinite(v);
    const rows = s.rows.filter((r) => (!o3.q.checked || r[r.length - 1]) && ok(r[xi]) && ok(r[yi]) && ok(r[zi]));
    const p = palette();
    const hover = (r) => cols.map((k, j) => `${esc(label(k))}: ${typeof r[j] === "number" ? +r[j].toFixed(4) : r[j]}`).join("<br>");
    const isParam = (k) => s.params.includes(k);
    const surface = o3.mode.value === "surface" && isParam(o3.x.value) && isParam(o3.y.value) && xi !== yi;
    let trace, picked;
    if (surface) {
      // One cell per (X, Y): the best Z over every other swept parameter
      const xs = [...new Set(rows.map((r) => r[xi]))].sort((a, b) => a - b);
      const ys = [...new Set(rows.map((r) => r[yi]))].sort((a, b) => a - b);
      const better = LOWER_IS_BETTER.has(o3.z.value) ? (a, b) => a < b : (a, b) => a > b;
      picked = ys.map(() => xs.map(() => null));
      rows.forEach((r) => {
        const cell = picked[ys.indexOf(r[yi])];
        const k = xs.indexOf(r[xi]);
        if (!cell[k] || better(r[zi], cell[k][zi])) cell[k] = r;
      });
      trace = { type: "surface", x: xs, y: ys, z: picked.map((row) => row.map((r) => (r ? r[zi] : null))),
        surfacecolor: picked.map((row) => row.map((r) => (r && ok(r[ci]) ? r[ci] : null))),
        text: picked.map((row) => row.map((r) => (r ? hover(r) : ""))), hoverinfo: "text",
        colorscale: "RdBu", reversescale: true, colorbar: { title: { text: label(o3.c.value) }, thickness: 12 },
        contours: { z: { show: true, usecolormap: true, project: { z: true } } } };
      const others = s.params.length - 2;
      note.textContent = `${rows.length} combination${rows.length === 1 ? "" : "s"}. Each cell shows the best ${label(o3.z.value)}` +
        (others > 0 ? ` over the other ${others} swept parameter${others > 1 ? "s" : ""}` : "") +
        `; colour = ${label(o3.c.value)}. A broad plateau is robust; a lone spike is usually overfit. Click a point to use it.`;
    } else {
      picked = rows;
      trace = { type: "scatter3d", mode: "markers", x: rows.map((r) => r[xi]), y: rows.map((r) => r[yi]),
        z: rows.map((r) => r[zi]), text: rows.map(hover), hoverinfo: "text",
        marker: { size: 3.5, color: rows.map((r) => r[ci]), colorscale: "RdBu", reversescale: true, opacity: 0.9,
          colorbar: { title: { text: label(o3.c.value) }, thickness: 12 } } };
      note.textContent = `${rows.length} combination${rows.length === 1 ? "" : "s"}, colour = ${label(o3.c.value)}. Click a point to use it.`;
    }
    const axis = (k) => ({ title: { text: label(k) }, color: p.text2, gridcolor: p.border, zerolinecolor: p.border,
      backgroundcolor: p.bg, showbackground: true });
    const layout = { paper_bgcolor: p.bg, font: { color: p.text2, size: 11, family: "Geist, ui-sans-serif, system-ui" }, margin: { l: 0, r: 0, t: 10, b: 0 },
      scene: { xaxis: axis(o3.x.value), yaxis: axis(o3.y.value), zaxis: axis(o3.z.value) } };
    await Plotly.react(plotEl, [trace], layout, { displaylogo: false, responsive: true });
    plotEl.removeAllListeners?.("plotly_click");
    plotEl.on("plotly_click", (ev) => {
      const pt = ev.points[0];
      const r = surface ? picked.flat().find((x) => x && x[xi] === pt.x && x[yi] === pt.y) : picked[pt.pointNumber];
      if (!r) return;
      const params = Object.fromEntries(s.params.map((k) => [k, r[at(k)]]));
      note.innerHTML = `Selected <b>${esc(fmtParams(params))}</b> · ${esc(label("net_profit"))} ${cell(r[at("net_profit")])}
        · Sharpe ${cell(r[at("sharpe_ratio")], 3)} <button class="btn-small" id="o3-apply">Use these params</button>`;
      document.getElementById("o3-apply").onclick = () => applyParamsToCode(params);
    });
  }
  Object.values(o3).forEach((el) => el.addEventListener("change", draw3D));

  // ---------------------------------------------------------------- stop / target heatmap
  let lastSt = null;
  function renderStopTarget(d) {
    lastSt = d;
    const units = BASIS_UNITS[d.basis] || d.basis;
    const holdout = d.holdout_bars > 0;
    optSummary.innerHTML = `<div>${d.cells.length} stop × target pairs (${units}) · ${(d.execution_time_ms / 1000).toFixed(1)} s</div>
      <p class="text-muted">In-sample: first ${d.in_sample_bars.toLocaleString()} bars.${holdout
        ? ` Holdout: last ${d.holdout_bars.toLocaleString()} bars from ${esc(d.holdout_start.slice(0, 10))}, never used to pick a cell.` : ""}
        Pick a cell inside a broad good area, and check it on the holdout view.</p>${overfitLine(d)}`;
    optHead.innerHTML = `<tr><th>Stop</th><th>Target</th><th>IS net</th><th>IS PF</th><th>IS trades</th>${holdout
      ? "<th>Holdout net</th><th>Holdout PF</th>" : ""}<th>IS max DD %</th><th title="Deflated Sharpe over all cells">DSR %</th><th></th></tr>`;
    const ranked = [...d.cells].filter((c) => c.metrics).sort((a, b) => b.metrics.net_profit - a.metrics.net_profit);
    optBody.innerHTML = ranked.slice(0, 50).map((c, i) => `<tr><td>${c.stop || "off"}</td><td>${c.target || "off"}</td>
      <td class="${c.metrics.net_profit >= 0 ? "text-success" : "text-danger"}">${cell(c.metrics.net_profit)}</td>
      <td>${cell(c.metrics.profit_factor, 3)}</td><td>${c.metrics.total_trades}</td>${holdout ? `
      <td class="${(c.holdout?.net_profit ?? 0) >= 0 ? "text-success" : "text-danger"}">${cell(c.holdout?.net_profit)}</td>
      <td>${cell(c.holdout?.profit_factor, 3)}</td>` : ""}<td>${cell(c.metrics.max_drawdown_pct)}</td><td>${cell(c.dsr_pct, 1)}</td>
      <td><button class="btn-small" data-st="${i}">Use</button></td></tr>`).join("");
    optBody.querySelectorAll("[data-st]").forEach((b) => b.addEventListener("click", () => applyStopTarget(ranked[+b.dataset.st])));
    document.getElementById("opt-chart-container").style.display = "none";
    document.getElementById("opt-heat").hidden = false;
    drawHeat();
  }

  // Write a stop/target pair into the strategy code as exits(stop=, target=[, basis=]).
  const exitsArgs = (stop, target, basis) => {
    const levels = [stop ? `stop=${stop}` : "", target ? `target=${target}` : ""].filter(Boolean);
    return levels.length ? [...levels, ...(basis && basis !== "points" ? [`basis="${basis}"`] : [])].join(", ") : "";
  };
  function writeExitsToCode(code, stop, target, basis = "points") {
    const header = code.match(/def\s+generate_signals\s*\([\s\S]*?\)\s*(->[^:]*)?:[^\n]*\n/);
    if (!header) return null;
    const args = exitsArgs(stop, target, basis);
    const existing = /^([ \t]+)exits\([^\n]*\)[ \t]*(#[^\n]*)?\n?/m;
    if (existing.test(code)) {  // replace the strategy's current exits() line, or drop it when both are off
      return code.replace(existing, (m, ind) => (args ? `${ind}exits(${args})\n` : ""));
    }
    if (!args) return code;
    const start = header.index + header[0].length;
    const rest = code.slice(start);
    const indent = (rest.match(/^([ \t]+)\S/m) || [null, "    "])[1];
    const doc = rest.match(/^[ \t]+[rRuU]?("""|''')[\s\S]*?\1[^\n]*\n/);  // keep the docstring first
    const at = start + (doc ? doc[0].length : 0);
    return code.slice(0, at) + `${indent}exits(${args})  # from Stop / target grid\n` + code.slice(at);
  }

  function applyStopTarget(c) {
    const next = writeExitsToCode(editor.getCode(), c.stop, c.target, lastSt.basis);
    if (next === null) return showToast("Could not find def generate_signals(...) in the code.", true);
    editor.setCode(next);
    // exits() now carries the levels; zero the Properties ones so nothing is applied twice
    propsForm.elements.stop_loss_pct.value = 0;
    propsForm.elements.take_profit_pct.value = 0;
    try { localStorage.setItem(PROPS_KEY, JSON.stringify(readProperties())); } catch (e) { /* storage unavailable */ }
    const args = exitsArgs(c.stop, c.target, lastSt.basis);
    showToast(args ? `Code: exits(${args}). Re-running the backtest.` : "Code: exits() removed (no stop, no target). Re-running.");
    runBacktest();
  }

  async function drawHeat() {
    const d = lastSt;
    if (!d) return;
    const note = document.getElementById("st-note");
    try { await loadPlotly(); } catch (e) { note.textContent = e.message; return; }
    const [group, key] = document.getElementById("st-metric").value.split(".");
    const at = (sl, tp) => d.cells.find((c) => c.stop === sl && c.target === tp);
    const val = (c) => (c && c[group] ? c[group][key] : null);
    const z = d.stops.map((sl) => d.targets.map((tp) => val(at(sl, tp))));
    const p = palette();
    const lowGood = key === "max_drawdown_pct";
    const name = (v) => (v ? v : "off");
    const trace = { type: "heatmap", x: d.targets.map(name), y: d.stops.map(name), z, colorscale: "RdBu",
      reversescale: lowGood, zmid: ["net_profit"].includes(key) ? 0 : undefined, xgap: 1, ygap: 1,
      text: z.map((row) => row.map((v) => (v === null ? "–" : (+v).toFixed(key === "total_trades" ? 0 : 2)))),
      texttemplate: d.cells.length <= 120 ? "%{text}" : "", hovertemplate: "stop %{y} · target %{x}<br>%{text}<extra></extra>",
      colorbar: { thickness: 12 } };
    const axis = (t) => ({ title: { text: t }, type: "category", color: p.text2, gridcolor: p.border });
    const layout = { paper_bgcolor: p.bg, plot_bgcolor: p.bg, font: { color: p.text2, size: 11, family: "Geist, ui-sans-serif, system-ui" },
      margin: { l: 60, r: 10, t: 10, b: 50 }, xaxis: axis("Take profit"), yaxis: axis("Stop loss") };
    await Plotly.react(document.getElementById("opt-heat-plot"), [trace], layout, { displaylogo: false, responsive: true });
    const plotEl = document.getElementById("opt-heat-plot");
    plotEl.removeAllListeners?.("plotly_click");
    plotEl.on("plotly_click", (ev) => {
      const pt = ev.points[0];
      const c = at(d.stops[d.stops.map(name).indexOf(pt.y)], d.targets[d.targets.map(name).indexOf(pt.x)]);
      if (!c || !c.metrics) return;
      note.innerHTML = `Stop ${name(c.stop)} · target ${name(c.target)} · IS net ${cell(c.metrics.net_profit)}${
        c.holdout ? ` · holdout net ${cell(c.holdout.net_profit)}` : ""} <button class="btn-small" id="st-apply">Use in Properties</button>`;
      document.getElementById("st-apply").onclick = () => applyStopTarget(c);
    });
    note.textContent = `Rows = stop loss, columns = take profit (${BASIS_UNITS[d.basis]}). Click a cell to use it.`;
  }
  document.getElementById("st-metric").addEventListener("change", drawHeat);

  // ---------------------------------------------------------------- fast alphas: signal lab and execution overlay
  function renderSignalLab(d) {
    const cls = { monetizable: "text-success", informational: "", noise: "text-muted" };
    const n = (c) => d.rows.filter((r) => r.class === c).length;
    optSummary.innerHTML = `<div>${d.tests} tests on ${d.bars.toLocaleString()} ${esc(d.timeframe)} bars (${d.days.toLocaleString()} sessions) · ${(d.execution_time_ms / 1000).toFixed(1)} s</div>
      <p>Round-turn cost from Properties: <b>${d.cost_ticks} ticks</b>. Monetizable ${n("monetizable")}, informational ${n("informational")}, noise ${n("noise")} (FDR q &lt; ${d.alpha}).</p>
      <p class="hint">Mean = average move in ticks h bars after the signal, in the signal's direction (negative = it reverses).
        Informational signals predict but earn less than they cost: use them in Execution overlay.</p>`;
    optHead.innerHTML = "<tr><th>Signal</th><th>Bars ahead</th><th>Per day</th><th>Mean (ticks)</th><th>Hit %</th><th>t (NW)</th><th>q (FDR)</th><th>Type</th><th>Class</th></tr>";
    const rows = [...d.rows].sort((a, b) => (a.class === "noise") - (b.class === "noise") || Math.abs(b.t) - Math.abs(a.t));
    optBody.innerHTML = rows.map((r) => `<tr><td>${esc(r.signal)}</td><td>${r.horizon}</td><td>${r.per_day}</td><td>${cell(r.mean_ticks, 3)}</td>
      <td>${cell(r.hit_pct, 1)}</td><td>${cell(r.t, 2)}</td><td>${r.q < 0.0001 ? "<0.0001" : cell(r.q, 4)}</td><td>${r.direction}</td>
      <td class="${cls[r.class]}">${r.class}</td></tr>`).join("");
    document.getElementById("opt-chart-container").style.display = "none";
  }

  function renderOverlay(d) {
    const b = d.base;
    const cfgTxt = (c) => (c.mode === "pullback" ? `wait ${c.n} bar${c.n > 1 ? "s" : ""} against` : `limit ${c.offset} tick${c.offset > 1 ? "s" : ""} better`)
      + `, max ${c.max_wait}, chase ${c.chase || "off"}, ${c.apply}`;
    const top = d.results[0], h = top && top.holdout;
    const holds = h && h.net_diff > 0 && h.daily_diff_ci95[0] > 0;
    optSummary.innerHTML = `<div>${d.results.length} overlay settings · base on ${esc(d.timeframe)}, orders timed on ${esc(d.fine_timeframe)} · ${(d.execution_time_ms / 1000).toFixed(1)} s</div>
      <p>Base execution (in-sample): net ${cell(b.net_profit)}, PF ${cell(b.profit_factor, 3)}, ${b.total_trades} trades.</p>
      ${h ? `<div class="verdict ${holds ? "check-pass" : "check-fail"}">Best in-sample setting on the holdout: net ${h.net_diff >= 0 ? "+" : ""}${cell(h.net_diff)} vs base
        (95% CI of the daily difference ${cell(h.daily_diff_ci95[0], 2)} … ${cell(h.daily_diff_ci95[1], 2)}): ${holds ? "the improvement holds out of sample." : "not a reliable improvement out of sample."}</div>` : ""}
      ${d.pbo ? `<p class="hint">PBO over the ${d.results.length} settings: ${(d.pbo.pbo * 100).toFixed(1)}%. Trials on this strategy and data: ${d.trials_registry.total.toLocaleString()}.</p>` : ""}
      <p class="hint">Improvement = ticks better than the base fill per order (missed orders excluded and counted). The CI comes from a bootstrap of daily P&amp;L differences, so it charges missed and late fills too.</p>`;
    optHead.innerHTML = `<tr><th>Setting</th><th>IS net vs base</th><th>IS daily CI95</th><th>Ticks better / order</th><th>Improved %</th><th>Missed</th><th>Avg wait</th><th>Holdout net vs base</th><th>Holdout CI95</th></tr>`;
    optBody.innerHTML = d.results.slice(0, 40).map((r) => {
      const ho = r.holdout;
      const sign = (v) => `class="${v >= 0 ? "text-success" : "text-danger"}"`;
      return `<tr><td>${esc(cfgTxt(r.cfg))}</td><td ${sign(r.net_diff)}>${cell(r.net_diff)}</td><td>${cell(r.daily_diff_ci95[0], 2)} … ${cell(r.daily_diff_ci95[1], 2)}</td>
        <td>${cell(r.improve_ticks_mean, 2)}</td><td>${cell(r.improved_pct, 1)}</td><td>${r.missed}/${r.decisions}</td><td>${cell(r.wait_mean, 1)}</td>
        <td ${ho ? sign(ho.net_diff) : ""}>${ho ? cell(ho.net_diff) : "–"}</td><td>${ho ? `${cell(ho.daily_diff_ci95[0], 2)} … ${cell(ho.daily_diff_ci95[1], 2)}` : "–"}</td></tr>`;
    }).join("");
    document.getElementById("opt-chart-container").style.display = "none";
  }

  // ---------------------------------------------------------------- walk-forward matrix
  function renderWfm(d) {
    const byKey = Object.fromEntries(d.cells.map((c) => [`${c.runs}|${c.oos_pct}`, c]));
    const rec = d.recommended;
    optSummary.innerHTML = `<div>${d.cells.length} walk-forwards × ${d.combinations} combinations · ${(d.execution_time_ms / 1000).toFixed(1)} s</div>
      <div class="verdict ${d.passed ? "check-pass" : "check-fail"}">${d.passed ? "Robust" : "Not robust"}: best 3 × 3 block has
        ${d.best_block_passes} / 9 passing cells (need 7), ${d.passed_cells_pct}% of all cells pass (need 50%).</div>
      ${rec ? `<p>Re-optimize with <b>${rec.runs} runs, ${rec.oos_pct}% OOS</b>: the centre of that block, not the single best cell (picking the best cell overfits the walk-forward settings).</p>` : ""}
      <p class="hint">Cells overlap in time and are strongly correlated; the matrix adds ${d.cells.length} selections to the trials registry.</p>`;
    optHead.innerHTML = `<tr><th>Runs \\ OOS %</th>${d.oos_list.map((p) => `<th>${p}%</th>`).join("")}</tr>`;
    optBody.innerHTML = d.runs_list.map((r, i) => `<tr><th>${r}</th>${d.oos_list.map((p, j) => {
      const c = byKey[`${r}|${p}`] || {};
      const centre = d.centre && d.centre[0] === i && d.centre[1] === j;
      const tip = esc(c.passed ? `IS ${c.is_days} d / OOS ${c.oos_days} d, ${c.windows} windows` : `fails: ${(c.failed_checks || []).join("; ")}`);
      return `<td class="${c.passed ? "pass" : ""}${centre ? " centre" : ""}" title="${tip}">${c.passed ? "✓" : "✗"} ${cell(c.oos_net_profit)}<br>
        <span class="text-muted">WFE ${cell(c.wfe_pct, 0)}%</span></td>`;
    }).join("")}</tr>`).join("");
    document.getElementById("opt-chart-container").style.display = "none";
    optBody.closest("table").classList.add("wfm-grid");
  }

  // ---------------------------------------------------------------- stress test
  function renderStress(d) {
    const mc = d.execution_mc, br = d.best_of_random, tr = d.trade_removal, fc = d.fill_coverage, fo = d.forecast;
    const pc = (o) => (o == null ? "–" : `${cell(o.p5)} / ${cell(o.p50)} / ${cell(o.p95)}`);
    optSummary.innerHTML = `<div>${(d.execution_time_ms / 1000).toFixed(1)} s · current parameters</div>
      <div class="verdict ${mc.pass ? "check-pass" : "check-fail"}">Execution / parameter Monte Carlo: ${mc.pass ? "PASS" : "FAIL"}
        — 5th percentile net ${cell(mc.net_profit.p5)} vs original ${cell(mc.original.net_profit)} (need ≥ half),
        95th percentile drawdown ${cell(mc.max_drawdown_pct.p95)}% vs ${cell(mc.original.max_drawdown_pct)}% (need ≤ 1.5×).</div>
      <p class="hint">${mc.sims} runs: commission and slippage × U(1, ${mc.cost_max}), ${mc.nudged.length ? `${esc(mc.nudged.join(", "))} × U(1 ± ${(mc.jitter * 100).toFixed(0)}%) (the parameters with a step in the table)` : "no parameter nudged"},
        each closed trade dropped with probability ${(mc.skip_p * 100).toFixed(0)}%. Net and drawdown on closed-trade equity. ${mc.profitable_pct}% of runs profitable.</p>
      ${br ? `<div class="verdict ${br.p_value < 0.05 ? "check-pass" : "check-fail"}">Best of ${br.n_strategies} random strateg${br.n_strategies > 1 ? "ies" : "y"}:
        p = ${br.p_value} (this ${cell(br.actual_net)} vs best-of-N median ${cell(br.best_of_n_median)}, 95th ${cell(br.best_of_n_p95)}; one random rival: p = ${br.p_single})</div>
        <p class="hint">${br.runs} random rivals run through the engine: same trade count, sides, holding times, exits() levels and costs, only the entry times move.
        The real result is the best of N configurations tried, so it has to beat the best of N rivals: p = 1 − (1 − p₁)^N.
        ${br.tail === "normal" ? `Fewer than 10 rivals reached this result, so p₁ comes from the Normal fit of the ${br.runs} rival nets (a sum of many trades) instead of the sparse empirical tail.`
          : `With ${br.runs} runs the smallest p this can show is ${br.min_p_possible}${br.min_p_possible >= 0.05 ? ": add runs to test at 5%" : ""}.`}</p>` : ""}
      ${d.edge_evidence && d.edge_evidence.p_combined != null ? `<div class="verdict ${d.edge_evidence.p_combined < 0.05 ? "check-pass" : "check-fail"}">Edge beyond luck: combined p = ${d.edge_evidence.p_combined.toPrecision(3)}</div>
        <p class="hint">Harmonic mean (Wilson 2019, valid for dependent tests) of the best-of-N p above and the Deflated Sharpe
        ${d.edge_evidence.dsr_pct == null ? "(not enough days)" : `${d.edge_evidence.dsr_pct}% (annual Sharpe ${d.edge_evidence.sharpe_ann} vs ${d.edge_evidence.sr0_ann} that the best of ${d.edge_evidence.n_trials} no-edge tries would show)`}.</p>` : ""}
      ${fo ? `<div class="verdict">Next ${fo.horizon_days} trade days live: median ${cell(fo.pnl.p50)}, 5th–95th ${cell(fo.pnl.p5)} … ${cell(fo.pnl.p95)},
        ${fo.prob_loss_pct}% chance of a loss; max drawdown median ${cell(fo.max_dd.p50)}, 95th ${cell(fo.max_dd.p95)}.</div>
        <p class="hint">Daily P&amp;L resampled in blocks (stationary bootstrap, mean block ${fo.block} days) with its average cut to
        ${(fo.edge_factor * 100).toFixed(0)}% — the share the Sharpe keeps after the trials haircut (${cell(fo.backtest_sharpe)} → ${cell(fo.haircut_sharpe)}).
        ${fo.sharpe_lo != null ? `Annual Sharpe with the days' autocorrelation (Lo 2002): ${cell(fo.sharpe_lo)} (η = ${cell(fo.eta)} vs √days, ${fo.sharpe_lo < fo.backtest_sharpe ? "the plain figure overstates it" : "the plain figure understates it or matches"}).` : ""}
        <b>Tripwires</b> (table below): stop and re-test if live cumulative P&amp;L falls under the 1% line at a checkpoint, or the drawdown passes ${cell(fo.dd_tripwire_99)}
        (99%); under the 5% line is a warning.
        ${fo.break ? `Edge stability (OLS-CUSUM on daily P&amp;L): p = ${fo.break.p_value.toPrecision(3)}${fo.break.p_value < 0.05
          ? `, <b class="text-danger">the average changed</b> around day ${fo.break.break_index} of ${fo.break.n} (${cell(fo.break.mean_before)} → ${cell(fo.break.mean_after)} a day).` : ", no change in the average detected."}` : ""}
        ${fo.penance ? `Closed form (Bailey &amp; López de Prado 2014, i.i.d.): 95% drawdown ${cell(fo.penance.max_dd)} after ~${cell(fo.penance.days_to_max_dd, 0)} days, ~${cell(fo.penance.max_tuw_days, 0)} days under water — recovery takes three times as long as the fall.` : "No positive edge left after the haircut: no finite drawdown bound."}</p>` : ""}
      ${tr ? `<p><b>Top winners</b>: the single best trade is ${cell(tr.top_trade_share_pct, 1)}% of the net profit;
        ${tr.survives_top5pct == null ? "too few trades for the 5% cut" : tr.survives_top5pct ? "still profitable without the top 5%" : "<span class=\"text-danger\">loses money without the top 5%</span>"}.
        Trend systems legitimately live on a few winners: read this as a warning, not a verdict.</p>` : ""}
      ${fc && fc.protective_exits ? `<p><b>Fill coverage</b>: ${fc.protective_exits} stop/target exits — ${fc.intrabar} from finer bars, ${fc.gap} gaps,
        ${fc.ohlc_clear} with one level in range, <span class="${fc.ohlc_ambiguous ? "text-danger" : ""}">${fc.ohlc_ambiguous} guessed</span> (${cell(fc.resolved_pct, 1)}% resolved).
        Net ${cell(fc.ambiguous_pnl_low)} … ${cell(fc.ambiguous_pnl_high)} if every guessed bar went the other way.</p>` : ""}`;
    optHead.innerHTML = "<tr><th>Scenario</th><th>Net profit</th><th>Profit factor</th><th>Max DD</th><th>Trades</th><th>t-stat</th></tr>";
    const rows = [];
    rows.push(`<tr class="section"><td colspan="6">Monte Carlo (p5 / p50 / p95)</td></tr>
      <tr><td>All runs</td><td>${pc(mc.net_profit)}</td><td>${pc(mc.profit_factor)}</td><td>${pc(mc.max_drawdown_pct)} %</td><td></td><td></td></tr>`);
    rows.push(...mc.confidence.map((c) => `<tr><td>${c.confidence}% confidence</td><td>≥ ${cell(c.net_profit)}</td><td></td><td>≤ ${cell(c.max_drawdown_pct)} %</td><td></td><td></td></tr>`));
    if (tr) {
      rows.push(`<tr class="section"><td colspan="6">Without the biggest winners (ranked by return on equity)</td></tr>`);
      rows.push([{ removed: "all trades", ...tr.base }, ...tr.rows].map((r) => `<tr><td>${esc(r.removed)}</td>
        <td class="${r.net_profit >= 0 ? "text-success" : "text-danger"}">${cell(r.net_profit)}</td><td>${cell(r.profit_factor, 2)}</td>
        <td>${cell(r.max_drawdown)}</td><td>${r.trades}</td><td>${cell(r.t_stat, 2)}</td></tr>`).join(""));
    }
    if (fo && fo.post_break) {
      const pb = fo.post_break;
      rows.push(`<tr class="section"><td colspan="6">Forecast from the ${pb.history_days} days after the break (the recent regime)</td></tr>
        <tr><td>Next ${pb.horizon_days} days</td><td>${cell(pb.pnl.p5)} / ${cell(pb.pnl.p50)} / ${cell(pb.pnl.p95)}</td><td></td><td>${cell(pb.max_dd.p95)}</td><td></td><td>${pb.prob_loss_pct}% loss</td></tr>`);
    }
    if (fo) {
      rows.push(`<tr class="section"><td colspan="6">Live tripwires: cumulative P&amp;L at each checkpoint (1% / 5% / median)</td></tr>`);
      rows.push(...fo.tripwires.map((t) => `<tr><td>day ${t.day}</td><td><span class="text-danger">${cell(t.p1)}</span> / <span class="text-warning">${cell(t.p5)}</span> / ${cell(t.p50)}</td><td></td><td></td><td></td><td></td></tr>`));
    }
    optBody.innerHTML = rows.join("");
    document.getElementById("opt-chart-container").style.display = "none";
  }

  // ---------------------------------------------------------------- robustness scorecard
  function renderRobustness(d) {
    const r = d.research, lb = d.lockbox;
    optSummary.innerHTML = `<div>${(d.execution_time_ms / 1000).toFixed(1)} s · research ${esc(r.start.slice(0, 10))} → ${esc(r.end.slice(0, 10))}
        (${r.bars.toLocaleString()} bars)${lb ? ` · lockbox ${esc(lb.start.slice(0, 10))} → ${esc(lb.end.slice(0, 10))}` : ""}</div>
      <div class="verdict ${d.verdict === "PASS" ? "check-pass" : d.verdict === "WEAK" ? "text-warning" : "check-fail"}">${d.verdict === "PASS"
        ? `PASS: every scored check holds${d.checks.some((c) => c.pass === null) ? " (some not scored, see below)" : ""}.`
        : d.verdict === "WEAK" ? `WEAK: ${d.soft_failures} soft check${d.soft_failures > 1 ? "s" : ""} failed. Usable, but trade it smaller and keep watching it.`
        : `FAIL: ${d.checks.some((c) => c.hard && c.pass === false) ? "a required check failed" : `${d.soft_failures} soft checks failed`}.`}</div>
      ${lb && lb.opened > 1 ? `<p class="text-danger">This lockbox has been opened ${lb.opened} times for this strategy. After the first look it is no longer unseen data: treat its result as in-sample.</p>` : ""}
      ${d.lookahead ? `<p class="text-danger">${esc(d.lookahead)}</p>` : ""}
      <p class="hint">Required checks: any failure = FAIL. Soft checks: 1–2 failures = WEAK, 3 or more = FAIL. Info rows are shown, not scored (parts of a combined check, or warnings that depend on the strategy type). Thresholds are fixed in advance. Grid-level overfitting (DSR, PBO, SPA, RAS, plateau) comes from Grid and Multi-asset.</p>`;
    optHead.innerHTML = "<tr><th>Check</th><th>Type</th><th>Result</th><th>Detail</th></tr>";
    optBody.innerHTML = d.checks.map((c) => `<tr${c.info ? ' class="text-muted"' : ""}><td>${esc(c.name)}</td><td>${c.hard ? "required" : c.info ? "info" : "soft"}</td>
      <td class="${c.pass === null ? "text-muted" : c.pass ? "text-success" : "text-danger"}">${c.pass === null ? "n/a" : c.pass ? "pass" : "fail"}</td><td>${esc(c.detail)}</td></tr>`).join("");
    document.getElementById("opt-chart-container").style.display = "none";
  }

  // ---------------------------------------------------------------- multi-asset plateau
  let lastMa = null;
  function renderMultiAsset(d) {
    lastMa = d;
    const fit = d.fitness.replace(/_/g, " ");
    const p = d.plateau;
    const rec = d.recommended;
    const sym = (a) => esc(a.instrument || a.file.split("/").pop());
    optSummary.innerHTML = `<div>${d.combinations} combinations × ${d.assets.length} assets · ${esc(d.start)} → ${esc(d.end)} · ${esc(d.timeframe)} · ${(d.execution_time_ms / 1000).toFixed(1)} s</div>
      <div class="verdict ${p.found ? "check-pass" : "check-fail"}">${p.found
        ? `Plateau: ${p.size} cells (${p.size_pct}% of the grid). Most robust cell: worst-asset ${fit} ${cell(p.centre_score, 3)}, its neighbours ≥ ${cell(p.centre_neighbour_min, 3)} (peak ${cell(p.best, 3)}).`
        : `No plateau: ${esc(p.reason)}.`}</div>
      ${p.on_edge ? `<p class="text-danger">The recommended cell is on the edge of the grid: widen that range to see where the plateau ends.</p>` : ""}
      <p class="hint">SPP (median ${fit} of the worst asset over the whole grid): <b>${cell(d.spp_worst_median, 3)}</b>. That, not the best cell, is the realistic expectation.</p>
      ${rec ? `<p>Recommended: <b>${esc(fmtParams(Object.fromEntries(d.params.map((k) => [k, rec.params[k]]))))}</b>
        <button class="btn-small" id="ma-use">Use</button></p>` : ""}${overfitLine(d)}`;
    if (rec) document.getElementById("ma-use").onclick = () =>
      applyParamsToCode(Object.fromEntries(d.params.map((k) => [k, rec.params[k]])));
    optHead.innerHTML = `<tr><th>Asset</th><th>Bars</th><th>Default ${fit}</th><th>Default trades</th><th>Default net</th>
      <th>SPP median</th><th>% cells profitable</th><th>Best cell</th>${rec ? `<th>Recommended ${fit}</th><th>Recommended net</th>` : ""}</tr>`;
    optBody.innerHTML = d.assets.map((a, i) => {
      const df = a.default || {};
      const r = rec ? rec.per_asset[i] || {} : null;
      return `<tr><td>${sym(a)}</td><td>${a.bars.toLocaleString()}</td><td>${cell(df[d.fitness], 3)}</td><td>${df.total_trades ?? "–"}</td>
        <td class="${(df.net_profit ?? 0) >= 0 ? "text-success" : "text-danger"}">${cell(df.net_profit)}</td>
        <td>${cell(a.spp_median, 3)}</td><td>${cell(a.spp_profitable_pct, 1)}</td><td>${cell(a.best, 3)}</td>${r ? `
        <td>${cell(r[d.fitness], 3)}</td><td class="${(r.net_profit ?? 0) >= 0 ? "text-success" : "text-danger"}">${cell(r.net_profit)}</td>` : ""}</tr>`;
    }).join("");
    document.getElementById("opt-chart-container").style.display = "none";
    const opts = (el, items, sel) => { el.innerHTML = items.map((t, i) => `<option value="${i}">${esc(t)}</option>`).join(""); el.value = sel; };
    const params = d.params.length ? d.params : ["(no swept parameter)"];
    opts(document.getElementById("ma-x"), params, 0);
    opts(document.getElementById("ma-y"), params, Math.min(1, params.length - 1));
    opts(document.getElementById("ma-z"), ["Worst asset", "Median asset", ...d.assets.map((a) => a.instrument || a.file.split("/").pop())], 0);
    document.getElementById("ma-heat").hidden = !d.params.length;
    if (d.params.length) drawMaHeat();
  }

  async function drawMaHeat() {
    const d = lastMa;
    if (!d) return;
    const note = document.getElementById("ma-note");
    try { await loadPlotly(); } catch (e) { note.textContent = e.message; return; }
    const xi = +document.getElementById("ma-x").value, yi = +document.getElementById("ma-y").value;
    const zi = d.params.length + +document.getElementById("ma-z").value;
    const fixed = d.recommended ? d.recommended.params : Object.fromEntries(d.params.map((k, i) => [k, d.axes[i][0]]));
    // other swept parameters are held at the recommended cell (or their first value)
    const rows = d.grid.filter((r) => d.params.every((k, i) => i === xi || i === yi || r[i] === fixed[k]));
    const xs = d.axes[xi], ys = xi === yi ? [null] : d.axes[yi];
    const z = ys.map((y) => xs.map((x) => {
      const r = rows.find((q) => q[xi] === x && (y === null || q[yi] === y));
      return r ? r[zi] : null;
    }));
    const p = palette();
    const mid = d.fitness === "profit_factor" ? 1 : 0;
    const trace = { type: "heatmap", x: xs.map(String), y: ys.map((v) => (v === null ? "" : String(v))), z, colorscale: "RdBu", zmid: mid,
      xgap: 1, ygap: 1, text: z.map((row) => row.map((v) => (v === null ? "–" : (+v).toFixed(2)))),
      texttemplate: xs.length * ys.length <= 150 ? "%{text}" : "", hovertemplate: `${esc(d.params[xi])} %{x} · ${esc(d.params[yi])} %{y}<br>%{text}<extra></extra>`,
      colorbar: { thickness: 12 } };
    const axis = (t) => ({ title: { text: t }, type: "category", color: p.text2, gridcolor: p.border });
    const shapes = [];
    if (d.recommended) {
      const rx = xs.indexOf(d.recommended.params[d.params[xi]]), ry = xi === yi ? 0 : ys.indexOf(d.recommended.params[d.params[yi]]);
      if (rx >= 0 && ry >= 0) shapes.push({ type: "rect", x0: rx - 0.5, x1: rx + 0.5, y0: ry - 0.5, y1: ry + 0.5,
        line: { color: p.text, width: 2 } });
    }
    const layout = { paper_bgcolor: p.bg, plot_bgcolor: p.bg, font: { color: p.text2, size: 11, family: "Geist, ui-sans-serif, system-ui" },
      margin: { l: 60, r: 10, t: 10, b: 50 }, xaxis: axis(d.params[xi]), yaxis: axis(xi === yi ? "" : d.params[yi]), shapes };
    await Plotly.react(document.getElementById("ma-heat-plot"), [trace], layout, { displaylogo: false, responsive: true });
    const others = d.params.filter((k, i) => i !== xi && i !== yi);
    note.textContent = `${d.fitness.replace(/_/g, " ")} per cell; empty = fewer than ${d.min_trades} trades. Outlined = recommended.${
      others.length ? ` Held at: ${fmtParams(Object.fromEntries(others.map((k) => [k, fixed[k]])))}.` : ""}`;
  }
  ["ma-x", "ma-y", "ma-z"].forEach((id) => document.getElementById(id).addEventListener("change", drawMaHeat));

  function renderSensitivity(d) {
    const nb = d.neighborhood;
    const plateau = nb ? nb.profitable_neighbors_pct : null;
    const exec = d.execution;
    const base = exec[0].net_profit;
    optSummary.innerHTML = `<div>${(d.execution_time_ms / 1000).toFixed(1)} s · steps come from the Step column (start/stop ignored)</div>
      ${nb ? `<div class="verdict ${plateau >= 80 && nb.neighbors_p25_net > 0 ? "check-pass" : "check-fail"}">${plateau}% of neighbouring parameter values are profitable
        : ${plateau >= 80 && nb.neighbors_p25_net > 0 ? "a plateau, not a spike" : "the result depends on the exact values (overfit risk)"}</div>
        <p class="hint">Neighbours' median net ${cell(nb.neighbors_median_net)}, lower quartile ${cell(nb.neighbors_p25_net)}, current ${cell(nb.current_net)}.
        A plateau needs the median and lower quartile above 0 and the current value not far above the median.
        The 80% line is this app's rule of thumb, not a published standard. One parameter is moved at a time, so
        interactions between parameters are not tested (Grid covers them).</p>${overfitLine(nb)}` : ""}
      <table><tr><td><b>Execution scenario</b></td><td>Net profit</td><td>vs baseline</td><td>PF</td><td>Trades</td><td>Max DD %</td></tr>${exec.map((r) =>
        `<tr><td>${esc(r.scenario)}</td><td class="${r.net_profit >= 0 ? "text-success" : "text-danger"}">${cell(r.net_profit)}</td>
         <td>${base ? `${cell((r.net_profit - base) / Math.abs(base) * 100, 1)}%` : "–"}</td><td>${cell(r.profit_factor, 3)}</td>
         <td>${r.total_trades}</td><td>${cell(r.max_drawdown_pct)}</td></tr>`).join("")}</table>`;
    optHead.innerHTML = `<tr><th>Parameter</th><th>Value</th><th>Net profit</th><th>PF</th><th>Sharpe</th><th>Trades</th><th>Max DD %</th></tr>`;
    optBody.innerHTML = nb ? Object.entries(nb.parameters).flatMap(([name, rows]) => rows.map((r) => `<tr${r.is_current ? ' class="current-row"' : ""}>
      <td>${esc(name)}</td><td>${r.value}${r.is_current ? " (current)" : ""}</td>
      <td class="${(r.net_profit ?? 0) >= 0 ? "text-success" : "text-danger"}">${cell(r.net_profit)}</td><td>${cell(r.profit_factor, 3)}</td>
      <td>${cell(r.sharpe_ratio, 3)}</td><td>${r.total_trades ?? "–"}</td><td>${cell(r.max_drawdown_pct)}</td></tr>`)).join("")
      : `<tr><td colspan="7" class="empty-cell">Set a Step for at least one parameter to test its neighbourhood.</td></tr>`;
    document.getElementById("opt-chart-container").style.display = "none";
  }

  function renderWalkForward(d) {
    const checks = (d.checks || []).map((c) => `<tr><td class="${c.pass ? "check-pass" : "check-fail"}">${c.pass ? "✔" : "✘"}</td>
      <td>${esc(c.name)} ${c.threshold}</td><td>${c.actual}</td></tr>`).join("");
    const stability = Object.entries(d.parameter_stability || {}).map(([k, counts]) =>
      `<div>${esc(k)}: ${Object.entries(counts).map(([v, n]) => `${esc(v)}×${n}`).join(" · ")}</div>`).join("");
    const last = [...(d.runs || [])].reverse().find((r) => r.params);
    optSummary.innerHTML = `
      <div class="verdict ${d.passed ? "check-pass" : "check-fail"}">${d.passed
        ? "ROBUST: every criterion passed"
        : "NOT ROBUST: do not trade these parameters live"}</div>
      <div>${d.completed_runs ?? 0} OOS runs (${d.skipped_runs ?? 0} skipped) · ${d.combinations} combinations · ${(d.execution_time_ms / 1000).toFixed(1)} s</div>
      <div>Stitched OOS: ${cell(d.oos_net_profit)} (${cell(d.oos_return_pct)}%) · WFE ${cell(d.wfe_pct)}%</div>
      ${d.oos_sharpe_trend ? `<p class="hint">OOS Sharpe trend: ${d.oos_sharpe_trend.slope_per_window} per window (t = ${d.oos_sharpe_trend.t ?? "–"}, ${d.oos_sharpe_trend.windows} windows). Below about −2 points to a fading edge; few windows detect little.</p>` : ""}
      ${d.message ? `<p class="text-warning">${esc(d.message)}</p>` : ""}
      <table>${checks}</table>
      ${stability ? `<p class="text-muted">Parameter picks per run:</p>${stability}` : ""}
      ${last ? `<p>Latest window pick: <b>${esc(fmtParams(last.params))}</b> <button class="btn-small" id="btn-apply-latest">Use these params</button></p>` : ""}
      ${overfitLine(d)}`;
    if (last) document.getElementById("btn-apply-latest").onclick = () => applyParamsToCode(last.params);

    optHead.innerHTML = `<tr><th>Run</th><th>In-sample</th><th>OOS until</th><th>Chosen params</th>
      <th>IS PF</th><th>IS net</th><th>OOS net</th><th>OOS PF</th><th>OOS trades</th><th>OOS DD %</th></tr>`;
    optBody.innerHTML = (d.runs || []).map((r) => `<tr>
      <td>${r.run}</td><td>${r.is_start} → ${r.is_end}</td><td>${r.oos_end}</td>
      <td>${r.params ? esc(fmtParams(r.params)) : "<span class='text-muted'>no valid IS result</span>"}</td>
      <td>${cell(r.is?.profit_factor, 3)}</td><td>${cell(r.is?.net_profit)}</td>
      <td class="${(r.oos?.net_profit ?? 0) >= 0 ? "text-success" : "text-danger"}">${cell(r.oos?.net_profit)}</td>
      <td>${cell(r.oos?.profit_factor, 3)}</td><td>${r.oos?.total_trades ?? "–"}</td><td>${cell(r.oos?.max_drawdown_pct)}</td></tr>`).join("");
    const chartEl = document.getElementById("opt-chart-container");
    chartEl.style.display = "";
    chartManager.renderLine("opt-chart-container", [{ points: d.oos_equity || [], color: inkColor(), title: "OOS" }]);
  }

  optBtn.addEventListener("click", runOptimization);

  // ---------------------------------------------------------------- Bar replay
  // Rebuilds the chart as of bar k: candles, trade markers and equity after k stay hidden.
  const rp = Object.fromEntries(["start", "back", "play", "next", "speed", "seek", "pos", "exit"]
    .map((k) => [k, document.getElementById(`rp-${k}`)]));
  let replayIdx = null;
  let replayTimer = null;

  function showReplay(k) {
    const n = lastResult.candles.length;
    replayIdx = Math.max(0, Math.min(k, n - 1));
    chartManager.renderData(replayView(lastResult, replayIdx), { fit: false });
    rp.seek.value = replayIdx;
    rp.pos.textContent = `bar ${replayIdx + 1}/${n} · ${new Date(lastResult.candles[replayIdx].time * 1000).toISOString().slice(0, 16).replace("T", " ")}`;  // chart clock: New York for futures, UTC for crypto
    if (replayIdx === n - 1) pauseReplay();
  }

  function pauseReplay() {
    clearInterval(replayTimer);
    replayTimer = null;
    rp.play.textContent = "▶";
  }

  function stopReplay() {
    pauseReplay();
    replayIdx = null;
    [rp.back, rp.play, rp.next, rp.seek, rp.exit].forEach((el) => (el.disabled = true));
    rp.pos.textContent = "";
  }

  rp.start.addEventListener("click", () => {
    if (!lastResult) return;
    [rp.back, rp.play, rp.next, rp.seek, rp.exit].forEach((el) => (el.disabled = false));
    rp.seek.max = lastResult.candles.length - 1;
    showReplay(0);
    chartManager.priceChart.timeScale().fitContent();
  });
  rp.back.addEventListener("click", () => showReplay(replayIdx - 1));
  rp.next.addEventListener("click", () => showReplay(replayIdx + 1));
  rp.seek.addEventListener("input", () => showReplay(parseInt(rp.seek.value, 10)));
  rp.play.addEventListener("click", () => {
    if (replayTimer) return pauseReplay();
    rp.play.textContent = "⏸";
    replayTimer = setInterval(() => showReplay(replayIdx + 1), parseInt(rp.speed.value, 10));
  });
  rp.speed.addEventListener("change", () => {
    if (replayTimer) { pauseReplay(); rp.play.click(); }
  });
  rp.exit.addEventListener("click", () => {
    stopReplay();
    chartManager.renderData(lastResult);
  });
  document.addEventListener("keydown", (e) => {
    if (replayIdx === null || e.target.closest("input, textarea, select, .monaco-editor")) return;
    if (e.key === "ArrowRight") { e.preventDefault(); showReplay(replayIdx + 1); }
    if (e.key === "ArrowLeft") { e.preventDefault(); showReplay(replayIdx - 1); }
    if (e.key === " ") { e.preventDefault(); rp.play.click(); }
  });

  // ---------------------------------------------------------------- Run history & comparison
  const runsBody = document.getElementById("runs-tbody");
  const compareBtn = document.getElementById("btn-runs-compare");

  // Sortable columns: click a header to sort high -> low, click again for low -> high
  let runsData = [];
  let runsSort = { key: null, desc: true };
  const SORTABLE = { created_at: "Created", net_profit: "Net profit", profit_factor: "PF", total_trades: "Trades",
                     max_drawdown_pct: "Max DD %" };

  async function loadRuns() {
    runsData = (await (await fetch("/api/runs")).json()).runs;
    renderRuns();
  }

  function renderRuns() {
    const keep = new Set(picked());
    const th = (key) => {
      const arrow = runsSort.key === key ? (runsSort.desc ? " ↓" : " ↑") : "";
      return `<th class="sortable" data-sort="${key}" title="Sort">${SORTABLE[key]}${arrow}</th>`;
    };
    document.getElementById("runs-head").innerHTML = `<tr><th><input type="checkbox" id="run-pick-all" title="Select all"></th><th>Run</th>
      <th>Label</th>${th("created_at")}<th>Data</th><th>TF</th><th>Dates</th>${th("net_profit")}${th("profit_factor")}
      ${th("total_trades")}${th("max_drawdown_pct")}<th>⚠</th></tr>`;
    const runs = [...runsData];
    if (runsSort.key) {
      const k = runsSort.key, dir = runsSort.desc ? -1 : 1;
      // missing values (e.g. PF with no losing trade) always go last
      runs.sort((x, y) => (x[k] == null) - (y[k] == null) || (x[k] < y[k] ? -dir : x[k] > y[k] ? dir : 0));
    }
    runsBody.innerHTML = runs.length ? runs.map((r) => `<tr>
      <td><input type="checkbox" class="run-pick" value="${esc(r.run_id)}"${keep.has(r.run_id) ? " checked" : ""}></td><td><code>${esc(r.run_id)}</code></td>
      <td>${esc(r.label)}</td><td>${esc(r.created_at)}</td><td>${esc(r.dataset)}</td><td>${esc(r.timeframe)}</td>
      <td>${esc(r.start_date || "start")} → ${esc(r.end_date || "end")}</td>
      <td class="${(r.net_profit ?? 0) >= 0 ? "text-success" : "text-danger"}">${cell(r.net_profit)}</td>
      <td>${cell(r.profit_factor, 3)}</td><td>${r.total_trades ?? "–"}</td><td>${cell(r.max_drawdown_pct)}</td>
      <td>${r.warnings ? `<span class="text-warning">${r.warnings}</span>` : ""}</td></tr>`).join("")
      : `<tr><td colspan="12" class="empty-cell">No runs yet. Every backtest is recorded here.</td></tr>`;
    updateCompareBtn();
  }

  document.getElementById("runs-head").addEventListener("click", (e) => {
    const key = e.target.closest("th.sortable")?.dataset.sort;
    if (!key) return;
    runsSort = { key, desc: runsSort.key === key ? !runsSort.desc : true };
    renderRuns();
  });

  function picked() {
    return [...document.querySelectorAll(".run-pick:checked")].map((el) => el.value);
  }

  const deleteRunsBtn = document.getElementById("btn-runs-delete");
  const combineBtn = document.getElementById("btn-runs-combine");
  combineBtn.addEventListener("click", () => {
    document.getElementById("pf-capital").value = "";  // start from the first run's capital
    const ids = picked();
    document.querySelector('[data-tab="tab-portfolio"]').click();  // visible first, so the chart has a size
    combineRuns(ids).catch((e) => showToast(e.message, true));
  });
  function updateCompareBtn() {
    const n = picked().length;
    compareBtn.disabled = n !== 2;
    combineBtn.disabled = n < 2;
    deleteRunsBtn.disabled = n === 0;
    deleteRunsBtn.innerHTML = `<i class="ph ph-trash"></i>Delete selected${n ? ` (${n})` : ""}`;
  }

  runsBody.addEventListener("change", updateCompareBtn);
  document.getElementById("runs-head").addEventListener("change", (e) => {
    if (e.target.id !== "run-pick-all") return;
    document.querySelectorAll(".run-pick").forEach((el) => (el.checked = e.target.checked));
    updateCompareBtn();
  });
  deleteRunsBtn.addEventListener("click", async () => {
    const ids = picked();
    if (!ids.length || !confirm(`Delete ${ids.length} selected run${ids.length === 1 ? "" : "s"}? This cannot be undone.`)) return;
    const res = await fetch("/api/runs/delete", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ run_ids: ids }),
    });
    const data = await res.json();
    if (!res.ok) return showToast(formatError(data.detail) || "Delete failed", true);
    showToast(`Deleted ${data.deleted} run${data.deleted === 1 ? "" : "s"}`);
    loadRuns().catch((e) => showToast(e.message, true));
  });
  document.getElementById("btn-runs-refresh").addEventListener("click", () => loadRuns().catch((e) => showToast(e.message, true)));
  document.querySelector('[data-tab="tab-runs"]').addEventListener("click", () => loadRuns().catch((e) => showToast(e.message, true)));

  compareBtn.addEventListener("click", async () => {
    const [b, a] = picked();  // list is newest first: older run = A
    const res = await fetch(`/api/runs/compare?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`);
    const d = await res.json();
    if (!res.ok) return showToast(formatError(d.detail), true);
    const fmt = (v) => (v === null || v === undefined ? "–" : typeof v === "object" ? JSON.stringify(v) : String(v));
    const better = { max_drawdown: -1, max_drawdown_pct: -1, commission_paid: -1 };
    const deltaCls = (m) => (m.delta === null || m.delta === 0 ? "" : (m.delta * (better[m.metric] || 1) > 0 ? "text-success" : "text-danger"));
    const dist = (x) => (x ? `p5 ${x.p5} · p50 ${x.p50} · p95 ${x.p95} · top-5 winners ${x.top5_share_pct}% of gross profit` : "–");
    const el = document.getElementById("compare-summary");
    el.hidden = false;
    el.innerHTML = `
      <div class="verdict ${d.controlled ? "check-pass" : "check-fail"}">${esc(d.verdict)}</div>
      <div>A = <b>${esc(d.a.label)}</b> (${esc(d.a.run_id)}) · B = <b>${esc(d.b.label)}</b> (${esc(d.b.run_id)})</div>
      ${d.changes.length ? `<table><tr><td><b>Changed input</b></td><td>A</td><td>B</td></tr>${d.changes.map((c) =>
        `<tr><td>${esc(c.group)} · ${esc(c.field)}</td><td>${esc(fmt(c.a))}</td><td>${esc(fmt(c.b))}</td></tr>`).join("")}</table>` : ""}
      <table><tr><td><b>Metric</b></td><td>A</td><td>B</td><td>B − A</td></tr>${d.metrics.map((m) =>
        `<tr><td>${esc(m.metric)}</td><td>${esc(fmt(m.a))}</td><td>${esc(fmt(m.b))}</td><td class="${deltaCls(m)}">${esc(fmt(m.delta))}</td></tr>`).join("")}</table>
      ${d.sharpe_test ? `<p class="${d.sharpe_test.p_boot < 0.05 ? "check-pass" : ""}"><b>Sharpe difference</b> (Ledoit &amp; Wolf 2008, ${d.sharpe_test.common_days} shared days):
        daily Sharpe A ${d.sharpe_test.sharpe_1.toFixed(4)}, B ${d.sharpe_test.sharpe_2.toFixed(4)};
        p = ${d.sharpe_test.p_boot.toPrecision(3)} (studentized block bootstrap, block ${d.sharpe_test.block}), HAC p = ${d.sharpe_test.p_hac.toPrecision(3)}.
        ${d.sharpe_test.p_boot < 0.05 ? "The Sharpe ratios differ beyond chance." : "The difference is within what chance produces on these days."}</p>` : ""}
      ${d.upgrade ? `<div class="mc-mean"><b>Nâng cấp B thay A?</b> ${d.upgrade.pass ? '<span class="check-pass">ĐẠT</span>' : '<span class="check-fail">CHƯA ĐẠT</span>'}
        (${d.upgrade.common_days} ngày chung, B thắng ${d.upgrade.win_day_pct ?? "–"}% số ngày khác nhau)
        <ul>${d.upgrade.criteria.map((c) => `<li class="${c.pass ? "check-pass" : "check-fail"}">${esc(c.name)}: ${esc(c.detail)}</li>`).join("")}</ul>
        <p class="text-muted">Khi chạy song song thật: nếu B tụt sau A quá ${d.upgrade.excess_mdd_pct.toFixed(2)} điểm % (mức tệ nhất trong backtest) thì dừng so sánh. Ý nghĩa: B chỉ đáng thay A khi lợi thế dương, đều và B tự có lãi.</p></div>` : ""}
      <p>Trade P&L A: ${dist(d.a.trade_pnl)}</p>
      <p>Trade P&L B: ${dist(d.b.trade_pnl)}</p>`;
    el.scrollIntoView({ behavior: "smooth", block: "start" });
    const chartEl = document.getElementById("compare-chart-container");
    chartEl.hidden = false;
    chartManager.renderLine("compare-chart-container", [
      { points: d.a.equity, color: "#8a8e98", title: "A" },
      { points: d.b.equity, color: inkColor(), title: "B" },
    ]);
  });

  // ---------------------------------------------------------------- one-file report of what is on screen
  document.getElementById("btn-report").addEventListener("click", async () => {
    if (!lastResult) return showToast("Run a backtest first.", true);
    // Results-only PDF built by the backend: no strategy code, parameters, hash or run id is sent
    const run = lastResult.run || {}, data = run.data || {};
    const label = document.getElementById("input-label").value || "Strategy backtest";
    const payload = {
      label,
      dataset: { instrument: String(data.filename || "").split(/[\\/]/).pop(), timeframe: data.timeframe || "",
                 start: data.start_date || "start", end: data.end_date || "end", bars: lastResult.total_bars },
      metrics: lastResult.metrics, verdict: window.lastVerdict || lastResult.verdict, analytics: lastResult.analytics,
      confidence: lastResult.confidence, montecarlo: window.lastMC || null,
      theme: document.documentElement.dataset.theme === "dark" ? "dark" : "light",
    };
    try {
      showToast("Building PDF report...");
      const r = await fetch("/api/report/pdf", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
      if (!r.ok) throw new Error(await r.text());
      const a = document.createElement("a");
      a.href = URL.createObjectURL(await r.blob());
      a.download = `report-${label.replace(/[^\w.-]+/g, "_").slice(0, 60)}.pdf`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    } catch (e) { showToast(`Report failed: ${e.message}`, true); }
  });


  // How far the Sharpe can be trusted, and whether the edge is fading (daily returns)
  function renderConfidence(c) {
    const box = document.getElementById("confidence-box");
    if (!c) { box.innerHTML = ""; return; }
    const ci = (x) => (x ? `${x[0].toFixed(2)} … ${x[1].toFixed(2)}` : "–");
    const t = c.trend;
    const trendTxt = !t ? "Needs at least one year of data."
      : t.declining ? `<span class="text-danger">Falling: ${t.slope_per_year.toFixed(2)} Sharpe a year (t = ${t.t}).</span>`
      : `No decline detected (t = ${t.t}). This data could only detect a fall of about ${t.detectable_slope_per_year.toFixed(2)} Sharpe a year or more, so a slower fade is still possible.`;
    const trl = c.min_track_record_years;
    box.innerHTML = `<h4>Confidence in this result</h4>
      <table class="trades-table summary-table"><tbody>
        <tr><td>Daily Sharpe (no risk-free rate)</td><td>${c.sharpe.toFixed(2)}</td><td class="text-muted">${c.years} years of sessions</td></tr>
        <tr><td>True Sharpe, 95% range</td><td>${ci(c.sharpe_ci95)}</td><td class="text-muted">Stationary bootstrap. A range including 0 means no proof of an edge.</td></tr>
        <tr><td>Minimum track record</td><td class="${c.enough_data === false ? "text-danger" : ""}">${trl === null ? "–" : `${trl} years`}</td>
          <td class="text-muted">${trl === null ? "No positive Sharpe to test." : `For 95% confidence that Sharpe is above 0 (Bailey &amp; López de Prado). ${c.enough_data ? "Enough data." : "Not enough data yet."}`}</td></tr>
        <tr><td>Sharpe after haircut</td><td>${c.haircut_sharpe === null ? "–" : c.haircut_sharpe.toFixed(2)}</td>
          <td class="text-muted">Corrected for ${c.n_trials} effective trials (${c.total_trials.toLocaleString()} run) on this strategy and data; Bonferroni, Harvey &amp; Liu.</td></tr>
        <tr><td>Edge trend</td><td>${t ? `${t.sharpe_first_half.toFixed(2)} → ${t.sharpe_second_half.toFixed(2)}` : "–"}</td><td class="text-muted">First half → second half. ${trendTxt}</td></tr>
      </tbody></table>${t && t.years.length ? `<table class="trades-table summary-table"><thead><tr><th>Year</th><th>Sharpe</th><th>95% range</th></tr></thead><tbody>${
        t.years.map((y) => `<tr><td>${y.year}</td><td class="${y.sharpe >= 0 ? "text-success" : "text-danger"}">${y.sharpe.toFixed(2)}</td><td>${ci(y.ci95)}</td></tr>`).join("")}</tbody></table>` : ""}`;
  }

  // In-sample vs out-of-sample: the same run, split at a date chosen before looking at the results
  function renderOos(o) {
    const box = document.getElementById("oos-box");
    if (!o) { box.innerHTML = ""; return; }
    const money = (v) => (v === null || v === undefined ? "–" : formatCurrency(v));
    const cls = (v) => (v === null || v === undefined ? "" : v >= 0 ? "text-success" : "text-danger");
    const rows = [["Period", (x) => `${x.from.slice(0, 10)} → ${x.to.slice(0, 10)}`], ["Bars", (x) => x.bars.toLocaleString()],
      ["Net profit", (x) => `<span class="${cls(x.net_profit)}">${money(x.net_profit)}</span>`],
      ["Return %", (x) => (x.return_pct ?? "–")], ["Max drawdown", (x) => money(x.max_drawdown)],
      ["Trades (entered)", (x) => x.total_trades], ["Win %", (x) => (x.win_rate_pct ?? "–")],
      ["Profit factor", (x) => (x.profit_factor ?? "–")], ["Avg trade", (x) => money(x.avg_trade)]];
    const decay = o.is.avg_trade && o.oos.avg_trade !== null && o.oos.avg_trade !== undefined
      ? (o.oos.avg_trade / o.is.avg_trade) * 100 : null;
    box.innerHTML = `<h4>In-sample vs out-of-sample (last ${o.oos_pct}% from ${esc(o.split_at.slice(0, 16))})</h4>
      <table class="trades-table summary-table"><thead><tr><th></th><th>In-sample</th><th>Out-of-sample</th></tr></thead>
      <tbody>${rows.map(([k, f]) => `<tr><td>${k}</td><td>${f(o.is)}</td><td>${f(o.oos)}</td></tr>`).join("")}</tbody></table>
      ${decay === null ? "" : `<p class="hint">OOS average trade is ${decay.toFixed(0)}% of in-sample.
        ${decay >= 50 ? "Holds up reasonably." : "Large decay: the in-sample result is likely partly fitted."}
        Only meaningful if the strategy was not tuned on the OOS period.</p>`}`;
  }

  // BRAIN-style pre-acceptance checklist and per-year table (Summary tab)
  function renderChecks(checks, yearly) {
    const count = (st) => checks.filter((c) => c.status === st).length;
    const fmt = (v) => (v === null || v === undefined ? "" : typeof v === "boolean" ? (v ? "yes" : "no") : v);
    document.getElementById("checks-box").innerHTML = checks.length ? `
      <div class="checks-head"><b>Checks</b>
        <span class="tag pass">${count("PASS")} PASS</span><span class="tag fail">${count("FAIL")} FAIL</span>
        ${count("PENDING") ? `<span class="tag pending">${count("PENDING")} PENDING</span>` : ""}</div>
      <table class="trades-table checks-table"><tbody>${checks.map((c) => `<tr>
        <td><span class="tag ${c.status.toLowerCase()}">${c.status}</span></td><td>${esc(c.label)}</td>
        <td>${esc(fmt(c.value))}</td><td class="text-muted">${esc(c.rule)}</td></tr>`).join("")}</tbody></table>` : "";
    const cellNum = (v, d = 2, suf = "") => (v === null || v === undefined ? "–" : `${Number(v).toFixed(d)}${suf}`);
    const sign = (v) => (v === null || v === undefined ? "" : v >= 0 ? "text-success" : "text-danger");
    document.getElementById("yearly-box").innerHTML = yearly.length ? `
      <table class="trades-table yearly-table"><thead><tr><th>Year</th><th>Sharpe</th><th>Turnover</th><th>Fitness</th>
        <th>Returns</th><th>Drawdown</th><th>Margin</th><th>Net profit</th><th>Long</th><th>Short</th></tr></thead><tbody>
        ${yearly.map((y) => `<tr><td>${y.year}</td><td class="${sign(y.sharpe)}">${cellNum(y.sharpe)}</td>
          <td>${cellNum(y.turnover_pct, 2, "%")}</td><td class="${sign(y.fitness)}">${cellNum(y.fitness)}</td>
          <td class="${sign(y.returns_pct)}">${cellNum(y.returns_pct, 2, "%")}</td><td>${cellNum(y.drawdown_pct, 2, "%")}</td>
          <td class="${sign(y.margin_bps)}">${cellNum(y.margin_bps, 2, " bps")}</td>
          <td class="${sign(y.net_profit)}">${formatCurrency(y.net_profit)}</td><td>${y.long_trades}</td><td>${y.short_trades}</td></tr>`).join("")}
      </tbody></table>
      <p class="hint">Returns, drawdown and turnover are % of initial capital. Turnover = traded notional per day / capital.
        Margin = P&amp;L per $ traded. Fitness = Sharpe × √(|annual return| / max(turnover, 12.5%)).</p>` : "";
  }

  // Performance summary (TradingView Strategy Tester layout)
  function renderSummary(m, breakdown = {}) {
    const tbody = document.getElementById("summary-tbody");
    const money = (v) => (v === undefined || v === null ? "–" : formatCurrency(v));
    const pct = (v) => (v === undefined || v === null ? "–" : `${v.toFixed(2)}%`);
    const num = (v, d = 2) => (v === undefined || v === null ? "–" : Number(v).toFixed(d));
    const side = m.by_side || { all: {}, long: {}, short: {} };
    const section = (title) => `<tr class="section"><td colspan="4">${title}</td></tr>`;
    const overall = (label, value) => `<tr><td>${label}</td><td>${value}</td><td></td><td></td></tr>`;
    const bySide = (label, key, fmt) =>
      `<tr><td>${label}</td>${["all", "long", "short"].map((k) => `<td>${fmt(side[k][key])}</td>`).join("")}</tr>`;

    tbody.innerHTML = [
      section("Performance"),
      overall("Net profit", `${money(m.net_profit)} (${pct(m.total_return_pct)})`),
      overall("Open P&L", `${money(m.open_pl)} (${m.open_trades} open)`),
      overall("Buy & hold return", pct(m.benchmark_return_pct)),
      overall("Strategy outperformance", pct(m.strategy_outperformance_pct)),
      overall("CAGR", pct(m.cagr_pct)),
      overall("Max drawdown", `${money(m.max_drawdown)} (${pct(m.max_drawdown_pct)}, ${m.max_drawdown_duration_bars} bars)`),
      overall("Max drawdown (intrabar)", `${money(m.max_drawdown_intrabar)} (${pct(m.max_drawdown_intrabar_pct)})`),
      overall("Max run-up", `${money(m.max_runup)} (${pct(m.max_runup_pct)})`),
      overall("Commission paid", money(m.commission_paid)),
      overall("Max contracts held", num(m.max_contracts_held, 4)),
      section("Risk-adjusted"),
      overall("Sharpe ratio", num(m.sharpe_ratio, 3)),
      overall("Fitness", num(m.fitness, 2)),
      overall("Sortino ratio", num(m.sortino_ratio, 3)),
      overall("Calmar ratio", num(m.calmar_ratio, 3)),
      overall("Probabilistic Sharpe (PSR)", pct(m.psr_pct)),
      section("Trades"),
      bySide("Total closed trades", "total_trades", (v) => (v === undefined ? "0" : v)),
      bySide("Percent profitable", "win_rate_pct", pct),
      bySide("Net profit (closed trades)", "net_profit", money),
      bySide("Gross profit", "gross_profit", money),
      bySide("Gross loss", "gross_loss", money),
      bySide("Profit factor", "profit_factor", (v) => num(v, 3)),
      bySide("Avg trade", "avg_trade", money),
      bySide("Avg trade per contract", "avg_trade_per_contract", money),
      bySide("Avg winning trade", "avg_win", money),
      bySide("Avg losing trade", "avg_loss", money),
      bySide("Ratio avg win / avg loss", "ratio_avg_win_loss", (v) => num(v, 3)),
      bySide("Largest winning trade", "largest_win", money),
      bySide("Largest losing trade", "largest_loss", money),
      bySide("Avg # bars in trades", "avg_bars_in_trade", (v) => num(v, 1)),
      bySide("Max consecutive wins", "max_consecutive_wins", (v) => (v === undefined ? "–" : v)),
      bySide("Max consecutive losses", "max_consecutive_losses", (v) => (v === undefined ? "–" : v)),
      m.avg_trade_threshold_pass === null || m.avg_trade_threshold_pass === undefined ? "" : overall(
        "Avg trade vs cost threshold",
        `<span class="${m.avg_trade_threshold_pass ? "text-success" : "text-danger"}">${
          m.avg_trade_threshold_pass ? "PASS" : "FAIL"} (min ${money(m.min_avg_trade)} / contract)</span>`),
      section("Edge & risk per trade"),
      bySide("Kelly fraction", "kelly_pct", pct),
      bySide("VaR 95% (per trade)", "var95_trade", money),
      bySide("Avg MAE", "avg_mae_pct", pct),
      bySide("Avg MFE", "avg_mfe_pct", pct),
      ...[["year", "By entry year"], ["vix_regime", "By VIX regime (prior close)"],
        ["volatility", "By daily range of the prior 20 sessions (thirds of this test)"],
        ["trend", "By trend (prior close vs 50-day average)"], ["event_day", "By high-impact release day"], ["weekday", "By weekday"], ["hour", "By entry hour"]]
        .filter(([key]) => (breakdown[key] || []).length)
        .flatMap(([key, title]) => [
          `<tr class="section"><td>${title}</td><td>Net profit</td><td>Trades · Win %</td><td>PF · Avg</td></tr>`,
          ...breakdown[key].map((g) => `<tr><td>${g.group}</td>
            <td class="${g.net_profit >= 0 ? "text-success" : "text-danger"}">${money(g.net_profit)}</td>
            <td>${g.total_trades} · ${pct(g.win_rate_pct)}</td><td>${num(g.profit_factor, 2)} · ${money(g.avg_trade)}</td></tr>`),
        ]),
    ].join("");
  }

  // Equity curve behind the headline number: the shape of the result at a glance
  function drawSpark(curve) {
    const el = document.getElementById("kpi-spark");
    if (curve.length < 2) { el.innerHTML = ""; return; }
    const step = Math.max(1, Math.floor(curve.length / 160));
    const v = curve.filter((_, i) => i % step === 0 || i === curve.length - 1).map((p) => p.equity);
    const lo = Math.min(...v), span = Math.max(...v) - lo || 1;
    const d = v.map((y, i) => `${i ? "L" : "M"}${(i / (v.length - 1) * 100).toFixed(2)},${(36 - (y - lo) / span * 30).toFixed(2)}`).join("");
    const c = v[v.length - 1] >= v[0] ? "var(--pos)" : "var(--neg)";
    el.innerHTML = `<defs><linearGradient id="spark-fill" x1="0" y1="0" x2="0" y2="1"><stop offset="0" style="stop-color:${c};stop-opacity:0.28"/>
      <stop offset="1" style="stop-color:${c};stop-opacity:0"/></linearGradient></defs>
      <path d="${d}L100,40L0,40Z" fill="url(#spark-fill)"/><path class="line" d="${d}" style="stroke:${c}"/>`;
  }

  function updateMetrics(m, durationMs, bars) {
    if (!m) return;
    const totalRetEl = document.getElementById("metric-total-return");
    const totalRetVal = m.total_return_pct;
    totalRetEl.textContent = formatPct(totalRetVal);
    totalRetEl.className = `metric-value ${totalRetVal >= 0 ? "text-success" : "text-danger"}`;

    const benchEl = document.getElementById("metric-benchmark");
    benchEl.textContent = formatPct(m.benchmark_return_pct);
    benchEl.className = "metric-value text-muted";  // the yardstick, not the result: neutral

    const sharpeEl = document.getElementById("metric-sharpe");
    sharpeEl.textContent = m.sharpe_ratio.toFixed(2);
    sharpeEl.className = `metric-value ${m.sharpe_ratio >= 1.0 ? "text-success" : m.sharpe_ratio >= 0 ? "text-warning" : "text-danger"}`;

    const maxDdEl = document.getElementById("metric-max-dd");
    maxDdEl.textContent = `-${m.max_drawdown_pct.toFixed(2)}%`;
    maxDdEl.className = `metric-value ${m.max_drawdown_pct < 10 ? "text-success" : m.max_drawdown_pct < 25 ? "text-warning" : "text-danger"}`;

    const winRateEl = document.getElementById("metric-win-rate");
    winRateEl.innerHTML = `${m.win_rate_pct.toFixed(1)}%<span class="kpi-sub">${m.total_trades} trades</span>`;

    const profitFactorEl = document.getElementById("metric-profit-factor");
    const pf = m.profit_factor;  // null = no losing trade, ratio undefined
    profitFactorEl.textContent = pf === null ? (m.total_trades ? "∞ (no losses)" : "–") : pf.toFixed(2);
    profitFactorEl.className = `metric-value ${pf === null || pf >= 1.5 ? "text-success" : pf >= 1.0 ? "text-warning" : "text-danger"}`;
  }

  // Trades table: rows are built as strings once and added 300 at a time as the table is scrolled,
  // so a 5,000-trade run does not freeze the page building rows nobody has looked at yet.
  // How a stop / target exit price was found (engine fill_coverage)
  const FILL_TAG = { intrabar: "fine", ohlc_clear: "", ohlc_ambiguous: "guessed", gap: "gap" };
  const FILL_TITLE = {
    intrabar: "Order inside the bar taken from the finer bars (bar magnifier)",
    ohlc_ambiguous: "The bar touched both the stop and the target: the open → nearer extreme → farther extreme guess picked this one",
    gap: "The bar opened through the level: filled at the open",
  };
  function renderEntryLog(m) {
    const box = document.getElementById("entry-log");
    const log = (m && m.entry_log) || [];
    box.hidden = !log.length;
    if (!log.length) return;
    document.getElementById("entry-log-summary").textContent =
      `Refused entries · ${m.entry_log_total}${m.entry_log_total > log.length ? ` (first ${log.length} listed)` : ""}`;
    document.getElementById("entry-log-tbody").innerHTML = log.map((e) =>
      `<tr><td>${esc(e.time)}</td><td>${e.desired > 0 ? "long" : e.desired < 0 ? "short" : "flat"} ${Math.abs(e.desired) || ""}</td><td>${esc(e.reason)}</td></tr>`).join("");
  }
  const TRADE_PAGE = 300;
  let tradeRows = [];
  let tradeShown = 0;
  const price = (v) => v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 8, useGrouping: false });
  const tradeRow = (t) => `<tr><td>#${t.id}</td>
    <td><span class="${t.side === "BUY" ? "badge-buy" : "badge-short"}">${esc(t.side)}</span></td>
    <td>${esc(t.entry_time)}</td><td>$${price(t.entry_price)}</td><td>${t.open ? "Open" : esc(t.exit_time)}</td>
    <td>$${price(t.exit_price)}</td><td>${Number(t.qty).toPrecision(4)}</td><td>${esc(t.exit_reason)}${FILL_TAG[t.exit_fill] ? ` <span class="fill-tag fill-${t.exit_fill}" title="${FILL_TITLE[t.exit_fill]}">${FILL_TAG[t.exit_fill]}</span>` : ""}</td>
    <td>${t.duration_bars} bars</td>
    <td class="${t.pnl >= 0 ? "text-success" : "text-danger"}">${formatPct(t.pnl_pct)} (${formatCurrency(t.pnl)})</td>
    <td class="text-danger">${t.mae_pct.toFixed(2)}%</td><td class="text-success">+${t.mfe_pct.toFixed(2)}%</td></tr>`;
  function moreTrades() {
    if (tradeShown >= tradeRows.length) return;
    const next = tradeRows.slice(tradeShown, tradeShown + TRADE_PAGE).map(tradeRow).join("");
    document.getElementById("trades-tbody").insertAdjacentHTML("beforeend", next);
    tradeShown += TRADE_PAGE;
  }
  function renderTrades(trades = []) {
    const tbody = document.getElementById("trades-tbody");
    tradeRows = trades;
    tradeShown = 0;
    tbody.innerHTML = trades.length ? "" : `<tr><td colspan="12" class="empty-cell">No trades generated for this period.</td></tr>`;
    moreTrades();
  }
  const tradesScroller = document.querySelector("#tab-trades .trades-container");
  tradesScroller.addEventListener("scroll", () => {
    if (tradesScroller.scrollTop + tradesScroller.clientHeight > tradesScroller.scrollHeight - 600) moreTrades();
  }, { passive: true });

  // Tab switching
  const tabBtns = document.querySelectorAll(".tab-btn");
  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      tabBtns.forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));

      btn.classList.add("active");
      const targetId = btn.getAttribute("data-tab");
      const targetEl = document.getElementById(targetId);
      if (targetEl) targetEl.classList.add("active");

      // Refit after the ResizeObserver has given the newly shown chart its width (fitting at width 0 squashes it)
      const chart = targetId === "tab-price" ? chartManager.priceChart : targetId === "tab-equity" ? chartManager.equityChart : null;
      if (chart) requestAnimationFrame(() => requestAnimationFrame(() => chart.timeScale().fitContent()));
    });
  });

  // Strategy code pane: collapsible so the results can use the full width
  const CODE_KEY = "bf.codeCollapsed";
  const toggleBtn = document.getElementById("btn-toggle-code");
  function setCodeCollapsed(collapsed) {
    document.body.classList.toggle("code-collapsed", collapsed);
    toggleBtn.setAttribute("aria-expanded", String(!collapsed));
    try { localStorage.setItem(CODE_KEY, collapsed ? "1" : "0"); } catch (e) { /* storage unavailable */ }
  }
  let savedCollapsed = false;
  try { savedCollapsed = localStorage.getItem(CODE_KEY) === "1"; } catch (e) { savedCollapsed = false; }
  setCodeCollapsed(savedCollapsed);
  // The code lives in step 1: the toggle goes there and back
  toggleBtn.addEventListener("click", () => goStep(step === 1 ? (lastResult ? 2 : 1) : 1));
  document.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "b") {
      e.preventDefault();
      toggleBtn.click();
    }
  });

  // Global keyboard shortcut
  document.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      runBacktest();
    }
  });

  runBtn.addEventListener("click", runBacktest);

  // Last run (code, strategy, data, timeframe, dates): shared through the server like every bf.* setting
  const SESSION_KEY = "bf.session";
  function saveSession() {
    const s = { code: editor.getCode(), template: templateSelect.value, dataset: datasetSelect.value,
      timeframe: timeframeSelect.value, start: document.getElementById("input-start").value,
      end: document.getElementById("input-end").value };
    try { localStorage.setItem(SESSION_KEY, JSON.stringify(s)); } catch (e) { /* storage unavailable */ }
  }
  function loadSession() {
    let s = null;
    try { s = JSON.parse(localStorage.getItem(SESSION_KEY) || "null"); } catch (e) { return null; }
    if (!s || typeof s.code !== "string") return null;
    if (datasetMeta[s.dataset]) {
      datasetSelect.value = s.dataset;
      applyInstrument(datasetMeta[s.dataset].instrument || "");
    }
    if (/^[1-9]\d{0,3}(m|h|D)$/.test(s.timeframe) && ![...timeframeSelect.options].some((o) => o.value === s.timeframe)) {
      const opt = document.createElement("option");
      opt.value = opt.textContent = s.timeframe;
      timeframeSelect.insertBefore(opt, timeframeSelect.querySelector(`option[value="${CUSTOM_TF}"]`));
    }
    if ([...timeframeSelect.options].some((o) => o.value === s.timeframe)) timeframeSelect.value = lastTimeframe = s.timeframe;
    document.getElementById("input-start").value = s.start || "";
    document.getElementById("input-end").value = s.end || "";
    if ([...templateSelect.options].some((o) => o.value === s.template)) templateSelect.value = s.template;
    syncStrategyButtons();
    return s;
  }

  // Initialize data and components
  await loadInstruments();
  restoreProperties();
  stBasis.value = readProperties().stop_basis || "points";
  updateStCount();
  await loadDatasets();
  // Saved properties may belong to another dataset: contract specs always follow the selected file
  applyInstrument((datasetMeta[datasetSelect.value] || {}).instrument || "");
  let initialCode = await loadTemplates();
  const session = loadSession();
  if (session) initialCode = session.code;
  // Handoff from /gacha ("Mở trong app"): that strategy, data, timeframe and range replace the session once
  try {
    const g = JSON.parse(localStorage.getItem("gacha.open") || "null");
    localStorage.removeItem("gacha.open");
    if (g) {
      initialCode = g.code;
      if (datasetMeta[g.file]) { datasetSelect.value = g.file; applyInstrument(datasetMeta[g.file].instrument || ""); }
      if ([...timeframeSelect.options].some((o) => o.value === g.tf)) timeframeSelect.value = lastTimeframe = g.tf;
      document.getElementById("input-start").value = g.start || "";
      document.getElementById("input-end").value = g.end || "";
      templateSelect.value = NEW_ID;
    }
  } catch (e) { /* storage unavailable */ }

  editor = new StrategyEditor("editor", initialCode);
  editor.onRun(runBacktest);
  editor.init(() => {
    chartManager.initPriceChart("price-chart-container");
    chartManager.initEquityChart("equity-chart-container");
    // Run initial backtest automatically on load
    runBacktest();
  });
});

// Inner-tab motion: mark a tab busy while its run button is disabled; new result blocks get .fresh (rise + chart wipe)
(() => {
  const tabs = ["tab-montecarlo", "tab-optimize", "tab-portfolio", "tab-analytics", "tab-verdict", "tab-trades"].map((id) => document.getElementById(id)).filter(Boolean);
  tabs.forEach((tab) => {
    new MutationObserver((muts) => {
      tab.classList.toggle("busy", !!tab.querySelector(".btn-primary:disabled"));
      let i = 0;
      muts.forEach((m) => m.addedNodes.forEach((n) => {
        if (n.nodeType !== 1 || n.closest(".side, .portfolio-head") || n.parentElement?.closest(".js-plotly-plot, .fresh, canvas, svg") || n.classList.contains("fresh")) return;
        n.style.setProperty("--i", Math.min(i++, 8)); n.classList.add("fresh");
        n.querySelectorAll?.("tbody tr").forEach((r, k) => r.style.setProperty("--r", k * 35));
        n.addEventListener("animationend", (e) => { if (e.target === n) n.classList.remove("fresh"); }, { once: true });
      }));
    }).observe(tab, { childList: true, subtree: true, attributes: true, attributeFilter: ["disabled"] });
  });
})();

// Plotly charts draw themselves in: fills fade up, thin runs fan in, the main line traces left to right, bars grow from the axis
(() => {
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const E = "cubic-bezier(.19,1,.22,1)";
  const draw = (gd) => {
    gd.querySelectorAll(".scatterlayer .trace").forEach((tr, i, all) => {
      tr.querySelectorAll(".js-fill, .js-tozero, .js-tonext").forEach((f) =>
        f.animate([{ opacity: 0, transform: "scaleY(.6)" }, { opacity: 1, transform: "none" }], { duration: 1200, delay: 100 + i * 40, easing: E, fill: "backwards" }));
      tr.querySelectorAll("path.js-line").forEach((p) => {
        const len = p.getTotalLength?.() || 0; if (!len) return;
        const w = parseFloat(getComputedStyle(p).strokeWidth) || 1, main = w >= 1.8 || i === all.length - 1;
        p.style.strokeDasharray = getComputedStyle(p).strokeDasharray === "none" ? `${len}` : p.style.strokeDasharray;
        p.animate([{ strokeDashoffset: len }, { strokeDashoffset: 0 }],
          { duration: main ? 2600 : 1400, delay: main ? 600 : 150 + i * 25, easing: main ? "cubic-bezier(.45,0,.2,1)" : E, fill: "backwards" })
          .finished.then(() => { if (getComputedStyle(p).strokeDasharray === `${len}px`) p.style.strokeDasharray = ""; }).catch(() => {});
      });
      tr.querySelectorAll(".points path").forEach((pt, k) => pt.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 500, delay: 400 + k * 4, fill: "backwards" }));
    });
    gd.querySelectorAll(".barlayer .point path").forEach((b, k) => {
      b.style.transformBox = "fill-box"; b.style.transformOrigin = "bottom";
      b.animate([{ transform: "scaleY(0)" }, { transform: "none" }], { duration: 900, delay: 200 + k * 22, easing: E, fill: "backwards" });
    });
    gd.querySelectorAll(".shapelayer path, .annotation").forEach((s) =>
      s.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 700, delay: 1600, fill: "backwards" }));
  };
  const wrap = (name) => { const f = Plotly[name]; Plotly[name] = function (gd, ...a) {
    const el = typeof gd === "string" ? document.getElementById(gd) : gd;
    return f.call(this, gd, ...a).then((r) => { if (el?._fullLayout?.height) el.style.minHeight = el._fullLayout.height + "px"; if (el?.offsetParent && !still) draw(el); return r; }); }; };
  // Plotly is loaded on demand: wrap it the moment it arrives
  window.onPlotlyLoad = () => ["newPlot", "react"].forEach(wrap);
  if (window.Plotly) window.onPlotlyLoad();
})();

// Signed numbers anywhere in a table read at a glance: negative red, explicit + green, unsigned stays ink
(() => {
  const NUM = /^\s*([+\-−]?)\s*\$?\s*([+\-−]?)[\d,.]+\s*(%|x|R)?\s*$/;
  const tint = (root) => root.querySelectorAll?.("td:not(.text-success):not(.text-danger):not(.text-warning)").forEach((td) => {
    if (td.children.length) return;
    const m = td.textContent.match(NUM); if (!m) return;
    const sign = m[1] || m[2];
    if (sign === "-" || sign === "−") td.classList.add("num-neg"); else if (sign === "+") td.classList.add("num-pos");
  });
  new MutationObserver((ms) => ms.forEach((x) => x.addedNodes.forEach((n) => n.nodeType === 1 && tint(n.tagName === "TD" ? n.parentNode : n))))
    .observe(document.body, { childList: true, subtree: true });
  tint(document.body);
})();


// ---------- Trades: the eight classic ML methods on the trade list (core/result_ml.py trades_ml) ----------
(function tradesML() {
  const btn = document.getElementById("btn-trades-ml"), out = document.getElementById("trades-ml");
  if (!btn) return;
  const esc2 = (x) => String(x ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const f = (v, d = 2) => (v == null || !isFinite(v) ? "–" : Number(v).toFixed(d));
  const money = (v) => (v == null ? "–" : (v < 0 ? "−$" : "$") + Math.abs(v).toLocaleString("en-US", { maximumFractionDigits: 0 }));
  btn.onclick = async () => {
    out.innerHTML = '<p class="text-muted">Đang dựng bối cảnh từng lệnh và huấn luyện 5 bộ phân loại…</p>';
    try {
      const r = await fetch("/api/analyze/trades_ml", { method: "POST", headers: { "Content-Type": "application/json" }, body: window.bfActiveBody() });
      const d = await r.json(); if (!r.ok) throw new Error(typeof d.detail === "string" ? d.detail : JSON.stringify(d.detail));
      const L = d.labels, best = [...d.classifiers].sort((a, b) => a.auc_p_holm - b.auc_p_holm)[0];
      const real = best.auc_p_holm < 0.05;
      const mx = Math.max(...d.importance.map((x) => Math.abs(x.mean) + x.std), 1e-9);
      out.innerHTML = `
        <p class="${real ? "check-pass" : "check-fail"}"><b>${real ? `${esc2(best.name)} phân biệt được lệnh thắng/thua trên phần kiểm (AUC ${f(best.auc)}, p Holm ${f(best.auc_p_holm, 3)}).` : "Không bộ phân loại nào phân biệt được lệnh thắng/thua tốt hơn ngẫu nhiên trên phần kiểm (mọi p Holm ≥ 5%): bối cảnh lúc vào lệnh không dự báo được kết quả, đừng thêm bộ lọc theo nó."}</b>
          <br><span class="text-muted">${d.n_trades} lệnh: ${d.n_train} lệnh đầu để học, ${d.n_test} lệnh cuối để kiểm (không xáo trộn). Tỉ lệ thắng phần kiểm ${f(d.base_win_test * 100, 1)}%, P&amp;L trung bình ${money(d.all_test_mean_pnl)}/lệnh.${d.n_test < 100 ? " Phần kiểm dưới 100 lệnh: kết luận còn yếu." : ""}</span></p>
        <table class="trades-table ml-t"><thead><tr><th>Bộ phân loại (meta-label)</th><th>AUC kiểm</th><th>p (Holm)</th><th>Lệnh giữ</th><th>P&amp;L TB lệnh giữ</th><th>P&amp;L TB lệnh bỏ</th></tr></thead><tbody>
          ${d.classifiers.map((c) => `<tr><td>${esc2(c.name)}</td><td class="${c.auc > 0.5 ? "text-success" : "text-danger"}">${f(c.auc)}</td><td>${f(c.auc_p_holm, 3)}</td><td>${c.kept}/${d.n_test}</td>
            <td class="${(c.kept_mean_pnl ?? 0) > d.all_test_mean_pnl ? "text-success" : "text-danger"}">${money(c.kept_mean_pnl)}</td><td>${money(c.skipped_mean_pnl)}</td></tr>`).join("")}</tbody></table>
        <div class="ml-grid">
          <div><h4>Random forest · bối cảnh nào quan trọng (ΔAUC trên phần kiểm)</h4>${d.importance.map((x) => `<div class="ml-hb"><span>${esc2(L[x.feature])}</span><div class="ml-track"><i class="${x.mean >= 0 ? "up" : "dn"}" style="${x.mean >= 0 ? "left:50%" : "right:50%"};width:${Math.abs(x.mean) / mx * 50}%"></i></div><b>${f(x.mean, 3)}<small> ±${f(x.std, 3)}</small></b></div>`).join("")}</div>
          <div><h4>Linear regression · P&amp;L theo bối cảnh (biến chuẩn hóa, t White) · R² ${f(d.linear.r2, 3)}</h4>
            <table class="trades-table ml-t"><tbody>${d.linear.coef.map((c) => `<tr><td>${esc2(L[c.feature])}</td><td class="${Math.abs(c.t) >= 2 ? (c.b > 0 ? "text-success" : "text-danger") : ""}">${money(c.b)}</td><td>t ${f(c.t, 1)}</td></tr>`).join("")}</tbody></table></div>
          <div><h4>k-means · 3 kiểu lệnh: có giữ nguyên tính chất ở phần kiểm không?</h4>
            <table class="trades-table ml-t"><thead><tr><th>Kiểu</th><th>Học: lệnh · thắng · P&amp;L</th><th>Kiểm: lệnh · thắng · P&amp;L</th><th>Xu hướng / vol</th></tr></thead><tbody>
            ${d.clusters.map((k) => `<tr><td>${k.k + 1}</td><td>${k.train_n} · ${f((k.train_win ?? 0) * 100, 0)}% · ${money(k.train_pnl)}</td><td>${k.test_n} · ${k.test_win == null ? "–" : f(k.test_win * 100, 0) + "%"} · ${money(k.test_pnl)}</td>
              <td>${f(k.center.trend_atr, 1)} ATR · ${f(k.center.vol_regime)}</td></tr>`).join("")}</tbody></table>
            <p class="text-muted">PCA: ${d.pca.k90} trên ${d.features.length} chiều chứa 90% biến thiên của bối cảnh.</p></div>
          <div><h4>Decision tree · luật đọc được ([thua, thắng] ở mỗi lá)</h4><pre class="ml-pre">${esc2(d.tree_rules)}</pre></div>
        </div>`;
    } catch (e) { out.innerHTML = `<p class="text-danger">${esc2(e.message)}</p>`; }
  };
})();
