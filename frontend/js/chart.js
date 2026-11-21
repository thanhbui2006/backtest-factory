// Chart manager using TradingView Lightweight Charts
// Colours come from the CSS tokens, so the light and dark sets in style.css drive the charts too.
function palette() {
  const css = getComputedStyle(document.documentElement);
  const v = (name) => css.getPropertyValue(name).trim();
  const ink = v("--text") || "#131722";
  const rgb = ink.startsWith("#") ? [1, 3, 5].map((k) => parseInt(ink.slice(k, k + 2), 16)).join(", ") : "19, 23, 34";
  return { bg: v("--bg") || "#ffffff", text2: v("--text-2") || "#50535e", grid: v("--row-line") || "#f3f4f6",
           border: v("--line") || "#e6e8ec", ink, inkA: (a) => `rgba(${rgb}, ${a})`, accent: v("--accent") || "#3d77ff",
           accentA: (a) => hexA(v("--accent") || "#3d77ff", a), pos: v("--pos") || "#34c38f", neg: v("--neg") || "#f2585d" };
}
function hexA(h, a) {
  return `rgba(${[1, 3, 5].map((k) => parseInt(h.slice(k, k + 2), 16)).join(", ")}, ${a})`;
}
// Shared chart chrome: no vertical grid, faint horizontal grid, borderless scales, soft dashed crosshair.
// Lines are drawn as curves through the data points (crosshair values stay the exact data).
const SMOOTH = typeof LightweightCharts !== "undefined" ? LightweightCharts.LineType.Curved : 2;
function chartBase() {
  const p = palette();
  const cross = { color: p.inkA(0.25), width: 1, style: 2, labelBackgroundColor: p.ink };
  return {
    layout: { background: { color: p.bg }, textColor: p.text2, fontFamily: "Geist Mono, ui-monospace, monospace", fontSize: 11,
              attributionLogo: false },
    grid: { vertLines: { visible: false }, horzLines: { color: p.inkA(0.05) } },
    crosshair: { vertLine: cross, horzLine: cross },
    rightPriceScale: { borderVisible: false },
    timeScale: { borderVisible: false },
  };
}

class BacktestCharts {
  constructor() {
    this.priceChart = null;
    this.candleSeries = null;
    this.volumeSeries = null;
    this.plotSeries = [];

    this.equityChart = null;
    this.equitySeries = null;
    this.drawdownSeries = null;
  }

  candleColors() {
    const p = palette();  // up: hollow (canvas colour) with an ink border; down: solid ink
    return { upColor: p.bg, downColor: p.ink, borderUpColor: p.ink, borderDownColor: p.ink,
             wickUpColor: p.ink, wickDownColor: p.ink };
  }

  // Re-colour every chart after a theme switch (series data is re-rendered by the app)
  applyTheme() {
    const p = palette();
    const base = chartBase();
    [this.priceChart, this.equityChart, ...Object.values(this.lineCharts || {}).map((e) => e.chart)]
      .forEach((c) => c && c.applyOptions(base));
    if (this.candleSeries) this.candleSeries.applyOptions(this.candleColors());
    if (this.equitySeries) this.equitySeries.applyOptions({ topColor: p.inkA(0.10), bottomColor: p.inkA(0), lineColor: p.ink });
    if (this.oosSeries) this.oosSeries.applyOptions({ color: p.accent });
  }

  // Drop a secondary chart (Monte Carlo / optimize / compare) so a new strategy starts blank
  clear(containerId) {
    const entry = this.lineCharts && this.lineCharts[containerId];
    if (entry) { entry.chart.remove(); delete this.lineCharts[containerId]; }
  }

  // Time-based line chart; series = [{points: [[time, value], ...], color, title}]
  renderLine(containerId, series) {
    const container = document.getElementById(containerId);
    if (!container) return;
    if (!this.lineCharts) this.lineCharts = {};
    let entry = this.lineCharts[containerId];
    if (!entry) {
      const base = chartBase();
      const chart = LightweightCharts.createChart(container, {
        ...base,
        timeScale: { ...base.timeScale, minBarSpacing: 0.001 },
        width: container.clientWidth,
        height: container.clientHeight || 220,
      });
      new ResizeObserver((entries) => {
        const { width, height } = entries[0].contentRect;
        chart.applyOptions({ width, height: height || 220 });
      }).observe(container);
      entry = { chart, series: [] };
      this.lineCharts[containerId] = entry;
    }
    entry.series.forEach((s) => entry.chart.removeSeries(s));
    entry.series = series.map(({ points, color, title }) => {
      const line = entry.chart.addLineSeries({ color, lineWidth: 2, lineType: SMOOTH, title: title || "", priceLineVisible: false });
      // Lightweight Charts needs strictly increasing times
      const data = [];
      points.forEach(([time, value]) => {
        if (!data.length || time > data[data.length - 1].time) data.push({ time, value });
      });
      line.setData(data);
      return line;
    });
    entry.chart.timeScale().fitContent();
  }

  initPriceChart(containerId) {
    const container = document.getElementById(containerId);
    if (!container) return;
    container.innerHTML = "";

    const base = chartBase();
    const chartOptions = {
      ...base,
      crosshair: { ...base.crosshair, mode: 1 }, // Magnet
      timeScale: {
        ...base.timeScale,
        timeVisible: true,
        secondsVisible: false,
        minBarSpacing: 0.001, // default 0.5px stops fitContent from showing the whole range on long tests
      },
    };

    this.priceChart = LightweightCharts.createChart(container, {
      ...chartOptions,
      width: container.clientWidth,
      height: container.clientHeight || 450,
    });

    // Candlestick Series
    this.candleSeries = this.priceChart.addCandlestickSeries({
      ...this.candleColors(),
    });

    // Volume on its own overlay scale, squeezed into the bottom 18% of the pane
    this.volumeSeries = this.priceChart.addHistogramSeries({
      priceFormat: { type: "volume" },
      priceScaleId: "volume",
      lastValueVisible: false,
      priceLineVisible: false,
    });
    this.priceChart.priceScale("volume").applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });
    this.priceChart.priceScale("right").applyOptions({ scaleMargins: { top: 0.06, bottom: 0.22 } });
    this.plotSeries = [];

    // Data window: exact OHLCV and plot() values under the crosshair, to check what the strategy saw
    container.style.position = "relative";
    this.legend = document.createElement("div");
    this.legend.className = "chart-legend";
    container.appendChild(this.legend);
    this.priceChart.subscribeCrosshairMove((p) => this.updateLegend(p));

    // Responsive resize
    new ResizeObserver(entries => {
      if (entries.length > 0 && this.priceChart) {
        const { width, height } = entries[0].contentRect;
        this.priceChart.applyOptions({ width, height: height || 450 });
      }
    }).observe(container);
  }

  initEquityChart(containerId) {
    const container = document.getElementById(containerId);
    if (!container) return;
    container.innerHTML = "";

    const base = chartBase();
    const chartOptions = { ...base, timeScale: { ...base.timeScale, timeVisible: true, minBarSpacing: 0.001 } };

    this.equityChart = LightweightCharts.createChart(container, {
      ...chartOptions,
      width: container.clientWidth,
      height: container.clientHeight || 450,
    });

    // Equity line
    this.equitySeries = this.equityChart.addAreaSeries({
      topColor: palette().inkA(0.10),
      bottomColor: palette().inkA(0),
      lineColor: palette().ink,
      lineWidth: 2,
      lineType: SMOOTH,
      priceLineVisible: false,
    });

    // Out-of-sample part of the equity, drawn over the in-sample colour (see renderData)
    this.oosSeries = this.equityChart.addLineSeries({
      color: palette().accent, lineWidth: 2, lineType: SMOOTH, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false,
    });

    // Drawdown series overlay
    this.drawdownSeries = this.equityChart.addAreaSeries({
      topColor: palette().accentA(0),
      bottomColor: palette().accentA(0.18),
      lineColor: palette().accent,
      lineWidth: 1.5,
      lineType: SMOOTH,
      priceLineVisible: false,
      priceScaleId: "drawdown",
    });
    this.equityChart.priceScale("drawdown").applyOptions({
      scaleMargins: { top: 0.78, bottom: 0 },
    });

    new ResizeObserver(entries => {
      if (entries.length > 0 && this.equityChart) {
        const { width, height } = entries[0].contentRect;
        this.equityChart.applyOptions({ width, height: height || 450 });
      }
    }).observe(container);
  }

  updateLegend(param) {
    if (!this.legend) return;
    const bar = param && param.time !== undefined ? param.seriesData.get(this.candleSeries) : null;
    if (!bar) { this.legend.innerHTML = ""; return; }
    const fmt = (v) => (v === undefined ? "–" : Math.abs(v) >= 1000 ? v.toFixed(2) : +v.toPrecision(6));
    const vol = param.seriesData.get(this.volumeSeries);
    const time = new Date(param.time * 1000).toISOString().slice(0, 16).replace("T", " ");
    let html = `<span>${time}</span> O <b>${fmt(bar.open)}</b> H <b>${fmt(bar.high)}</b> L <b>${fmt(bar.low)}</b> C <b>${fmt(bar.close)}</b> V <b>${vol ? vol.value.toLocaleString() : "–"}</b>`;
    for (const { name, series, color } of this.plotSeries) {
      const v = param.seriesData.get(series);
      html += `<br><i style="background:${color}"></i>${name} <b>${v ? fmt(v.value) : "–"}</b>`;
    }
    this.legend.innerHTML = html;
  }

  // plot() series from the strategy: "price" overlays the candles, "lower" shares a band above the volume
  renderPlots(plots = []) {
    const colors = ["#3d77ff", "#e8a33d", "#9c27b0", "#00897b", "#e91e63", "#795548"];
    this.plotSeries.forEach(({ series }) => this.priceChart.removeSeries(series));
    this.plotSeries = plots.map((p, i) => {
      const color = colors[i % colors.length];
      const series = this.priceChart.addLineSeries({
        color, lineWidth: 1.5, lineType: SMOOTH, title: p.name, priceScaleId: p.pane === "lower" ? "lower" : "right",
        lastValueVisible: false, priceLineVisible: false, crosshairMarkerVisible: false,
      });
      series.setData(p.points);
      return { name: p.name, series, color };
    });
    const lower = plots.some((p) => p.pane === "lower");
    if (lower) this.priceChart.priceScale("lower").applyOptions({ scaleMargins: { top: 0.6, bottom: 0.2 } });
    this.priceChart.priceScale("right").applyOptions({ scaleMargins: { top: 0.06, bottom: lower ? 0.44 : 0.22 } });
  }

  renderData(data, { fit = true } = {}) {
    if (!this.priceChart) this.initPriceChart("price-chart-container");
    if (!this.equityChart) this.initEquityChart("equity-chart-container");

    const candles = data.candles || [];
    const markers = data.markers || [];
    const equityCurve = data.equity_curve || [];

    // Render candles
    this.candleSeries.setData(
      candles.map(c => ({
        time: c.time,
        open: c.open,
        high: c.high,
        low: c.low,
        close: c.close,
      }))
    );

    // Render volume
    const vol = { up: palette().accentA(0.20), down: palette().inkA(0.07) };  // quiet, accent-tinted: price leads
    this.volumeSeries.setData(
      candles.map(c => ({
        time: c.time,
        value: c.volume,
        color: c.close >= c.open ? vol.up : vol.down,
      }))
    );

    // Apply markers on candlestick series
    // Lightweight charts requires markers to be sorted by time ascending
    // Entries: arrow only. Exits: compact P&L, so labels stay readable on dense charts.
    const compact = (v) => (Math.abs(v) >= 1000 ? `${(v / 1000).toFixed(1)}k` : `${Math.round(v)}`);
    const sortedMarkers = [...markers].sort((a, b) => a.time - b.time).map((m) => {
      const pnl = /\(([-+]?\d+)\)/.exec(m.text || "");
      const isExit = !!pnl;
      const color = isExit ? (+pnl[1] >= 0 ? palette().pos : palette().neg) : m.shape === "arrowUp" ? palette().ink : palette().accent;
      return { ...m, color, size: 0.8, text: isExit ? `${+pnl[1] >= 0 ? "+" : ""}${compact(+pnl[1])}` : "" };
    });
    this.candleSeries.setMarkers(sortedMarkers);
    const last = candles.length ? candles[candles.length - 1].time : Infinity;
    this.renderPlots((data.plots || []).map((p) => ({ ...p, points: p.points.filter((pt) => pt.time <= last) })));

    // Render equity curve
    this.equitySeries.setData(
      equityCurve.map(e => ({
        time: e.time,
        value: e.equity,
      }))
    );

    const split = data.oos ? data.oos.split_time : null;
    const oosPts = split === null ? [] : equityCurve.filter((e) => e.time >= split);
    this.oosSeries.setData(oosPts.map((e) => ({ time: e.time, value: e.equity })));
    this.equitySeries.setMarkers(oosPts.length ? [{ time: oosPts[0].time, position: "aboveBar", color: palette().accent,
      shape: "arrowDown", text: "OOS" }] : []);

    this.drawdownSeries.setData(
      equityCurve.map(e => ({
        time: e.time,
        value: e.drawdown_pct,
      }))
    );

    if (fit) {
      this.priceChart.timeScale().fitContent();
      this.equityChart.timeScale().fitContent();
    }
  }
}

// Bar replay: the backtest as it looked at bar k — nothing after that bar's time is visible.
function replayView(data, k) {
  const candles = data.candles || [];
  const i = Math.max(0, Math.min(k, candles.length - 1));
  const now = candles[i].time;
  return {
    candles: candles.slice(0, i + 1),
    markers: (data.markers || []).filter((m) => m.time <= now),
    equity_curve: (data.equity_curve || []).filter((e) => e.time <= now),
    plots: (data.plots || []).map((p) => ({ ...p, points: p.points.filter((pt) => pt.time <= now) })),
  };
}

if (typeof window !== "undefined") window.BacktestCharts = BacktestCharts;
if (typeof module !== "undefined") module.exports = { replayView };
