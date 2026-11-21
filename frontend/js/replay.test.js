// Run: node --test frontend/js/
const test = require("node:test");
const assert = require("node:assert");
const { replayView } = require("./chart.js");

const data = {
  candles: [10, 20, 30, 40].map((time) => ({ time, open: 1, high: 1, low: 1, close: 1 })),
  markers: [{ time: 20, text: "Long" }, { time: 40, text: "Close" }],
  equity_curve: [10, 25, 40].map((time) => ({ time, equity: 1, drawdown_pct: 0 })),
};

test("replay never shows candles, trades or equity after the current bar", () => {
  const v = replayView(data, 2);
  assert.deepStrictEqual(v.candles.map((c) => c.time), [10, 20, 30]);
  assert.deepStrictEqual(v.markers.map((m) => m.text), ["Long"]);
  assert.deepStrictEqual(v.equity_curve.map((e) => e.time), [10, 25]);
});

test("replay index is clamped to the data", () => {
  assert.strictEqual(replayView(data, 99).candles.length, 4);
  assert.strictEqual(replayView(data, -5).candles.length, 1);
});
