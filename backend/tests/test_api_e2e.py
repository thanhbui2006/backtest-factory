import pytest
from starlette.testclient import TestClient
from backend.app.main import app
from backend.app.core.templates import DEFAULT_STRATEGY_CODE

@pytest.fixture
def client():
    return TestClient(app)

def test_api_files(client):
    res = client.get("/api/data/files")
    assert res.status_code == 200
    data = res.json()
    assert "files" in data
    assert any(f["filename"] == "BTC_USDT_1h.csv" for f in data["files"])

def test_api_templates(client):
    res = client.get("/api/strategy/templates")
    assert res.status_code == 200
    data = res.json()
    assert "templates" in data
    assert len(data["templates"]) >= 3

def test_api_run_backtest(client):
    payload = {
        "filename": "BTC_USDT_1h.csv",
        "strategy_code": DEFAULT_STRATEGY_CODE,
        "initial_capital": 10000.0,
        "commission_type": "percent", "commission_value": 0.05,
        "slippage_type": "percent", "slippage_value": 0.02,
        "process_orders_on_close": False,
        "direction": "long_only"
    }
    res = client.post("/api/backtest/run", json=payload)
    assert res.status_code == 200
    data = res.json()
    
    # Assert output structure
    assert "candles" in data
    assert "equity_curve" in data
    assert "markers" in data
    assert "trades" in data
    assert "metrics" in data
    assert "execution_time_ms" in data
    
    # Assert metrics values
    metrics = data["metrics"]
    assert "total_return_pct" in metrics
    assert "sharpe_ratio" in metrics
    assert "max_drawdown_pct" in metrics
    assert "win_rate_pct" in metrics
    
    # Check candles and markers
    assert len(data["candles"]) == 1500
    assert len(data["markers"]) > 0

def test_api_run_backtest_with_properties(client):
    payload = {
        "filename": "BTC_USDT_1h.csv",
        "strategy_code": DEFAULT_STRATEGY_CODE,
        "direction": "long_short",
        "pyramiding": 2,
        "commission_type": "cash_per_order",
        "commission_value": 1.0,
        "stop_loss_pct": 3.0,
        "take_profit_pct": 6.0,
    }
    res = client.post("/api/backtest/run", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["settings"]["commission_type"] == "cash_per_order"
    assert "by_side" in data["metrics"]


def test_api_rejects_bad_properties(client):
    payload = {"filename": "BTC_USDT_1h.csv", "strategy_code": DEFAULT_STRATEGY_CODE, "pyramiding": 0}
    assert client.post("/api/backtest/run", json=payload).status_code == 422


def test_api_montecarlo(client):
    payload = {"filename": "BTC_USDT_1h.csv", "strategy_code": DEFAULT_STRATEGY_CODE,
               "method": "gbm", "n_sims": 20}
    res = client.post("/api/backtest/montecarlo", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["method"] == "gbm"
    assert "p_value" in data and "fan" in data


def test_serve_frontend(client):
    res = client.get("/test")
    assert res.status_code == 200
    assert "Backtest Factory" in res.text


def test_root_is_launcher_with_test_and_dev(client):
    html = client.get("/").text
    assert 'href="/test"' in html and 'href="/dev"' in html


def test_dev_lab_page(client):
    res = client.get("/dev")
    assert res.status_code == 200 and "Development Lab" in res.text

def test_serve_static_files(client):
    res = client.get("/static/css/style.css")
    assert res.status_code == 200
    assert "--bg:" in res.text


def test_api_strategy_params(client):
    res = client.post("/api/strategy/params", json={"strategy_code": DEFAULT_STRATEGY_CODE})
    assert res.status_code == 200
    assert res.json()["parameters"] == {"fast_period": 20, "slow_period": 50}


def test_api_walkforward(client):
    payload = {"filename": "BTC_USDT_1h.csv", "strategy_code": DEFAULT_STRATEGY_CODE, "min_trades": 1,
               "ranges": {"fast_period": {"start": 10, "stop": 20, "step": 10}},
               "is_days": 20, "oos_days": 7, "criteria": {"min_trades_per_oos_run": None}}
    res = client.post("/api/optimize/walkforward", json=payload)
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["completed_runs"] > 0 and "checks" in data


def test_api_instruments(client):
    data = client.get("/api/instruments").json()
    assert any(i["symbol"] == "NQ" and i["point_value"] == 20 for i in data["instruments"])


def test_runs_are_reproducible_and_comparable(client):
    base = {"filename": "BTC_USDT_1h.csv", "strategy_code": DEFAULT_STRATEGY_CODE, "label": "v1"}
    first = client.post("/api/backtest/run", json=base).json()
    again = client.post("/api/backtest/run", json=base).json()
    # Same inputs -> same run id and identical numbers
    assert first["run"]["run_id"] == again["run"]["run_id"]
    assert first["metrics"] == again["metrics"]

    fee = client.post("/api/backtest/run", json={**base, "label": "v2 fee", "commission_value": 0.2}).json()
    cmp = client.get(f"/api/runs/compare?a={first['run']['run_id']}&b={fee['run']['run_id']}").json()
    assert cmp["controlled"] and cmp["changed_groups"] == ["settings"]
    assert [c["field"] for c in cmp["changes"]] == ["commission_value"]
    net = next(m for m in cmp["metrics"] if m["metric"] == "net_profit")
    assert net["delta"] < 0  # higher fees can only cost money

    both = client.post("/api/backtest/run", json={**base, "commission_value": 0.2, "timeframe": "4h"}).json()
    cmp2 = client.get(f"/api/runs/compare?a={first['run']['run_id']}&b={both['run']['run_id']}").json()
    assert not cmp2["controlled"] and cmp2["changed_groups"] == ["data", "settings"]
    assert len(client.get("/api/runs").json()["runs"]) == 3
    assert client.get("/api/runs/compare?a=nope&b=../x").status_code == 404


def test_api_propfirm(client):
    payload = {"filename": "BTC_USDT_1h.csv", "strategy_code": DEFAULT_STRATEGY_CODE,
               "order_size_type": "fixed", "order_size": 1, "contracts": [0.1, 0.5],
               "profit_target": 3000, "max_drawdown": 2000, "daily_loss_limit": 1000, "n_sims": 200}
    res = client.post("/api/backtest/propfirm", json=payload)
    assert res.status_code == 200, res.text
    data = res.json()
    assert [r["contracts"] for r in data["by_contracts"]] == [0.1, 0.5]
    assert data["trading_days"] >= 60  # 1500 hourly bars of a 24/7 market ~ 63 calendar days


def test_api_backtest_includes_breakdown(client):
    data = client.post("/api/backtest/run", json={"filename": "BTC_USDT_1h.csv", "strategy_code": DEFAULT_STRATEGY_CODE}).json()
    b = data["breakdown"]
    assert sum(g["total_trades"] for g in b["year"]) == data["metrics"]["total_trades"]
    assert {"year", "weekday", "hour"} <= set(b)


def test_api_sensitivity(client):
    payload = {"filename": "BTC_USDT_1h.csv", "strategy_code": DEFAULT_STRATEGY_CODE,
               "steps": {"fast_period": 5}, "n": 1}
    res = client.post("/api/optimize/sensitivity", json=payload)
    assert res.status_code == 200, res.text
    data = res.json()
    assert [r["value"] for r in data["neighborhood"]["parameters"]["fast_period"]] == [15, 20, 25]
    assert data["execution"][0]["scenario"] == "baseline"


def _wait(client, job_id):
    import time
    deadline = time.monotonic() + 120         # the grid job uses a process pool: slow to start on a busy machine
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] != "running":
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_background_job_returns_same_result_as_sync_endpoint(client):
    payload = {"filename": "BTC_USDT_1h.csv", "strategy_code": DEFAULT_STRATEGY_CODE, "min_trades": 1,
               "ranges": {"fast_period": {"start": 10, "stop": 20, "step": 10}}}
    job_id = client.post("/api/jobs/grid", json=payload).json()["job_id"]
    job = _wait(client, job_id)
    assert job["status"] == "done", job
    sync = client.post("/api/optimize/grid", json=payload).json()
    assert job["result"]["best"] == sync["best"]


def test_background_job_reports_errors(client):
    payload = {"filename": "BTC_USDT_1h.csv", "strategy_code": DEFAULT_STRATEGY_CODE,
               "ranges": {"no_such_param": {"start": 1, "stop": 2, "step": 1}}}
    job = _wait(client, client.post("/api/jobs/walkforward", json=payload).json()["job_id"])
    assert job["status"] == "error" and "no_such_param" in job["error"]
    assert client.get("/api/jobs/unknown").status_code == 404


def test_runs_get_a_parameter_label_and_compare_shows_parameter_changes(client):
    base = {"filename": "BTC_USDT_1h.csv", "strategy_code": DEFAULT_STRATEGY_CODE}
    a = client.post("/api/backtest/run", json=base).json()["run"]["run_id"]
    code_b = DEFAULT_STRATEGY_CODE.replace("fast_period=20", "fast_period=10")
    b = client.post("/api/backtest/run", json={**base, "strategy_code": code_b}).json()["run"]["run_id"]
    runs = {r["run_id"]: r for r in client.get("/api/runs").json()["runs"]}
    assert "fast_period=10" in runs[b]["label"]
    cmp = client.get(f"/api/runs/compare?a={a}&b={b}").json()
    assert {"group": "parameters", "field": "fast_period", "a": 20, "b": 10} in cmp["changes"]


def test_frontend_files_are_always_revalidated(client):
    for path in ("/", "/static/js/app.js", "/static/css/style.css"):
        assert client.get(path).headers.get("cache-control") == "no-cache"


def test_index_links_assets_with_a_content_version(client):
    import os, re
    html = client.get("/test").text
    for asset in ("js/app.js", "js/chart.js", "js/editor.js", "css/style.css"):
        m = re.search(rf"/static/{asset}\?v=(\d+)", html)
        assert m, asset
        path = os.path.join(os.path.dirname(__file__), "../../frontend", asset)
        assert int(m.group(1)) == int(os.path.getmtime(path))


def test_strategy_params_report_declared_types(client):
    from backend.app.core.templates import VOL_ZSCORE
    data = client.post("/api/strategy/params", json={"strategy_code": VOL_ZSCORE}).json()
    assert data["types"]["entry_z"] == "float" and data["types"]["mean_length"] == "int"


def test_delete_selected_runs():
    from backend.app.data.loader import list_data_files
    c = TestClient(app)
    f = list_data_files()[0]["filename"]
    for k in (1, 2):
        c.post("/api/backtest/run", json={"filename": f, "label": f"r{k}",
                                          "strategy_code": f"def generate_signals(df):\n    return np.ones(len(df)) * {k}"})
    runs = c.get("/api/runs").json()["runs"]
    assert len(runs) == 2
    assert c.post("/api/runs/delete", json={"run_ids": [runs[0]["run_id"]]}).json()["deleted"] == 1
    assert [r["run_id"] for r in c.get("/api/runs").json()["runs"]] == [runs[1]["run_id"]]
    assert c.post("/api/runs/delete", json={"run_ids": ["../../etc"]}).status_code == 400


def test_ui_state_is_shared_and_keeps_only_page_keys(tmp_path, monkeypatch):
    from backend.app import main
    monkeypatch.setattr(main, "UI_STATE_PATH", str(tmp_path / "ui_state.json"))
    c = TestClient(app)
    assert c.get("/api/ui-state").json() == {}
    assert c.put("/api/ui-state", json={"bf.strategyProperties": '{"direction":"long_short"}', "other": "x"}).json() == {"ok": True}
    assert c.get("/api/ui-state").json() == {"bf.strategyProperties": '{"direction":"long_short"}'}


def test_lab_tsmom_unknown_dataset(client):
    assert client.post("/api/lab/tsmom", json={"filename": "nope.csv"}).status_code == 404


def test_lab_hybrid_needs_two_symbols(client):
    assert client.get("/api/lab/hybrid?symbols=ES").status_code == 400
