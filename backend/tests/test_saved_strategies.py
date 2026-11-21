from fastapi.testclient import TestClient

from backend.app.main import app


def test_save_list_overwrite_delete():
    c = TestClient(app)
    r = c.post("/api/strategy/saved", json={"name": "My Strat", "code": "x=1"})
    assert r.status_code == 200 and r.json()["id"] == "user-my-strat"
    c.post("/api/strategy/saved", json={"name": "my strat", "code": "x=2"})
    mine = [t for t in c.get("/api/strategy/templates").json()["templates"] if t.get("user")]
    assert [(t["id"], t["code"]) for t in mine] == [("user-my-strat", "x=2")]
    assert c.post("/api/strategy/saved", json={"name": "  ", "code": ""}).status_code == 400
    assert c.delete("/api/strategy/saved/user-my-strat").status_code == 200
    assert c.delete("/api/strategy/saved/user-my-strat").status_code == 404
