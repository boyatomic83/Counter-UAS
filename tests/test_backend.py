import os

os.environ["CUAS_SIM_AUTOSTART"] = "0"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CUAS_DB", str(tmp_path / "t.sqlite"))
    import importlib
    import backend.app as appmod
    importlib.reload(appmod)
    with TestClient(appmod.app) as c:
        yield c


def test_ingest_raises_and_clears_alert(client):
    client.put("/api/config", json=dict(threshold=0.5, n=2, m=3))
    hi = [dict(sensor_id="S1", p_drone=0.9, ts=1000 + i * 0.5) for i in range(4)]
    lo = [dict(sensor_id="S1", p_drone=0.1, ts=1002 + i * 0.5) for i in range(4)]
    client.post("/api/ingest", json=dict(windows=hi + lo))
    alerts = client.get("/api/alerts").json()
    assert len(alerts) == 1
    a = alerts[0]
    assert a["status"] == "cleared" and a["peak_conf"] == pytest.approx(0.9)
    r = client.post(f"/api/alerts/{a['id']}/ack", json=dict(operator="tester"))
    assert r.json()["acked"] == 1
    assert client.get("/api/stats").json()["alerts"]["total"] == 1
    assert "sensor_id" in client.get("/api/alerts.csv").text


def test_rule_validation(client):
    assert client.put("/api/config", json=dict(threshold=1.5)).status_code == 422
    r = client.put("/api/config", json=dict(n=7, m=4)).json()
    assert r["n"] <= r["m"]
