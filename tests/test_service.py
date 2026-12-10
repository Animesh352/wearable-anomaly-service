import importlib
import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from wearable_anomaly.detectors import DetectorConfig
from wearable_anomaly.drift import make_reference

from .conftest import make_days


@pytest.fixture
def client(tmp_path, monkeypatch):
    ref_days = make_days(400, seed=3)
    rng = np.random.default_rng(0)
    ref = make_reference({**{c: ref_days[c].to_numpy() for c in ref_days.columns},
                          "z_night_rhr": rng.normal(0, 1.2, 2000)})
    card = {"version": "test", "detector": "rhr_z", "threshold": 3.0,
            "config": asdict(DetectorConfig()), "drift_reference": ref}
    (tmp_path / "model.json").write_text(json.dumps(card))
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("DB_PATH", ":memory:")
    import wearable_anomaly.service.app as app_module
    importlib.reload(app_module)
    return TestClient(app_module.app)


def _summaries(df):
    rows = []
    for date, r in df.iterrows():
        rows.append({"date": date.strftime("%Y-%m-%d"), **{k: float(v) for k, v in r.items()}})
    return {"days": rows}


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["detector"] == "rhr_z"


def test_backfill_then_alert_on_resting_hr_jump(client):
    df = make_days(45, bumps={43: 12, 44: 12})
    out = client.post("/v1/users/u1/summaries", json=_summaries(df)).json()
    assert out[0]["scored"] is False and out[0]["reason"] == "baseline still building"
    assert not any(o["alert"] for o in out[:43])
    assert out[44]["alert"] is True and out[44]["score"] >= 3.0


def test_raw_day_ingest_computes_features(client):
    client.post("/v1/users/u2/summaries", json=_summaries(make_days(30)))
    ts = pd.date_range("2024-01-31 00:00", "2024-01-31 07:00", freq="1min", inclusive="left")
    body = {"date": "2024-01-31",
            "heart_rate": [{"timestamp": t.isoformat(), "bpm": 61.0} for t in ts],
            "steps": [{"timestamp": "2024-01-31T09:00:00", "steps": 30}]}
    r = client.post("/v1/users/u2/days", json=body)
    assert r.status_code == 200
    assert r.json()["date"] == "2024-01-31"


def test_day_with_no_samples_on_that_date_is_rejected(client):
    body = {"date": "2024-02-01", "heart_rate": [{"timestamp": "2024-01-31T03:00:00", "bpm": 60}]}
    assert client.post("/v1/users/u3/days", json=body).status_code == 422


def test_bad_user_id_is_rejected(client):
    assert client.post("/v1/users/bad%20id/summaries", json=_summaries(make_days(2))).status_code == 422


def test_scores_and_delete(client):
    client.post("/v1/users/u4/summaries", json=_summaries(make_days(20)))
    assert len(client.get("/v1/users/u4/scores?limit=5").json()) == 5
    assert client.delete("/v1/users/u4").json()["deleted_days"] == 20
    assert client.get("/v1/users/u4/scores").status_code == 404


def test_drift_flags_shifted_input(client):
    for i in range(3):
        client.post(f"/v1/users/ok{i}/summaries", json=_summaries(make_days(40, seed=10 + i)))
    rep = client.get("/v1/drift").json()
    assert rep["features"]["night_rhr"]["status"] == "ok"
    # a device that reports far fewer resting minutes, as sparse sampling would
    shifted = make_days(40, seed=20)
    shifted["night_rest_minutes"] = 60.0
    shifted["median_sample_gap_s"] = 300.0
    for i in range(3):
        client.post(f"/v1/users/new{i}/summaries", json=_summaries(shifted))
    rep = client.get("/v1/drift?last_n=120").json()
    assert rep["features"]["median_sample_gap_s"]["status"] == "alert"
    assert rep["status"] == "alert"


def test_metrics_endpoint(client):
    client.get("/health")
    text = client.get("/metrics").text
    assert 'http_requests_total{code="200",method="GET",path="/health"} 1.0' in text
    assert "model_threshold 3.0" in text
    assert 'http_request_duration_seconds_count{method="GET",path="/health"} 1.0' in text


def test_metrics_counts_alerts_and_drift(client):
    days = make_days(60, seed=5)
    days.loc[days.index[-3:], "night_rhr"] += 25
    days.loc[days.index[-3:], "night_hr_p10"] += 25
    client.post("/v1/users/u1/summaries", json=_summaries(days))
    text = client.get("/metrics").text
    assert "alerts_total" in text and "alerts_total 0.0" not in text
    assert 'drift_psi{feature="night_rhr"}' in text
    assert "users 1.0" in text
