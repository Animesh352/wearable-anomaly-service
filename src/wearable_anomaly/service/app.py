"""HTTP API for nightly resting heart rate anomaly scores.

Run locally:
    uvicorn wearable_anomaly.service.app:app --port 8000
"""

from __future__ import annotations

import datetime as dt
import json
import os
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi import Path as PathParam
from pydantic import BaseModel, Field

from ..detectors import DetectorConfig, score_history
from ..drift import drift_report
from ..features import FEATURE_COLUMNS, daily_features
from .store import Store

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parents[3] / "models"))
DB_PATH = os.environ.get("DB_PATH", ":memory:")
USER_ID_PATTERN = r"^[A-Za-z0-9_.-]{1,64}$"


class Model:
    def __init__(self, model_dir: Path):
        card = json.loads((model_dir / "model.json").read_text())
        self.version: str = card["version"]
        self.detector: str = card["detector"]
        self.threshold: float = float(card["threshold"])
        self.cfg = DetectorConfig(**card["config"])
        self.reference: dict = card["drift_reference"]
        iforest_path = model_dir / "iforest.joblib"
        self.iforest = joblib.load(iforest_path) if iforest_path.exists() else None

    def score(self, days: pd.DataFrame) -> pd.DataFrame:
        return score_history(days, self.cfg, iforest=self.iforest)


# request and response bodies --------------------------------------------------------------

class HeartRateSample(BaseModel):
    timestamp: dt.datetime
    bpm: float = Field(gt=0, lt=300)


class StepSample(BaseModel):
    timestamp: dt.datetime
    steps: float = Field(ge=0)


class DayIn(BaseModel):
    date: dt.date
    heart_rate: list[HeartRateSample] = Field(min_length=1, max_length=50_000)
    steps: list[StepSample] = Field(default_factory=list, max_length=50_000)


class SummaryIn(BaseModel):
    date: dt.date
    night_rhr: float | None = None
    night_hr_p10: float | None = None
    night_hr_std: float | None = None
    night_rest_minutes: float
    day_rhr: float | None = None
    steps_total: float = 0.0
    hr_minutes: float = 0.0
    median_sample_gap_s: float | None = None


class SummariesIn(BaseModel):
    days: list[SummaryIn] = Field(min_length=1, max_length=1000)


class NightScore(BaseModel):
    date: dt.date
    scored: bool
    baseline_ready: bool = False
    score: float | None = None
    threshold: float
    alert: bool = False
    reason: str | None = None


# app ---------------------------------------------------------------------------------------

app = FastAPI(title="Wearable anomaly service", version="0.1.0")
model = Model(MODEL_DIR)
store = Store(DB_PATH)
counters: Counter = Counter()


@app.middleware("http")
async def count_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    route = request.scope.get("route")
    path = route.path if route is not None else "unmatched"
    counters[("http_requests_total", request.method, path, response.status_code)] += 1
    counters[("http_request_seconds_sum", request.method, path)] += time.perf_counter() - start
    return response


def _night(scored: pd.DataFrame, date: dt.date) -> NightScore:
    ts = pd.Timestamp(date)
    if ts not in scored.index:
        return NightScore(date=date, scored=False, threshold=model.threshold,
                          reason="not enough resting minutes at night")
    row = scored.loc[ts]
    value = row[f"s_{model.detector}"]
    if not bool(row["baseline_ready"]) or pd.isna(value):
        return NightScore(date=date, scored=False, baseline_ready=bool(row["baseline_ready"]),
                          threshold=model.threshold, reason="baseline still building")
    alert = bool(value >= model.threshold)
    return NightScore(date=date, scored=True, baseline_ready=True, score=round(float(value), 4),
                      threshold=model.threshold, alert=alert)


def _score_user(user_id: str) -> pd.DataFrame:
    hist = store.history(user_id)
    return model.score(hist) if not hist.empty else pd.DataFrame()


@app.get("/health")
def health():
    return {"status": "ok", "model_version": model.version, "detector": model.detector}


@app.post("/v1/users/{user_id}/days", response_model=NightScore)
def ingest_day(body: DayIn, user_id: str = PathParam(pattern=USER_ID_PATTERN)):
    hr = pd.DataFrame([{"timestamp": s.timestamp, "heartrate": s.bpm} for s in body.heart_rate])
    st = pd.DataFrame([{"timestamp": s.timestamp, "steps": s.steps} for s in body.steps],
                      columns=["timestamp", "steps"])
    feats = daily_features(hr, st)
    day = pd.Timestamp(body.date)
    if day not in feats.index:
        raise HTTPException(422, f"no heart rate samples fall on {body.date}")
    store.upsert_days(user_id, feats.loc[[day]])
    result = _night(_score_user(user_id), body.date)
    counters[("nights_scored_total",)] += int(result.scored)
    counters[("alerts_total",)] += int(result.alert)
    return result


@app.post("/v1/users/{user_id}/summaries", response_model=list[NightScore])
def ingest_summaries(body: SummariesIn, user_id: str = PathParam(pattern=USER_ID_PATTERN)):
    frame = pd.DataFrame([d.model_dump() for d in body.days])
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.set_index("date")[FEATURE_COLUMNS].astype(float)
    store.upsert_days(user_id, frame)
    scored = _score_user(user_id)
    out = [_night(scored, d.date) for d in body.days]
    counters[("nights_scored_total",)] += sum(r.scored for r in out)
    counters[("alerts_total",)] += sum(r.alert for r in out)
    return out


@app.get("/v1/users/{user_id}/scores", response_model=list[NightScore])
def user_scores(user_id: str = PathParam(pattern=USER_ID_PATTERN), limit: int = Query(60, ge=1, le=400)):
    hist = store.history(user_id)
    if hist.empty:
        raise HTTPException(404, "unknown user")
    scored = model.score(hist)
    dates = [d.date() for d in hist.index[-limit:]]
    return [_night(scored, d) for d in dates]


@app.delete("/v1/users/{user_id}")
def delete_user(user_id: str = PathParam(pattern=USER_ID_PATTERN)):
    return {"deleted_days": store.delete_user(user_id)}


@app.get("/v1/drift")
def drift(last_n: int = Query(2000, ge=1, le=50_000)):
    """Compare the most recently ingested days with the training reference."""
    recent = store.recent(last_n)
    if recent.empty:
        return {"status": "not_enough_data", "n_days": 0, "features": {}}
    values: dict[str, list] = {c: list(recent[c]) for c in FEATURE_COLUMNS}
    zs: dict[str, list] = {}
    for user_id in recent["user_id"].unique():
        scored = _score_user(user_id)
        keep = scored.index.isin(recent.loc[recent.user_id == user_id, "date"])
        for col in scored.columns:
            if col.startswith("z_"):
                zs.setdefault(col, []).extend(scored.loc[keep, col].tolist())
    values.update(zs)
    report = drift_report(model.reference, {k: np.asarray(v, dtype=float) for k, v in values.items()})
    for name, f in report["features"].items():
        if f["psi"] is not None:
            counters[("drift_psi", name)] = f["psi"]
    report["n_days"] = int(len(recent))
    return report


@app.get("/metrics")
def metrics():
    lines = []
    for key, value in sorted(counters.items(), key=lambda kv: str(kv[0])):
        name = key[0]
        if name == "http_requests_total":
            _, method, path, code = key
            lines.append(f'{name}{{method="{method}",path="{path}",code="{code}"}} {value}')
        elif name == "http_request_seconds_sum":
            _, method, path = key
            lines.append(f'{name}{{method="{method}",path="{path}"}} {value:.6f}')
        elif name == "drift_psi":
            lines.append(f'drift_psi{{feature="{key[1]}"}} {value}')
        else:
            lines.append(f"{name} {value}")
    return Response("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")
