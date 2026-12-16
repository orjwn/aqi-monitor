"""Run from backend/backend with uvicorn app.main:app."""

import hashlib
import json
import math
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Literal

import numpy as np
import joblib
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from .meteorology import aligned, standardise
from .weather import conditions, current_air
from .model import HISTORY, HOURS, features, history, predict
from .source import RESULTS, snapshot, station

torch.set_num_threads(1)
app = FastAPI(title="Marylebone Road PM2.5 portfolio prototype")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


app.get("/air")(current_air)
app.get("/weather")(conditions)


class Reading(BaseModel):
    model_config = ConfigDict(extra="forbid")
    time: AwareDatetime
    pm2_5: float | None = Field(strict=True, ge=0, allow_inf_nan=False)


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    observations: list[Reading] = Field(min_length=HISTORY, max_length=HISTORY)


class Point(BaseModel):
    time: datetime
    pm2_5: float = Field(ge=0, allow_inf_nan=False)


class Forecast(BaseModel):
    mode: Literal["live", "replay", "supplied"]
    origin: datetime
    issue: datetime
    delay_hours: int
    weather_history: bool = False
    observations: dict[str, float | None]
    forecast: list[Point] = Field(min_length=HOURS, max_length=HOURS)
    units: str = "µg/m³"
    offline_test: dict[str, float] | None


def directory(delay, weather=False):
    base = RESULTS / "delayed" if delay else RESULTS
    return base / "weather" if weather else base


@lru_cache(maxsize=4)
def artifacts(delay, weather=False):
    path = directory(delay, weather) / "model.joblib"
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        bundle = joblib.load(path)  # Trusted local training output only.
    except Exception as exc:
        raise HTTPException(
            503, "Model unavailable. Run training and restart the API."
        ) from exc
    return bundle, digest


def metrics(digest, delay=0, weather=False):
    try:
        report = json.loads(
            (directory(delay, weather) / "evaluation_metrics.json").read_text(
                encoding="utf8"
            )
        )
        if report["model_sha256"] != digest or report["test"]["evaluation_windows"] < 1:
            return None
        model = report["test"]["models"]["Hybrid"]
        values = {k: model[k] for k in ("mae", "rmse", "r2")}
        if (
            all(type(v) in (int, float) and math.isfinite(v) for v in values.values())
            and min(values["mae"], values["rmse"]) >= 0
            and values["r2"] <= 1
        ):
            return values
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def run(frame, mode, delay=0, weather=False):
    bundle, digest = artifacts(delay, weather)
    try:
        x = history(features(frame.pm2_5, bundle["scale"]))
    except ValueError as exc:
        raise HTTPException(422 if mode == "supplied" else 503, str(exc)) from exc
    if weather:
        try:
            raw = aligned(frame.index, live=mode == "live")
            x = np.column_stack((x, standardise(raw, bundle["weather_scale"])))
        except Exception as exc:
            raise HTTPException(
                503, "Weather history unavailable. Switch off weather inputs."
            ) from exc
    origin = frame.index[-1]
    values = predict(bundle, x[None])[0]
    issue = origin + timedelta(hours=delay)
    return Forecast(
        mode=mode,
        origin=origin,
        issue=issue,
        delay_hours=delay,
        weather_history=weather,
        offline_test=metrics(digest, delay, weather),
        observations={
            k: v if math.isfinite(v) and v >= 0 else None
            for k, v in frame.iloc[-1].items()
        },
        forecast=[
            Point(time=issue + timedelta(hours=i), pm2_5=v)
            for i, v in enumerate(values, 1)
        ],
    )


@app.post("/forecast")
def supplied(payload: Payload) -> Forecast:
    idx = pd.to_datetime([r.time for r in payload.observations], utc=True)
    if idx.max() > pd.Timestamp.now("UTC"):
        raise HTTPException(422, "Future readings are invalid")
    return run(
        pd.DataFrame({"pm2_5": [r.pm2_5 for r in payload.observations]}, index=idx),
        "supplied",
    )


@app.get("/forecast")
def forecast(mode: Literal["replay", "live"], weather: bool = False) -> Forecast:
    delay = 48 if mode == "live" else 0
    try:
        if mode == "replay":
            frame = snapshot().iloc[-HISTORY - HOURS : -HOURS]
        else:
            end = pd.Timestamp.now("UTC").floor("h") - pd.Timedelta(hours=delay)
            idx = pd.date_range(end=end, periods=HISTORY, freq="h")
            frame = pd.concat([station(year) for year in idx.year.unique()]).reindex(
                idx
            )
        frame = frame.mask(frame < 0)
    except Exception as exc:
        raise HTTPException(
            503, "Station data unavailable. Try historical replay."
        ) from exc
    if pd.isna(frame.pm2_5.iloc[-1]):
        raise HTTPException(
            503, "Required station hour unavailable. Try historical replay."
        )
    return run(frame, mode, delay, weather)
