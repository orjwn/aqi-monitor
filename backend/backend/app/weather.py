"""Display-only conditions. No credentials are sent to the browser."""

import os
import time
from datetime import datetime, timezone
from threading import Lock

import httpx
from dotenv import dotenv_values
from fastapi import HTTPException
from pydantic import BaseModel, Field

from .meteorology import LOCATION, COLUMNS
from .source import ROOT


class Conditions(BaseModel):
    time: datetime
    temperature: float = Field(ge=-100, le=70)
    humidity: float = Field(ge=0, le=100)
    pressure: float = Field(ge=800, le=1150)
    wind: float = Field(ge=0, le=150)


class Weather(BaseModel):
    provider: str
    current: Conditions
    forecast: list[Conditions] = Field(min_length=1, max_length=8)
    fallback: bool = False


def openweather(key):
    params = dict(
        lat=LOCATION["latitude"], lon=LOCATION["longitude"], units="metric", appid=key
    )

    def fetch(endpoint):
        response = httpx.get(
            "https://api.openweathermap.org/data/2.5/" + endpoint,
            params=params,
            timeout=6,
        )
        response.raise_for_status()
        return response.json()

    def point(row):
        main = row["main"]
        return Conditions(
            time=row["dt"],
            temperature=main["temp"],
            humidity=main["humidity"],
            pressure=main["pressure"],
            wind=row["wind"]["speed"],
        )

    now = datetime.now(timezone.utc).timestamp()
    return Weather(
        provider="OpenWeatherMap",
        current=point(fetch("weather")),
        forecast=[point(r) for r in fetch("forecast")["list"] if r["dt"] > now][:8],
    )


def meteo():
    fields = ",".join(COLUMNS)
    response = httpx.get(
        "https://api.open-meteo.com/v1/forecast",
        params=dict(
            **LOCATION,
            current=fields,
            hourly=fields,
            timeformat="unixtime",
            forecast_days=2,
            wind_speed_unit="ms"
        ),
        timeout=10,
    )
    response.raise_for_status()
    data = response.json()

    def point(r):
        return Conditions(
            time=r["time"],
            temperature=r[COLUMNS[0]],
            humidity=r[COLUMNS[1]],
            pressure=r[COLUMNS[2]],
            wind=r[COLUMNS[3]],
        )

    hourly = data["hourly"]
    now = datetime.now(timezone.utc).timestamp()
    return Weather(
        provider="Open-Meteo",
        current=point(data["current"]),
        forecast=[
            point({k: v[i] for k, v in hourly.items()})
            for i, t in enumerate(hourly["time"])
            if t > now and t % 10800 == 0
        ][:8],
    )


_lock = Lock()
_cache = None


def conditions() -> Weather:
    global _cache
    path = ROOT / ".env"
    stamp = path.stat().st_mtime_ns if path.exists() else None
    with _lock:
        if _cache and _cache[0] == stamp and time.monotonic() < _cache[1]:
            return _cache[2]
        key = os.getenv("OPENWEATHER_API_KEY") or dotenv_values(
            path, interpolate=False
        ).get("OPENWEATHER_API_KEY")
        result = None
        if key:
            try:
                result = openweather(key.strip())
            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                # Never log the URL, which contains the provider key.
                pass
        if result is None:
            try:
                result = meteo()
                result.fallback = bool(key)
            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                raise HTTPException(503, "Weather unavailable") from None
        _cache = (stamp, time.monotonic() + 600, result)
        return result


class AirEstimate(BaseModel):
    time: datetime
    pm2_5: float = Field(ge=0, allow_inf_nan=False)
    pm10: float = Field(ge=0, allow_inf_nan=False)
    no2: float = Field(ge=0, allow_inf_nan=False)
    o3: float = Field(ge=0, allow_inf_nan=False)


_air_lock = Lock()
_air_cache = None


def current_air() -> AirEstimate:
    """Current OpenWeather estimates never replace MY1 model inputs."""
    global _air_cache
    with _air_lock:
        if _air_cache and time.monotonic() < _air_cache[0]:
            return _air_cache[1]
        key = os.getenv("OPENWEATHER_API_KEY") or dotenv_values(
            ROOT / ".env", interpolate=False
        ).get("OPENWEATHER_API_KEY")
        if not key:
            raise HTTPException(503, "Current air estimates require OpenWeatherMap")
        try:
            response = httpx.get(
                "https://api.openweathermap.org/data/2.5/air_pollution",
                params=dict(lat=LOCATION["latitude"], lon=LOCATION["longitude"], appid=key.strip()),
                timeout=8,
            )
            response.raise_for_status()
            row = response.json()["list"][0]
            point = AirEstimate(time=row["dt"], **row["components"])
            age = time.time() - point.time.timestamp()
            if not -300 <= age < 3600:
                raise ValueError("Stale provider estimate")
        except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError):
            raise HTTPException(503, "Current air estimates unavailable") from None
        _air_cache = (time.monotonic() + min(600, 3600-age), point)
        return point
