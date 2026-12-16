import numpy as np
import pandas as pd
import pytest
import httpx
from fastapi.testclient import TestClient
from app import weather, meteorology, main
from app.source import RESULTS, snapshot

client = TestClient(main.app)


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setattr(weather, "_cache", None)
    monkeypatch.setenv("OPENWEATHER_API_KEY", "test-placeholder")
    calls = []

    def get(url, params, timeout):
        calls.append(url)
        assert params["units"] == "metric"
        now = int(weather.datetime.now(weather.timezone.utc).timestamp())
        row = dict(
            dt=now, main=dict(temp=10, humidity=77, pressure=1005), wind=dict(speed=4)
        )
        payload = (
            row
            if url.endswith("/weather")
            else {"list": [dict(row, dt=now + 10800 * i) for i in range(10)]}
        )
        return httpx.Response(200, json=payload, request=httpx.Request("GET", url))

    monkeypatch.setattr(weather.httpx, "get", get)
    return calls


def test_provider_cache(provider):
    first = client.get("/weather")
    assert first.json()["provider"] == "OpenWeatherMap"
    assert len(first.json()["forecast"]) == 8
    assert "test-placeholder" not in first.text
    assert first.json() == client.get("/weather").json()
    assert len(provider) == 2


def test_fallback(provider, monkeypatch):
    result = weather.openweather("test-placeholder")
    result.provider = "Open-Meteo"

    def fail(*args):
        raise httpx.ConnectError("test-placeholder")

    monkeypatch.setattr(weather, "openweather", fail)
    monkeypatch.setattr(weather, "meteo", lambda: result)
    assert client.get("/weather").json()["fallback"]
    monkeypatch.setattr(weather, "_cache", None)
    monkeypatch.setattr(weather, "meteo", fail)
    response = client.get("/weather")
    assert response.status_code == 503 and "test-placeholder" not in response.text


def test_weather_cutoff():
    index = snapshot().index[:168]
    raw = pd.read_csv(meteorology.WEATHER, index_col="time", parse_dates=["time"])
    frame = meteorology.aligned(index)
    np.testing.assert_allclose(
        frame.values, raw.loc[index - pd.Timedelta(hours=12)].values
    )
    assert frame.columns.tolist() == meteorology.COLUMNS


@pytest.mark.parametrize("folder", [RESULTS, RESULTS / "delayed"])
def test_matched_weather_holdout(folder):
    control = pd.read_csv(folder / "test_predictions.csv")
    extra = pd.read_csv(folder / "weather/test_predictions.csv")
    keys = ["origin", "target", "actual", "horizon", "Persistence"]
    pd.testing.assert_frame_equal(control[keys], extra[keys])
    if folder == RESULTS:
        response = client.get("/forecast?mode=replay&weather=true").json()
        assert response["weather_history"]
        assert response["offline_test"]["mae"] == pytest.approx(
            (extra.actual - extra.Hybrid).abs().mean()
        )
        np.testing.assert_allclose(
            [p["pm2_5"] for p in response["forecast"]], extra.Hybrid.tail(24)
        )


def test_missing_weather_history(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError()

    monkeypatch.setattr(main, "aligned", fail)
    assert client.get("/forecast?mode=replay&weather=true").status_code == 503
    assert client.get("/forecast?mode=replay").status_code == 200


@pytest.mark.parametrize("age, expected", [(60, 200), (7200, 503)])
def test_air_freshness(monkeypatch, age, expected):
    monkeypatch.setenv("OPENWEATHER_API_KEY", "test-placeholder")
    monkeypatch.setattr(weather, "_air_cache", None)
    def fetch(url, **kwargs):
        row = {"dt": int(weather.time.time()) - age,
               "components": dict(pm2_5=2, pm10=5, no2=4, o3=71)}
        return httpx.Response(200,json={"list":[row]},request=httpx.Request("GET",url))
    monkeypatch.setattr(weather.httpx, "get", fetch)
    response = client.get("/air")
    assert response.status_code == expected
    assert "test-placeholder" not in response.text
