import json

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from sklearn.metrics import r2_score

from app import main
from app.model import (
    FEATURES,
    Network,
    clean,
    features,
    forest_input,
    history,
    scaling,
    windows,
)
from app.source import RESULTS, snapshot

client = TestClient(main.app)
s = pd.Series(
    np.arange(300, dtype=float),
    index=pd.date_range("2024-03-24", periods=300, freq="h", tz="UTC"),
)


def test_alignment():
    dates, x, y = windows(s, (0, 1), 168, 216, 24)
    assert x.shape == (2, 168, 6)
    assert dates[0] == s.index[167]
    np.testing.assert_array_equal(x[0, :, 0], np.arange(168))
    np.testing.assert_array_equal(y, np.arange(168, 216).reshape(2, 24))
    assert forest_input(x)[0, 0] == 167
    assert Network()(torch.tensor(x)).shape == (2, 24)


def test_fold_isolation():
    altered = s.copy()
    altered.iloc[216:] += 5000

    def prepare(series):
        scale = scaling(series.iloc[:216])
        return windows(series, scale, 168, 216, 3)

    for a, b in zip(prepare(s), prepare(altered)):
        np.testing.assert_array_equal(a, b)
    test = windows(s, scaling(s.iloc[:216]), 216, 300, 24)
    assert test[2].min() == 216


def test_missing():
    d = s.copy()
    d.iloc[0] = -1
    d.iloc[190] = np.nan
    assert np.isnan(clean(d).iloc[0])
    assert list(features(d, (10, 2))[0, :2]) == [0, 1]
    assert windows(d, (10, 2), 168, 216, 24)[2].min() == 192
    with pytest.raises(ValueError):
        history(features(s.iloc[:168].mask(s.iloc[:168] < 13), (0, 1)))


def test_order_dst():
    assert FEATURES == [
        "pm2_5",
        "missing",
        "hour_sin",
        "hour_cos",
        "weekday",
        "weekend",
    ]
    x = features(s, (0, 1))
    np.testing.assert_allclose(x[169], [169, 0, 0.5, np.sqrt(3) / 2, 1, 1])
    assert x[191, 4:].tolist() == [0, 0]
    fall = pd.Series(
        [1, 2], index=pd.date_range("2024-10-27", periods=2, freq="h", tz="UTC")
    )
    np.testing.assert_array_equal(*features(fall, (0, 1))[:, 2:])


def payload():
    return [{"time": t.isoformat(), "pm2_5": v} for t, v in s.iloc[:168].items()]


@pytest.mark.parametrize("value", [-1, True, "1", None])
def test_bad_latest(value):
    rows = payload()
    rows[-1]["pm2_5"] = value
    assert client.post("/forecast", json={"observations": rows}).status_code == 422


def test_invalid_times():
    rows = payload()
    for time in [rows[1]["time"], "2024-03-24", "2099-01-01T00:00Z"]:
        rows[0]["time"] = time
        assert client.post("/forecast", json={"observations": rows}).status_code == 422
    assert client.post("/forecast", json={"observations": rows[1:]}).status_code == 422


def test_supplied():
    data = client.post("/forecast", json={"observations": payload()}).json()
    assert data["mode"] == "supplied"
    assert list(pd.to_datetime([r["time"] for r in data["forecast"]])) == list(
        s.index[168:192]
    )


def test_holdout_and_replay():
    rows = pd.read_csv(
        RESULTS / "test_predictions.csv", parse_dates=["target", "origin"]
    )
    assert rows.target.is_unique
    assert (rows.origin + pd.to_timedelta(rows.horizon, unit="h") == rows.target).all()
    raw = snapshot().pm2_5
    np.testing.assert_allclose(rows.actual, raw.loc[rows.target])
    np.testing.assert_allclose(rows.Persistence, raw.loc[rows.origin], atol=1e-5)
    np.testing.assert_allclose(rows.Hybrid, (rows.Forest + rows.LSTM) / 2, atol=1e-5)
    data = client.get("/forecast?mode=replay").json()
    assert data["units"] == "µg/m³"
    assert data["offline_test"]["r2"] == pytest.approx(
        r2_score(rows.actual, rows.Hybrid)
    )
    np.testing.assert_allclose(
        [p["pm2_5"] for p in data["forecast"]], rows.Hybrid.tail(24)
    )
    for key, values in json.loads((RESULTS / "evaluation_metrics.json").read_text())[
        "test"
    ]["models"].items():
        assert values["mae"] == pytest.approx((rows.actual - rows[key]).abs().mean())


def test_no_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "RESULTS", tmp_path)
    assert main.metrics("unknown") is None
    (tmp_path / "evaluation_metrics.json").write_text("{")
    assert main.metrics("unknown") is None


def test_mismatch():
    assert main.metrics("other-model") is None


def test_delayed_alignment():
    origins, x, y = windows(s, (0, 1), 216, 240, 24, 48)
    assert origins[0] == s.index[167]
    assert x[0, -1, 0] == 167
    assert y[0].tolist() == list(range(216, 240))


def test_live_next_day(monkeypatch):
    now = pd.Timestamp.now("UTC").floor("h")
    frame = snapshot().iloc[-168:].copy()
    frame.index = pd.date_range(end=now - pd.Timedelta(hours=48), periods=168, freq="h")
    monkeypatch.setattr(main, "station", lambda year: frame[frame.index.year == year])
    data = client.get("/forecast?mode=live").json()
    assert data["delay_hours"] == 48
    assert pd.Timestamp(data["origin"]) == frame.index[-1]
    assert pd.Timestamp(data["issue"]) == now
    assert pd.Timestamp(data["forecast"][0]["time"]) == now + pd.Timedelta(hours=1)
    assert pd.Timestamp(data["forecast"][-1]["time"]) == now + pd.Timedelta(hours=24)
    rows = pd.read_csv(RESULTS / "delayed/test_predictions.csv")
    assert data["offline_test"]["mae"] == pytest.approx(
        (rows.actual - rows.Hybrid).abs().mean()
    )


def test_live_failure(monkeypatch):
    def fail(year):
        raise TimeoutError("private details")

    monkeypatch.setattr(main, "station", fail)
    response = client.get("/forecast?mode=live")
    assert response.status_code == 503 and "private" not in response.text
    monkeypatch.setattr(main, "station", lambda year: snapshot().iloc[:1])
    assert client.get("/forecast?mode=live").status_code == 503
