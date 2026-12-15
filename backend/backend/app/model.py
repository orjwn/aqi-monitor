"""Shared hourly feature contract and direct 24-output models."""

import numpy as np
import pandas as pd
import torch
from torch import nn

HISTORY, HOURS = 168, 24
FEATURES = ["pm2_5", "missing", "hour_sin", "hour_cos", "weekday", "weekend"]
LAGS = [0, 1, 2, 3, 5, 11, 23, 47, 71, 167]


def clean(series):
    idx = series.index
    if (
        idx.tz is None
        or not idx.equals(pd.date_range(idx[0], periods=len(idx), freq="h"))
        or idx[0] != idx[0].tz_convert("UTC").floor("h")
    ):
        raise ValueError("Expected consecutive timezone-aware hours")
    return series.where(np.isfinite(series) & (series >= 0))


def scaling(series):
    valid = clean(series)
    if not valid.std() > 0:
        raise ValueError("Insufficient training variation")
    return float(valid.mean()), float(valid.std())


def features(series, scale):
    pm = clean(series)
    local = pm.index.tz_convert("Europe/London")
    angle = local.hour * np.pi / 12
    z = (pm - scale[0]) / scale[1]
    return pd.DataFrame(
        dict(
            pm2_5=z.fillna(0),
            missing=pm.isna(),
            hour_sin=np.sin(angle),
            hour_cos=np.cos(angle),
            weekday=local.weekday / 6,
            weekend=local.weekday >= 5,
        ),
        index=pm.index,
    )[FEATURES].to_numpy(dtype="float32")


def history(x):
    if x.shape != (HISTORY, len(FEATURES)) or x[-1, 1] or x[:, 1].sum() > 12:
        raise ValueError(
            "Need a valid latest hour and 156 valid observations in seven days"
        )
    return x


def windows(series, scale, start, stop, stride, delay=0, weather=None):
    """start and stop bound target rows only. Context may precede start."""
    x = features(series, scale)
    y = clean(series).to_numpy()
    origins, inputs, targets = [], [], []
    for i in range(max(HISTORY + delay, start), stop - HOURS + 1, stride):
        target = y[i : i + HOURS]
        if not np.isfinite(target).all():
            continue
        try:
            end = i - delay
            seq = history(x[end - HISTORY : end])
        except ValueError:
            continue
        if weather is not None:
            seq = np.column_stack((seq, weather[end - HISTORY : end]))
        origins.append(series.index[end - 1])
        inputs.append(seq)
        targets.append(target)
    if not origins:
        raise ValueError("No complete forecast windows")
    return pd.DatetimeIndex(origins), np.stack(inputs), np.stack(targets)


def forest_input(x):
    return x[:, [-1 - lag for lag in LAGS]].reshape(len(x), -1)


class Network(nn.Module):
    def __init__(self, channels=len(FEATURES)):
        super().__init__()
        self.memory = nn.LSTM(channels, 24, batch_first=True)
        self.head = nn.Linear(24, HOURS)

    def forward(self, x):
        _, (hidden, _) = self.memory(x)
        return self.head(hidden[-1])


@torch.inference_mode()
def predict(bundle, x, method="Hybrid"):
    mean, std = bundle["scale"]
    if method == "Persistence":
        return np.repeat(x[:, -1, :1].astype(float) * std + mean, HOURS, axis=1)
    if method in ("Forest", "Hybrid"):
        rf = bundle["rf"].predict(forest_input(x))
        if method == "Forest":
            return rf
    net = (bundle["net"](torch.from_numpy(x)).numpy() * std + mean).clip(0)
    return net if method == "LSTM" else (net + rf) / 2
