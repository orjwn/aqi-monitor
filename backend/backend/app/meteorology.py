"""Archived ECMWF IFS estimates, separate from display-only weather."""

import httpx
import numpy as np
import pandas as pd
from .source import ROOT

WEATHER = ROOT / "data/ifs_2024.csv"
COLUMNS = ["temperature_2m", "relative_humidity_2m", "pressure_msl", "wind_speed_10m"]
LOCATION = dict(latitude=51.5225, longitude=-0.1546)
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"


def parse(data):
    if data["utc_offset_seconds"] != 0 or [
        data["hourly_units"][k] for k in COLUMNS
    ] != ["°C", "%", "hPa", "m/s"]:
        raise ValueError("Unexpected weather units")
    frame = pd.DataFrame(data["hourly"])
    frame.index = pd.to_datetime(frame.pop("time"), utc=True)
    return frame[COLUMNS]


def download(start, end):
    r = httpx.get(
        ARCHIVE,
        params=dict(
            **LOCATION,
            start_date=start,
            end_date=end,
            hourly=",".join(COLUMNS),
            wind_speed_unit="ms",
            models="ecmwf_ifs"
        ),
        timeout=25,
    )
    r.raise_for_status()
    return parse(r.json())


def aligned(index, live=False):
    times = index - pd.Timedelta(hours=12)
    raw = (
        download(times[0].date(), times[-1].date())
        if live
        else pd.read_csv(WEATHER, index_col="time", parse_dates=["time"])
    )
    frame = raw[COLUMNS].reindex(times)
    if not np.isfinite(frame.values).all():
        raise ValueError("Incomplete weather history")
    frame.index = index
    return frame


def standardise(frame, scale):
    return (
        ((frame[COLUMNS] - pd.Series(scale["mean"])) / pd.Series(scale["std"]))
        .loc[:, COLUMNS]
        .to_numpy(dtype="float32")
    )


if __name__ == "__main__":
    download("2023-12-31", "2024-12-31").to_csv(WEATHER, lineterminator="\n")
