"""Defra AURN openair extract. Keep the station timestamp in GMT."""

from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pandas as pd
import pyreadr

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/MY1_2024.csv"
RESULTS = ROOT / "results"
URL = "https://uk-air.defra.gov.uk/openair/R_data/MY1_{}.RData"


def station(year, source=None):
    with TemporaryDirectory() as folder:
        if source is None:
            response = httpx.get(URL.format(year), timeout=30, follow_redirects=True)
            response.raise_for_status()
            source = Path(folder) / "station.RData"
            source.write_bytes(response.content)
        raw = pyreadr.read_r(str(source))[f"MY1_{year}"]
    if not raw.code.eq("MY1").all():
        raise ValueError("Unexpected station")
    frame = raw.rename(
        columns={"PM2.5": "pm2_5", "PM10": "pm10", "NO2": "no2", "O3": "o3"}
    )
    frame.index = pd.to_datetime(raw.date, utc=True)
    return frame[["pm2_5", "pm10", "no2", "o3"]].sort_index().asfreq("h")


def snapshot():
    return pd.read_csv(DATA, index_col="date", parse_dates=["date"])


if __name__ == "__main__":
    station(2024).to_csv(DATA, lineterminator="\n")
