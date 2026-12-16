"""Run expanding validation and a single chronological holdout."""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from time import perf_counter

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from app.model import (
    FEATURES,
    HISTORY,
    HOURS,
    LAGS,
    Network,
    forest_input,
    predict,
    scaling,
    windows,
)
from app.source import DATA, RESULTS as BASE, ROOT, URL, snapshot

from app.meteorology import WEATHER, COLUMNS, aligned, standardise

WEATHER_RUN = False
RESULTS = BASE
DELAY = 0
METHODS = ["Persistence", "Forest", "LSTM", "Hybrid"]
SEED = 42
RF = dict(n_estimators=64, min_samples_leaf=6, max_features=0.6, random_state=SEED)
EPOCHS = 12
BATCH = 128
LR = 0.005


def save(name, obj):
    (RESULTS / name).write_text(
        json.dumps(obj, indent=2, allow_nan=False, default=str), encoding="utf8"
    )


def summary(df):
    dates = pd.to_datetime(df.iloc[:, 0])
    return dict(
        rows=len(df),
        columns=len(df.columns),
        non_time_columns=len(df.columns) - 1,
        start=dates.min(),
        end=dates.max(),
        duplicate_rows=int(df.duplicated().sum()),
        duplicate_times=int(dates.duplicated().sum()),
        missing=int(df.isna().sum().sum()),
        missing_by_column=df.isna().sum().loc[lambda s: s > 0].to_dict(),
        absent_hours=len(
            pd.date_range(dates.min(), dates.max(), freq="h").difference(dates)
        ),
    )


def fit(x, y, scale):
    torch.manual_seed(SEED)
    start = perf_counter()
    rf = RandomForestRegressor(**RF).fit(forest_input(x), y)
    mid = perf_counter()
    net = Network(x.shape[2])
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    a = torch.from_numpy(x)
    b = torch.tensor((y - scale[0]) / scale[1], dtype=torch.float32)
    for _ in range(EPOCHS):
        for ids in torch.randperm(len(x)).split(BATCH):
            optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(net(a[ids]), b[ids])
            loss.backward()
            optimizer.step()
    end = perf_counter()
    return dict(rf=rf, net=net.eval(), scale=scale), [
        0,
        mid - start,
        end - mid,
        end - start,
    ]


def score(y, p):
    return dict(
        mae=mean_absolute_error(y, p),
        rmse=root_mean_squared_error(y, p),
        r2=r2_score(y.ravel(), p.ravel()),
    )


def evaluate(series, cut, end):
    fit_end = cut - DELAY
    scale = scaling(series.iloc[:fit_end])
    extra = None
    weather_scale = None
    if WEATHER_RUN:
        frame = aligned(series.index[:end])
        weather_scale = dict(
            mean=frame.iloc[:fit_end].mean().to_dict(),
            std=frame.iloc[:fit_end].std().to_dict(),
        )
        extra = standardise(frame, weather_scale)
    _, train, labels = windows(
        series.iloc[:fit_end], scale, HISTORY, fit_end, 3, DELAY, extra
    )
    dates, x, y = windows(series.iloc[:end], scale, cut, end, HOURS, DELAY, extra)
    bundle, times = fit(train, labels, scale)
    if WEATHER_RUN:
        bundle["weather_scale"] = weather_scale
    print(cut, len(train), len(x), flush=True)
    report = dict(
        weather_scale=weather_scale,
        training_hours=fit_end,
        train_windows=len(train),
        evaluation_windows=len(x),
        train_end=series.index[fit_end - 1],
        evaluation_start=series.index[cut],
        evaluation_end=series.index[end - 1],
        scale=scale,
        models={},
    )
    rows = pd.DataFrame(
        dict(
            origin=dates.repeat(HOURS),
            horizon=np.tile(np.arange(1, 25), len(x)),
            actual=y.ravel(),
        )
    )
    rows["issue"] = rows.origin + pd.Timedelta(hours=DELAY)
    rows["target"] = rows.issue + pd.to_timedelta(rows.horizon, unit="h")
    for method, duration in zip(METHODS, times):
        predict(bundle, x[:1], method)
        start = perf_counter()
        p = np.vstack([predict(bundle, sample[None], method) for sample in x])
        ms = 1000 * (perf_counter() - start) / len(x)
        # Preserve exact sensor precision after timing float32 model inputs.
        if method == "Persistence":
            p = np.repeat(series.loc[dates].to_numpy()[:, None], HOURS, axis=1)
        rows[method] = p.ravel()
        report["models"][method] = dict(
            **score(y, p),
            train_s=duration,
            inference_ms=ms,
            horizons={i + 1: score(y[:, i], p[:, i]) for i in range(HOURS)},
        )
    return report, rows, bundle


def plots(rows, table, models):
    def finish(name, unit):
        plt.ylabel(unit)
        plt.tight_layout()
        plt.savefig(RESULTS / (name + ".png"), dpi=150)
        plt.close()

    rows.set_index("target")[["actual"] + METHODS].iloc[:120].asfreq("h").plot(
        figsize=(11, 4), title="First five scored days · UTC"
    )
    finish("actual_vs_predicted", "PM₂.₅ (µg/m³)")
    table[["mae", "rmse"]].plot.bar(rot=0, title="Held-out errors · all leads")
    finish("comparison", "µg/m³")
    pd.DataFrame(
        {m: {h: v["mae"] for h, v in models[m]["horizons"].items()} for m in METHODS}
    ).plot(xlabel="Hours ahead", title="Held-out absolute error")
    finish("horizons", "MAE (µg/m³)")


def main():
    RESULTS.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    frame = snapshot()
    s = frame.pm2_5
    audit = {
        p.name: summary(pd.read_csv(p))
        for p in sorted((ROOT / "backend/backend").glob("*.csv"))
    }
    audit[DATA.name] = dict(
        **summary(frame.reset_index()),
        negative_pm25=int((s < 0).sum()),
        source=URL.format(2024),
    )
    if WEATHER_RUN:
        audit[WEATHER.name] = summary(pd.read_csv(WEATHER))
    save("dataset_summary.json", audit)
    config = dict(
        delay_hours=DELAY,
        max_missing_history=12,
        hybrid_weights=[0.5, 0.5],
        loss="MSE",
        seed=SEED,
        forest=RF,
        lags=LAGS,
        features=FEATURES + (COLUMNS if WEATHER_RUN else []),
        history=HISTORY,
        outputs=HOURS,
        epochs=EPOCHS,
        batch=BATCH,
        optimizer="Adam",
        learning_rate=LR,
        hidden=24,
        training_stride=3,
        scoring_stride=24,
        threads=1,
        platform=platform.platform(),
        python=platform.python_version(),
        packages={
            k: version(k)
            for k in [
                "numpy",
                "torch",
                "pandas",
                "scikit-learn",
                "matplotlib",
                "joblib",
                "tzdata",
            ]
        },
        sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
    )
    if WEATHER_RUN:
        config.update(
            weather_lag_hours=12,
            weather_sha256=hashlib.sha256(WEATHER.read_bytes()).hexdigest(),
        )
    save("config.json", config)
    cuts = [
        s.index.get_loc(pd.Timestamp(f"2024-{month:02}-01", tz="UTC"))
        for month in (5, 7, 9, 11)
    ] + [len(s)]
    validation = [evaluate(s, a, b)[0] for a, b in zip(cuts[:3], cuts[1:4])]
    test, rows, bundle = evaluate(s, cuts[-2], cuts[-1])
    models = test["models"]
    table = pd.DataFrame(models).T.drop(columns="horizons").astype(float)
    table["mae_change_pct"] = (table.mae / table.mae.Persistence - 1) * 100
    print(table)
    table.to_csv(RESULTS / "model_comparison.csv", index_label="model")
    rows.to_csv(RESULTS / "test_predictions.csv", index=False)
    plots(rows, table, models)
    path = RESULTS / "model.joblib"
    joblib.dump(bundle, path, compress=3)
    save(
        "evaluation_metrics.json",
        dict(
            validation=validation,
            test=test,
            model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            units=dict(
                mae="µg/m³",
                rmse="µg/m³",
                r2="dimensionless",
                train_s="seconds",
                inference_ms="ms per forecast",
            ),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--delayed", action="store_true", help="Allow 48 hours for publication"
    )
    parser.add_argument("--weather", action="store_true")
    args = parser.parse_args()
    if args.delayed:
        DELAY = 48
        RESULTS = BASE / "delayed"
    if args.weather:
        WEATHER_RUN = True
        RESULTS = RESULTS / "weather"
    main()
