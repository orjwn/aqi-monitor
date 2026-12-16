"""Check saved evidence without network calls, model loading or retraining."""

import argparse
import xml.etree.ElementTree as ET
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = [ROOT / "README.md", ROOT / "docs/ACHIEVEMENT_BANK.md"]
MODELS = ["Persistence", "Forest", "LSTM", "Hybrid"]


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_summary(name, expected):
    path = ROOT / "data" / name
    if not path.exists():
        path = ROOT / "backend/backend" / name
    data = pd.read_csv(path)
    times = pd.to_datetime(data.iloc[:, 0])
    missing = data.isna().sum()
    stats = dict(
        rows=len(data),
        columns=len(data.columns),
        non_time_columns=len(data.columns) - 1,
        start=str(times.min()),
        end=str(times.max()),
        duplicate_rows=data.duplicated().sum(),
        duplicate_times=times.duplicated().sum(),
        missing=missing.sum(),
        missing_by_column=missing[missing > 0].to_dict(),
        absent_hours=len(
            pd.date_range(times.min(), times.max(), freq="h").difference(times)
        ),
    )
    if "negative_pm25" in expected:
        stats["negative_pm25"] = (data.pm2_5 < 0).sum()
    for key, value in stats.items():
        assert value == expected[key], (name, key, value, expected[key])


def check_run(folder, station, delay, weather):
    config = load(folder / "config.json")
    report = load(folder / "evaluation_metrics.json")
    test = report["test"]
    assert digest(folder / "model.joblib") == report["model_sha256"]
    assert digest(ROOT / "data/MY1_2024.csv") == config["sha256"]
    assert config["delay_hours"] == delay
    assert (config["history"], config["outputs"], config["hidden"]) == (168, 24, 24)
    assert len(config["features"]) == (10 if weather else 6)
    assert len(config["lags"]) == 10 and config["forest"]["n_estimators"] == 64
    if weather:
        assert digest(ROOT / "data/ifs_2024.csv") == config["weather_sha256"]
        assert config["weather_lag_hours"] == 12
    for name, summary in load(folder / "dataset_summary.json").items():
        check_summary(name, summary)
    assert len(report["validation"]) == 3
    for month, fold in zip((5, 7, 9, 11), [*report["validation"], test]):
        start = pd.Timestamp(f"2024-{month:02}-01", tz="UTC")
        assert pd.Timestamp(fold["evaluation_start"]) == start
        assert pd.Timestamp(fold["train_end"]) == start - pd.Timedelta(hours=delay + 1)
        assert pd.Timestamp(fold["evaluation_end"]) == start + pd.DateOffset(
            months=2
        ) - pd.Timedelta(hours=1)
    rows = pd.read_csv(
        folder / "test_predictions.csv", parse_dates=["target", "origin", "issue"]
    )
    assert rows.target.is_unique and len(rows) == 24 * test["evaluation_windows"]
    assert rows.target.between(
        pd.Timestamp(test["evaluation_start"]), pd.Timestamp(test["evaluation_end"])
    ).all()
    assert (rows.issue == rows.origin + pd.Timedelta(hours=delay)).all()
    assert (rows.target == rows.issue + pd.to_timedelta(rows.horizon, unit="h")).all()
    np.testing.assert_array_equal(rows.actual, station.loc[rows.target])
    np.testing.assert_array_equal(rows.Persistence, station.loc[rows.origin])
    np.testing.assert_allclose(rows.Hybrid, (rows.Forest + rows.LSTM) / 2, atol=1e-5)
    table = pd.read_csv(folder / "model_comparison.csv", index_col="model")
    assert list(table.index) == MODELS
    for model in MODELS:
        saved = test["models"][model]
        for key in ("mae", "rmse", "r2", "train_s", "inference_ms"):
            np.testing.assert_allclose(table.loc[model, key], saved[key])
        change = 100 * (saved["mae"] / table.loc["Persistence", "mae"] - 1)
        np.testing.assert_allclose(
            table.loc[model, "mae_change_pct"], change, atol=1e-10
        )
        for lead in range(25):
            group = rows if not lead else rows[rows.horizon == lead]
            values = saved if not lead else saved["horizons"][str(lead)]
            error = group.actual - group[model]
            r2 = (
                1 - error.dot(error) / ((group.actual - group.actual.mean()) ** 2).sum()
            )
            # CSV export rounds the network's float32 predictions.
            np.testing.assert_allclose(
                [
                    error.abs().mean(),
                    np.sqrt((error**2).groupby(group.horizon).mean()).mean(),
                    r2,
                ],
                [values[k] for k in ("mae", "rmse", "r2")],
                atol=1e-6,
                err_msg=f"{folder} {model} lead {lead}",
            )
    print(folder.relative_to(ROOT), len(rows), "targets verified")
    return table, test


def check_docs():
    station = pd.read_csv(
        ROOT / "data/MY1_2024.csv", index_col="date", parse_dates=["date"]
    ).pm2_5
    expected = []
    validation = load(RESULTS / "evaluation_metrics.json")["validation"]
    for fold in validation:
        assert min(MODELS, key=lambda name: fold["models"][name]["mae"]) == "Hybrid"
    scores = [f"{fold['models']['Hybrid']['mae']:.3f}" for fold in validation]
    assert f"{scores[0]}, {scores[1]} and {scores[2]}" in DOCS[1].read_text(
        encoding="utf8"
    )
    assert (station >= 0).sum() == 8292
    assert len(station) == 8784 and station.isna().sum() == 473
    assert len(pd.read_csv(ROOT / "data/ifs_2024.csv")) == 8808
    for label, delay, folder in [
        ("Immediate", 0, RESULTS),
        ("48h delay", 48, RESULTS / "delayed"),
    ]:
        base, test = check_run(folder, station, delay, False)
        extra, _ = check_run(folder / "weather", station, delay, True)
        count = 24 * test["evaluation_windows"]
        assert count == (1008 if delay else 1056)
        assert test["train_windows"] == (1478 if delay else 1566)
        assert (extra.mae.iloc[1:] > base.mae.iloc[1:]).all()
        for name, row in base.iterrows():
            numbers = [
                f"{v:.3f}"
                for v in row[["mae", "rmse", "r2", "train_s", "inference_ms"]]
            ]
            reduction = "—" if name == "Persistence" else f"{-row.mae_change_pct:.2f}%"
            expected.append([name, *numbers, reduction])
            leads = test["models"][name]["horizons"]
            expected.append(
                [
                    label,
                    name,
                    *[f"{leads[h]['mae']:.3f}" for h in ("1", "6", "12", "24")],
                ]
            )
            if name != "Persistence":
                expected.append(
                    [
                        label,
                        f"{count:,}",
                        name,
                        numbers[0],
                        f"{extra.loc[name,'mae']:.3f}",
                    ]
                )
    for path in DOCS:
        text = path.read_text(encoding="utf8")
        for cells in expected:
            line = "| " + " | ".join(cells) + " |"
            assert line in text.splitlines(), (path, line)
        for target in re.findall(r"\]\(([^)]+)\)", text):
            if "://" not in target and not target.startswith("#"):
                assert (path.parent / target.split("#")[0]).exists(), (path, target)
        print(path.name, "comparison tables and local links verified")


def check_tests(junit):
    record = (RESULTS / "tests.txt").read_text(encoding="utf8")
    passed = int(re.search(r"^Passed: (\d+)$", record, re.MULTILINE)[1])
    assert f"{passed} automated tests passed locally" in DOCS[0].read_text(
        encoding="utf8"
    )
    bank = DOCS[1].read_text(encoding="utf8")
    assert f"{passed} collected, {passed} passed, 0 failed, 0 skipped" in bank
    assert f"{passed} passing automated tests" in bank
    if junit:
        cases = ET.parse(junit).findall(".//testcase")
        assert len(cases) == passed, "Update the local test record and both documents"
        assert all(
            case.find(tag) is None
            for case in cases
            for tag in ("skipped", "failure", "error")
        )
    print("Test counts agree with", "JUnit and docs" if junit else "docs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--junit",
        type=Path,
        help="Compare a fresh pytest XML report with the recorded run",
    )
    check_docs()
    check_tests(parser.parse_args().junit)
