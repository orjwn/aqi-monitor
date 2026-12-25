![London Air Monitor — Time series forecasting](docs/oa-cover.svg)

# London Air Monitor

![FastAPI · React · PyTorch](docs/oa-stack.svg)

[View CI runs](https://github.com/orjwn/aqi-monitor/actions/workflows/ci.yml)

**Current air quality, local weather and 24-hour PM₂.₅ forecasts for Marylebone Road, London.** This portfolio prototype combines a FastAPI backend, a React and Chart.js dashboard, and Random Forest and LSTM models.

[Run locally](#run-on-windows) · [Weather setup](#optional-weather-integration) · [Model results](#what-the-experiment-found) · [Mobile view](docs/live-mobile.png)

![Live dashboard showing OpenWeatherMap estimates, London weather and the model’s next 24 hourly PM₂.₅ forecasts](docs/live-dashboard.png)

*Snapshot from live mode on 16 December 2026. The running app refreshes weather and pollutant estimates every ten minutes and requests a new PM₂.₅ forecast every hour.*

## Reading the results

The dashboard serves the hybrid forecast. In the 48-hour delay experiment, the LSTM alone had the lowest mean absolute error. The comparison below shows how that ranking changes when recent readings are available.

## What the dashboard shows

| View | Source and timing |
|---|---|
| Current air quality | [OpenWeatherMap](https://openweathermap.org/api/air-pollution) estimates PM₂.₅, PM₁₀, NO₂ and ozone in µg/m³. If fresh estimates are unavailable, the cards show dated Defra readings when available. |
| London weather | OpenWeatherMap supplies temperature, humidity, wind speed, pressure and three-hourly forecasts. Open-Meteo provides a key-free fallback. |
| Next 24 hours | The hybrid model forecasts hourly PM₂.₅ using seven days of Defra station readings ending 48 hours before issue. The delay accommodates archive publication. |
| Historical accuracy | The scorecard shows test results from November–December 2024. Live accuracy has yet to be measured. |

Live mode opens by default. Choose **Replay 31 December 2024** to reproduce a saved test day. The weather panel stays current in both modes.

## Results at a glance

- **8,784 station hours** from Defra and **8,808 weather hours** from the Open-Meteo archive, including an extra day of weather context.
- **15.07% lower MAE than persistence** for the hybrid in the simulated 48-hour delay test across 1,008 targets.
- **Weather inputs increased error** in both experiments. The dashboard keeps the better-performing hybrid without weather as its default and offers the weather version for comparison.
- **[24 automated tests passed locally](results/tests.txt)** across forecasting, validation and provider handling.

The original university project integrated external APIs, machine learning and a dashboard. The AI-assisted follow-up added the station dataset, aligned the forecast targets and evaluated the models. All reported results come from that follow-up. [Hourly test predictions](results/test_predictions.csv)

## What the experiment found

The hybrid achieved the lowest validation MAE in all three immediate-history folds, scoring 4.024, 3.440 and 4.101 µg/m³ respectively. The forest narrowly led on the final test, by 0.008 µg/m³ versus the hybrid. That gap is too small to claim reliable superiority on this short sample. The dashboard retains the hybrid to demonstrate the original design.

### Immediate history · November and December 2024

44 complete UTC days, 1,056 unique hourly targets. MAE and RMSE are in µg/m³. Overall RMSE averages the 24 lead-specific RMSEs. R² is dimensionless and pooled over all target hours. Reduction compares MAE with persistence on the same targets.

| Method | MAE | RMSE | R² | Fit s | Mean ms | MAE reduction |
|---|---:|---:|---:|---:|---:|---:|
| Persistence | 5.421 | 7.142 | 0.180 | 0.000 | 0.013 | — |
| Forest | 4.979 | 6.499 | 0.316 | 0.743 | 1.938 | 8.16% |
| LSTM | 5.042 | 6.780 | 0.253 | 4.023 | 0.260 | 7.00% |
| Hybrid | 4.987 | 6.576 | 0.297 | 4.766 | 2.621 | 8.02% |

### Allowing two days for data publication

The live route uses an independently fitted model because the public archive can lag. It takes readings ending 48 hours before the issue hour and predicts hours 1–24 after issue (49–72 after observation). This second test includes 42 days and 1,008 targets. The LSTM had the lowest MAE. The forest had the lowest RMSE. The two tables cover different eligible days, so their difference cannot isolate the cost of delay.

| Method | MAE | RMSE | R² | Fit s | Mean ms | MAE reduction |
|---|---:|---:|---:|---:|---:|---:|
| Persistence | 7.026 | 9.158 | -0.293 | 0.000 | 0.012 | — |
| Forest | 6.086 | 7.677 | 0.095 | 0.725 | 1.841 | 13.37% |
| LSTM | 5.886 | 7.818 | 0.059 | 3.937 | 0.302 | 16.23% |
| Hybrid | 5.967 | 7.695 | 0.089 | 4.662 | 2.294 | 15.07% |

Training time measures each final CPU fit. Hybrid training adds the two component times. Mean inference time measures one warmed 24-value prediction at a time, excluding network, loading and feature preparation. Wall times vary with machine load. Neither test measures live accuracy.

### MAE by hours after issue · µg/m³

| History | Method | +1 | +6 | +12 | +24 |
|---|---|---:|---:|---:|---:|
| Immediate | Persistence | 3.386 | 5.432 | 5.545 | 6.636 |
| Immediate | Forest | 3.289 | 4.776 | 4.417 | 5.829 |
| Immediate | LSTM | 3.351 | 4.846 | 4.726 | 5.717 |
| Immediate | Hybrid | 3.215 | 4.796 | 4.542 | 5.767 |
| 48h delay | Persistence | 7.643 | 6.810 | 5.929 | 8.071 |
| 48h delay | Forest | 6.295 | 6.043 | 5.629 | 6.412 |
| 48h delay | LSTM | 6.697 | 5.630 | 5.375 | 6.411 |
| 48h delay | Hybrid | 6.496 | 5.828 | 5.469 | 6.370 |

![MAE by lead for immediate history](results/horizons.png)

[Actual and predicted](results/actual_vs_predicted.png) · [Model comparison](results/comparison.png) · [Delayed errors](results/delayed/horizons.png) · [All validation and test scores](results/evaluation_metrics.json)

## Optional weather integration

The dashboard shows **current London weather** and expandable three-hourly forecasts separately from station history. GET /weather caches results for ten minutes. [Open-Meteo](https://open-meteo.com/en/pricing) provides the key-free fallback for non-commercial use. No subscription or payment is required for this path.

To prefer OpenWeatherMap, put a fresh key in the project root's ignored `.env` as `OPENWEATHER_API_KEY=your_key`. Save and refresh the dashboard. Never put it in frontend files, URLs you share or Git. Use a key with access to [current weather](https://openweathermap.org/current) and [five-day forecasts](https://openweathermap.org/forecast5). Check your plan's allowance. The app uses neither One Call nor a paid historical endpoint. If either request fails the panel identifies the fallback. The panel refreshes even during historical replay.

### Weather experiment

Select **Include historical weather (experimental)** or append `&weather=true` to either GET forecast mode. Provider forecasts on the dashboard never enter the PM₂.₅ models. The experimental models append temperature (°C), relative humidity (%), mean sea level pressure (hPa) and 10 m wind speed (m/s) to each historical row. This gives 10 LSTM channels and 100 forest inputs. Scaling uses each training prefix only.

[Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) supplies ECMWF IFS gridded estimates at the requested London coordinates (51.5225, −0.1546), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [extract](data/ifs_2024.csv) selects four fields and converts timestamps to UTC. It spans 8,808 hours including 31 December 2023 for context, with zero missing cells. Each weather row precedes the corresponding station hour by 12 hours to allow for publication. This assumption cannot guarantee as-issued historical availability. IFS is modelled weather, distinct from measured station pollution.

| Scenario | Targets | Model | Original MAE | With weather MAE |
|---|---:|---|---:|---:|
| Immediate | 1,056 | Forest | 4.979 | 5.219 |
| Immediate | 1,056 | LSTM | 5.042 | 5.991 |
| Immediate | 1,056 | Hybrid | 4.987 | 5.386 |
| 48h delay | 1,008 | Forest | 6.086 | 6.689 |
| 48h delay | 1,008 | LSTM | 5.886 | 7.595 |
| 48h delay | 1,008 | Hybrid | 5.967 | 7.039 |

All errors are µg/m³. Matched timestamps and labels were checked in tests. The original model remains the default. This exploratory comparison reuses the earlier test period, so evaluate any further tuning on fresh dates. [Immediate results](results/weather/) · [Delayed results](results/delayed/weather/).

## How it works

![Station history → Forecast models → FastAPI → React dashboard](docs/oa-flow.svg)

<details>
<summary>Detailed data routes</summary>

~~~text
flowchart LR
    A[Defra AURN MY1] --> B[Frozen 2024 extract]
    A --> C[Delayed station history]
    B --> D[Chronological training and evaluation]
    D --> E[Model bundles and test metrics]
    B --> F[Replay]
    F --> G[Shared features and FastAPI]
    C --> G
    E --> G
    I[OpenWeatherMap] -->|Current estimates and weather| G
    J[Open-Meteo] -->|Weather fallback| G
    J -->|Archived IFS weather experiment| D
    G --> H[React and Chart.js]
~~~

</details>

- **Source.** [Defra station and measurement units](https://uk-air.defra.gov.uk/data/site-data?f_site_id=MY1&view=last_hour) and [MY1 openair archive](https://uk-air.defra.gov.uk/openair/R_data/MY1_2024.RData). Contains public sector information from Defra licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). The [frozen extract](data/MY1_2024.csv) retains four hourly concentrations over 8,784 UTC hours. Only PM₂.₅ is forecast. The UI uses hourly mass concentration directly, with no index conversion, thresholds or health advice. Pollutant cards distinguish provider estimates from station observations.
- **Quality.** Of 8,784 PM₂.₅ entries, 473 are absent and 19 negative readings are excluded. Preserve the grid, require the last observation and at least 156 usable hours of 168. Represent internal gaps with the training mean plus a missingness flag. Never fill targets. Drop a scoring day if any target is unavailable. Calendar features use Europe/London over a continuous UTC timeline including DST transitions.
- **Inputs.** Six ordered channels per hour comprise standardised PM₂.₅, missingness, sine and cosine of local hour, Monday-based weekday divided by six and weekend. The server owns calendar logic. No future weather or invented sensor values enter the models.
- **Direct forecasting.** A 64-tree multi-output forest uses 60 inputs from ten historical offsets. A one-layer PyTorch LSTM with 24 hidden units consumes 168 × 6 inputs and maps its final state to 24 outputs. It trains for 12 epochs with Adam and standardised MSE. Inverse scaling and a zero lower bound precede the equal-weight blend. Persistence carries the last observed value through all 24 hours.
- **Validation.** Train from January 2024, expanding to predict May–June, July–August and September–October. Refit before the November–December test period. The later weather comparison reused this period. For delayed forecasts, stop fitting 48 hours earlier in every split. Fit scaling only on each training prefix. Hyperparameters are fixed. Training windows start every three hours and remain inside training. Evaluation uses disjoint daily targets, with past context including earlier observations once available. Each method receives the same eligible days within its scenario. See [configuration](results/config.json) and [delayed evaluation](results/delayed/evaluation_metrics.json).

## Run on Windows

From this branch's root, use 64-bit Python 3.10 and Node 22. The pinned versions match the experiment. Only load trusted joblib files. The repository includes four bundles covering two publication delays with and without weather. To regenerate all four from the included extract, run the training commands below before starting the API.

~~~powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r backend\backend\app\requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend/backend --port 8000
~~~

In a second terminal from the root run

~~~powershell
cd frontend\frontend
npm ci
npm run build
npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
~~~

Open [the dashboard](http://127.0.0.1:5173) or [FastAPI docs](http://127.0.0.1:8000/docs). With an optional backend key, GET /air shows current OpenWeatherMap pollutant estimates, refreshed every ten minutes. Without fresh estimates, the cards show dated Defra readings. The forecast uses Defra history in either case. For a different API address set only VITE_API_URL in frontend/frontend/.env. CORS allows localhost and 127.0.0.1 on port 5173.

- GET /forecast?mode=replay reproduces 31 December 2024 from history ending at 23:00 UTC on 30 December. Open /?mode=replay for this historical view.
- The dashboard defaults to live mode. GET /forecast?mode=live fetches Defra history and returns the next 24 whole clock hours with a 48-hour observation delay. The source may be unavailable or revised. A 503 leaves replay available.
- POST /forecast accepts an observations array of 168 consecutive hourly objects with timezone-aware time and numeric pm2_5 in µg/m³. Explicit null denotes a gap. Supplied history uses immediate leads from its last timestamp. Invalid requests return 422. Missing or mismatched metrics yield a null offline_test and “Not evaluated”.

### Test and verify

From the repository root, use the supplied snapshots and models. No API keys or retraining are required. The tests simulate provider responses.

~~~powershell
.\.venv\Scripts\python.exe -m pytest backend/backend -v -ra
.\.venv\Scripts\python.exe scripts/check_evidence.py
~~~

[Local test record](results/tests.txt) · [Archived runs](results/history/README.md) · [CI workflow](.github/workflows/ci.yml)

The badge tracks the workflow on main. Pull requests targeting main and pushes to main run backend tests, evidence checks and a clean frontend build. Dependency graph updates do not run these checks.

### Reproduce the experiments

Run at the root with the API stopped. Each training run overwrites its own reports and bundle. Restart the API afterwards. Runtime measurements vary. The evidence checker will flag differences from published tables after retraining.

~~~powershell
.\.venv\Scripts\python.exe backend\backend\hybrid_aqi_prediction_rf_lstm.py
.\.venv\Scripts\python.exe backend\backend\hybrid_aqi_prediction_rf_lstm.py --delayed
.\.venv\Scripts\python.exe backend\backend\hybrid_aqi_prediction_rf_lstm.py --weather
.\.venv\Scripts\python.exe backend\backend\hybrid_aqi_prediction_rf_lstm.py --weather --delayed
~~~

To refresh the IFS snapshot with the project environment active, run `python -m app.meteorology` from `backend/backend`. Check its hash against [the weather configuration](results/weather/config.json). The optional command `python backend/backend/app/source.py` with the project environment active re-downloads and replaces the frozen extract. Check its SHA-256 against results/config.json before comparing runs.

## Limits and next work

One roadside site and two test months cannot establish citywide or year-round performance. Complete-day selection may favour stable monitoring periods. The archive lacks historical publication timestamps, so the delayed experiment simulates availability and cannot reconstruct past revisions. Daily UTC scoring does not test every possible live issue hour. No prospective error monitoring, uncertainty intervals or evidence of health impact is claimed. Next steps are to record issue-time snapshots, score rolling origins across seasons and stations, and verify weather publication times against archived releases.

**Credential action required.** Revoke and rotate the OpenWeatherMap key exposed in the university source. Earlier Git history still contains it. Use a replacement key for current weather and air estimates.

[GitHub profile](https://github.com/orjwn) · [Portfolio](https://orjuwanalmotarafi.com/)
