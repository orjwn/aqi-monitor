# Achievement bank | London Air Monitor

## Attribution and implementation plan

The **university project** preserved at bd3ba80 connected external air and weather providers to a React and Chart.js interface and a FastAPI service. It included Random Forest and Keras LSTM training, tuning runs, saved models and a demonstration visualisation. It did not establish valid day-ahead accuracy.

The **subsequent AI-assisted portfolio work** followed this plan, now implemented.

1. Preserve the original revision and audit all four project datasets, saved shapes, API and dashboard.
2. Replace uncertain inputs with a traceable hourly station snapshot and a shared feature contract.
3. Train aligned direct forecasts and compare them against persistence under chronological splits.
4. Connect the dashboard to measured forecasts, test the provider delay and validate the separate delayed scenario.
5. Save predictions, tests, plots and reproducibility evidence. Document limitations before making CV claims.

## Audit of the original project

The files in backend/backend remain unchanged. All four have **zero null cells, duplicate rows and duplicate timestamps**. Times below are literal file values with no offset metadata. Field counts exclude time and include potential labels. Missing grid hours count absent timestamps, distinct from blank cells.

| CSV | Rows | First timestamp | Last timestamp | Fields | Missing grid hours |
|---|---:|---|---|---:|---:|
| air_quality_enhanced.csv | 2,280 | 2025-01-13 00:00 | 2025-04-17 23:00 | 4 | 0 |
| weather_enhanced.csv | 40 | 2025-04-14 00:00 | 2025-04-18 21:00 | 4 | 78 |
| processed_aqi_data.csv | 799 | 2025-03-03 00:00 | 2025-04-05 18:00 | 77 | 12 |
| processed_data.csv | 2,265 | 2025-01-13 23:00 | 2025-04-18 21:00 | 19 | 14 |

- The collection code points to Open-Meteo with 90 past days and no explicit end cutoff. The 95-day file is consistent with a mix of historical and forecast hours. Exact retrieval and issue times cannot be established.
- The 40 weather rows follow a three-hour cadence consistent with the OpenWeatherMap forecast endpoint. The fallback could generate random values. No evidence proves the fallback ran. This cache cannot establish observed January–April weather.
- In processed_data, all 2,257 common timestamps match the air file on PM₂.₅, with eight extra rows outside its range. In processed_aqi_data, only 698 of 799 common timestamps match. Its extended lag and weather schema is inconsistent with the final script. No original manifests establish its exact lineage. All four were excluded from the experiments.
- The original Keras configuration declares **(batch, 168, 16) → 1**. Trial folders contain 10 and 4 trials in aqi_lstm and air_quality_fold0. Their trial_00 build shapes agree with the saved input. These search records provide no independent holdout. The old service repeated one vector 24 times. The original slice ended at i−1 and the label was i+24, a 25-step gap.
- The forest targeted contemporaneous PM₂.₅ with a rolling mean containing the label. Whole-series scaling, interpolation and backfill crossed boundaries. Rebuilding the same LSTM split inside forest folds did not pair the test timestamps. Browser Sunday-first indexing and Friday weekend handling diverged from Python.
- The previous app labelled concentration as an index, drew artificial chart values and returned fixed scores. No valid before/after gain against the original implementation can be calculated. The fair comparison here is against same-origin persistence.
- Removed the exposed credential from the current code, untracked vendored environments and obsolete model outputs, and restricted local CORS. **The key owner must revoke and rotate the exposed OpenWeatherMap key.** Earlier commits remain intact.

## Evidence from the AI-assisted refactor

Defra AURN MY1, London Marylebone Road, 2024-01-01 00:00 through 2024-12-31 23:00 UTC. The snapshot has 8,784 hourly rows, four concentrations, zero duplicate timestamps and 1,795 missing cells (473 PM₂.₅, 713 PM₁₀, 430 NO₂, 179 ozone). Excluding 19 negative PM₂.₅ values leaves 8,292 usable observations. The baseline experiments excluded weather because the original cache lacked verified publication history.

Six inputs per hour encode PM₂.₅, missingness, two cyclic hour components, weekday and weekend. The forest samples ten offsets (60 scalar inputs). The LSTM reads 168 consecutive rows. Both output 24 concentrations directly, avoiding recursive error propagation. Inputs may have up to 12 flagged internal gaps represented by the training mean. The last reading and every test label must be valid.

Three expanding folds use May–June, July–August and September–October validation targets. The immediate hybrid's fold MAEs were 4.024, 3.440 and 4.101 µg/m³. The November–December holdout was excluded from tuning. CPU times below use seconds for fit and milliseconds per complete forecast for inference. MAE and RMSE are µg/m³. Overall RMSE averages 24 lead-specific RMSEs. R² pools the hourly targets and is unitless. Percentage reductions use each scenario's persistence MAE.

### Immediate history · 1,566 training windows and 44 scored days

| Method | MAE | RMSE | R² | Fit s | Mean ms | MAE reduction |
|---|---:|---:|---:|---:|---:|---:|
| Persistence | 5.421 | 7.142 | 0.180 | 0.000 | 0.013 | — |
| Forest | 4.979 | 6.499 | 0.316 | 0.743 | 1.938 | 8.16% |
| LSTM | 5.042 | 6.780 | 0.253 | 4.023 | 0.260 | 7.00% |
| Hybrid | 4.987 | 6.576 | 0.297 | 4.766 | 2.621 | 8.02% |

The forest had the lowest MAE across 1,056 unique targets. The hybrid led at +1 hour among these methods. Daily windows avoid counting the same target multiple times. Adjacent days can still be correlated.

### 48-hour publication delay · 1,478 training windows and 42 scored days

| Method | MAE | RMSE | R² | Fit s | Mean ms | MAE reduction |
|---|---:|---:|---:|---:|---:|---:|
| Persistence | 7.026 | 9.158 | -0.293 | 0.000 | 0.012 | — |
| Forest | 6.086 | 7.677 | 0.095 | 0.725 | 1.841 | 13.37% |
| LSTM | 5.886 | 7.818 | 0.059 | 3.937 | 0.302 | 16.23% |
| Hybrid | 5.967 | 7.695 | 0.089 | 4.662 | 2.294 | 15.07% |

The provider lagged by 30 hours during the initial check. A fixed 48-hour delay allowed a real request to return 24 future timestamps. Delayed training stops two days earlier to respect that information boundary. The delayed hybrid's offline R² of 0.089 indicates limited explanatory power. The 1,008 held-out targets cannot establish prospective accuracy.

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

### AI-assisted weather comparison

The [IFS extract](../data/ifs_2024.csv) contains 8,808 complete hourly estimates from 31 December 2023 00:00 through 31 December 2024 23:00 UTC. Temperature, humidity, sea-level pressure and wind speed were aligned 12 hours behind each pollution timestamp. This expanded the LSTM from six to ten channels and the forest from 60 to 100 inputs. The buffer assumes publication availability. It cannot reconstruct archive revisions.

| Scenario | Targets | Model | Original MAE | With weather MAE |
|---|---:|---|---:|---:|
| Immediate | 1,056 | Forest | 4.979 | 5.219 |
| Immediate | 1,056 | LSTM | 5.042 | 5.991 |
| Immediate | 1,056 | Hybrid | 4.987 | 5.386 |
| 48h delay | 1,008 | Forest | 6.086 | 6.689 |
| 48h delay | 1,008 | LSTM | 5.886 | 7.595 |
| 48h delay | 1,008 | Hybrid | 5.967 | 7.039 |

MAE increased for all three learned methods in both scenarios on identical targets within each scenario. The default hybrid therefore retains the six-channel feature set. This follow-up reused the test period and cannot establish that weather is generally unhelpful. A new season would provide an independent check.

[Immediate comparison](../results/weather/model_comparison.csv) · [Delayed comparison](../results/delayed/weather/model_comparison.csv) · [Weather settings](../results/weather/config.json) · [Delayed settings](../results/delayed/weather/config.json) · [Weather alignment](../backend/backend/app/meteorology.py)

OpenWeatherMap provides current pollution estimates and weather. Open-Meteo provides fallback weather. The dashboard labels delayed Defra measurements separately and uses them for PM₂.₅ forecasts. The provider forecast is display-only. [Provider adapter](../backend/backend/app/weather.py) · [Live view](live-dashboard.png)

### Verification and evidence paths

- [24 collected, 24 passed, 0 failed, 0 skipped locally](../results/tests.txt) covering input validation, shapes, gap handling, DST, chronology, API errors, model identity and replay. [Forecast tests](../backend/backend/test_forecast.py) · [Weather tests](../backend/backend/test_weather.py) · [CI definition](../.github/workflows/ci.yml).
- npm ci and npm run build succeeded. [Browser checks](screenshots.py) passed at 1360 and 390 pixels with a rendered chart and no page overflow. [Desktop](dashboard.png) and [mobile](mobile.png).
- [Dataset audit](../results/dataset_summary.json), [frozen observations](../data/MY1_2024.csv), [source adapter](../backend/backend/app/source.py), [features and network](../backend/backend/app/model.py), [training](../backend/backend/hybrid_aqi_prediction_rf_lstm.py), [API](../backend/backend/app/main.py) and [UI](../frontend/frontend/src/components/AQIPredictor.jsx).
- [Settings](../results/config.json), [full metrics](../results/evaluation_metrics.json), [target-level predictions](../results/test_predictions.csv), [comparison](../results/model_comparison.csv), [errors by lead](../results/horizons.png) and [delayed experiment](../results/delayed/).
- Limits include one roadside station, archive revisions, missing-day selection, one test season, a daily UTC scoring schedule and no live outcome study. Extend validation across stations and seasons and log as-issued forecasts before claiming operational impact.

## CV bullets by audience

Use the AI-assisted qualifier for post-submission work. These are portfolio outcomes with no claim of client adoption, cost savings or health impact.

- **Technology Consulting** — Built a university air-quality dashboard and used an AI-assisted audit to identify unreliable data sources and replace unsupported performance claims with a four-method benchmark.
- **AI & Data Consulting** — Compared four forecasting methods in an AI-assisted extension across 1,056 held-out hourly targets, finding that Random Forest reduced MAE by 8.16% against persistence.
- **Digital Transformation** — Extended a university prototype with AI-assisted, repeatable data ingestion, evaluation and API validation, supported by 24 passing automated tests.
- **Technology Sales and Pre-Sales** — Developed a React and FastAPI demo and extended it with AI assistance to demonstrate current provider estimates, delayed station readings and 24-hour forecasts.
- **AI Engineering and Data Science** — Used AI assistance to retrain a 168-step LSTM and multi-output forest on London station data, reducing hybrid MAE by 8.02% versus persistence in an offline test.

## STAR interview prompts

These stories concern the AI-assisted follow-up. Describe only decisions and implementation work you can personally explain.

### 1. Can we defend the model claim?

**Situation.** My university dashboard displayed scores that could not be traced to a test run. **Task.** Establish a credible comparison for a portfolio review. **Action.** With AI assistance I audited the forest target, sequence boundaries and preprocessing, then compared four approaches on identical held-out hours. **Result.** The forest achieved 4.979 µg/m³ MAE against 5.421 for persistence. I could explain why the hybrid's validation lead did not guarantee a test win.

### 2. What happens when the source is late?

**Situation.** A live request found a 30-hour lag in the station archive. **Task.** Provide forecasts for the next day without treating old readings as current. **Action.** The AI-assisted refactor added an independently trained 48-hour-delay model, exposed the observation time and retained historical replay. **Result.** A live request returned 24 future hours. The delayed hybrid reduced offline MAE by 15.07% versus equally delayed persistence, with prospective performance still unknown.

### 3. How can a stakeholder tell what is measured?

**Situation.** The demo mixed an index proxy, observations and illustrative curves. **Task.** Preserve the visual design while making the evidence legible. **Action.** With AI assistance I separated station cards from model values, displayed hourly µg/m³ and tied the scorecard to the saved model digest. **Result.** Desktop and mobile checks passed and the replay matched all 24 saved forecast values.
