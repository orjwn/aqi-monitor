# London Air Quality Monitor

A dashboard for exploring air quality in London. It combines current pollutant and weather estimates from Open-Meteo with a hybrid model that estimates PM₂.₅.

![London Air Quality Monitor dashboard showing the model estimate, pollutant cards, and 24-hour chart](docs/air-quality-dashboard.png)

## How it works

- **Live inputs.** The app fetches London weather and pollutant data from Open-Meteo and calculates rolling 24-hour averages for PM₂.₅ and PM₁₀.
- **Model prediction.** The FastAPI backend averages predictions from a saved Random Forest and an LSTM model. The dashboard displays the PM₂.₅ estimate alongside current PM₁₀, nitrogen dioxide, and ozone values.
- **Dashboard.** The AQI card uses the model’s PM₂.₅ estimate as an index proxy. The 24-hour chart illustrates variation around the current values. Both are for demonstration purposes.

## Run locally on Windows

Use **Git**, **Python 3.11**, and **Node.js 22 with npm**. The app needs internet access to fetch current London data. The trained models are included in the repository.

```powershell
git clone https://github.com/orjwn/aqi-monitor.git
cd aqi-monitor
```

Open two PowerShell terminals in the `aqi-monitor` folder and keep both running.

### Terminal 1 — FastAPI backend

```powershell
cd backend\backend
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r app\requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

### Terminal 2 — React frontend

```powershell
cd frontend\frontend
npm.cmd ci
npm.cmd run dev -- --strictPort
```

Open [the dashboard](http://localhost:5173/) and select **Predict air quality**. The summary, pollutant values, and 24-hour chart should populate. Explore the prediction endpoint in the [local API docs](http://localhost:8000/docs).

## Project layout

| Path | What’s inside |
| --- | --- |
| [`frontend/frontend`](frontend/frontend) | React and Vite dashboard with Chart.js |
| [`backend/backend/app`](backend/backend/app) | FastAPI prediction endpoint, saved TensorFlow and scikit-learn models, and Python dependencies |
| [`backend/backend/hybrid_aqi_prediction_rf_lstm.py`](backend/backend/hybrid_aqi_prediction_rf_lstm.py) | Model training script |

Air quality and weather data are provided by [Open-Meteo](https://open-meteo.com/).
