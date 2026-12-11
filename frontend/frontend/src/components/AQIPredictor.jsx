import { useState } from "react";
import {
  Chart as ChartJS,
  CategoryScale,
  Filler,
  LinearScale,
  LineElement,
  PointElement,
  Tooltip,
} from "chart.js";
import Holidays from "date-holidays";
import { Line } from "react-chartjs-2";
import { predictAQI } from "../utils/api";
import { getLondonAQIWeather } from "../utils/getRealTimeLondonData";

ChartJS.register(CategoryScale, Filler, LinearScale, LineElement, PointElement, Tooltip);

const pollutants = [
  { key: "pm2_5", symbol: "PM₂.₅", name: "Fine particles", color: "#007e72", tint: "#e1f4ef", isPrediction: true },
  { key: "pm10", symbol: "PM₁₀", name: "Coarse particles", color: "#2d62cd", tint: "#eaf0ff" },
  { key: "no2", symbol: "NO₂", name: "Nitrogen dioxide", color: "#794bb7", tint: "#f2ebfc" },
  { key: "o3", symbol: "O₃", name: "Ozone", color: "#9b531d", tint: "#fdf0e4" },
];

const londonTime = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Europe/London",
  day: "numeric",
  month: "short",
  hour: "2-digit",
  minute: "2-digit",
  timeZoneName: "short",
});

const chartOptions = {
  responsive: true,
  maintainAspectRatio: false,
  interaction: { mode: "index", intersect: false },
  plugins: {
    tooltip: { backgroundColor: "#132434", padding: 12, usePointStyle: true },
  },
  scales: {
    y: {
      beginAtZero: true,
      border: { display: false },
      grid: { color: "#e9eef0", drawTicks: false },
      ticks: { color: "#566977", maxTicksLimit: 6, padding: 10 },
    },
    x: {
      border: { color: "#e0e8ea" },
      grid: { display: false },
      ticks: { color: "#566977", maxRotation: 0, maxTicksLimit: 8, padding: 8 },
    },
  },
};

function Forecast({ data }) {
  const particulate = pollutants.slice(0, 2);

  return (
    <section className="panel forecast" aria-labelledby="forecast-title">
      <div className="forecast-heading">
        <div>
          <h2 id="forecast-title">24-hour forecast</h2>
          <p>Particulate concentration · µg/m³</p>
        </div>
        <ul className="chart-key" aria-label="Chart legend">
          {particulate.map(({ key, symbol, color }) => (
            <li key={key}><span style={{ borderColor: color }} />{symbol}</li>
          ))}
        </ul>
      </div>
      {data ? (
        <div className="forecast-chart">
          <Line
            aria-label="24-hour forecast of PM2.5 and PM10 concentrations"
            role="img"
            options={chartOptions}
            data={{
              labels: data.labels,
              datasets: particulate.map(({ key, symbol, color }, index) => ({
                label: symbol,
                data: data[key],
                borderColor: color,
                backgroundColor: "#007e7216",
                borderWidth: 2.5,
                borderDash: index === 1 ? [6, 4] : [],
                pointRadius: 0,
                pointHoverRadius: 4,
                cubicInterpolationMode: "monotone",
                fill: index === 0,
              })),
            }}
          />
        </div>
      ) : (
        <div className="forecast-empty">
          <p>Run a prediction to view the forecast.</p>
        </div>
      )}
    </section>
  );
}

function AQIPredictor() {
  const [result, setResult] = useState(null);
  const [updatedAt, setUpdatedAt] = useState(null);
  const [loading, setLoading] = useState(false);
  const [predictionError, setPredictionError] = useState(null);

  async function handlePredict() {
    setLoading(true);
    setPredictionError(null);
    try {
      const now = new Date();
      const hd = new Holidays("GB");
      const liveData = await getLondonAQIWeather();

      const { data } = await predictAQI({
        ...liveData,
        hour_sin: Math.sin((2 * Math.PI * now.getHours()) / 24),
        hour_cos: Math.cos((2 * Math.PI * now.getHours()) / 24),
        month_sin: Math.sin((2 * Math.PI * (now.getMonth() + 1)) / 12),
        month_cos: Math.cos((2 * Math.PI * (now.getMonth() + 1)) / 12),
        day_of_week: now.getDay(),
        is_holiday: hd.isHoliday(now) ? 1 : 0,
        is_weekend: now.getDay() >= 5 ? 1 : 0,
      });
      setResult(data);
      setUpdatedAt(new Date());
    } catch (error) {
      console.error("Prediction failed", error);
      setPredictionError(error.response?.data?.detail?.error || error.message);
    } finally {
      setLoading(false);
    }
  }

  const aqi = result?.aqi_status;
  const metrics = result?.model_metrics;

  return (
    <>
      <header className="topbar">
        <div className="shell topbar-inner">
          <div className="brand">
            <span className="brand-mark" aria-hidden="true"><i /><i /><i /></span>
            AQI Monitor
          </div>
          <a className="topbar-link" href="#forecast-title">Forecast <span aria-hidden="true">↓</span></a>
        </div>
      </header>

      <main className="shell dashboard">
        <section className="hero" aria-labelledby="page-title">
          <div className="hero-content">
            <div className="location"><span className="location-pin" aria-hidden="true" />London, United Kingdom</div>
            <h1 id="page-title">London air quality</h1>
            <p>Local pollutant readings and air quality predictions.</p>
          </div>
        </section>

        <div className="dashboard-grid">
          <section className="panel aqi-panel" aria-labelledby="aqi-title">
            <h2 id="aqi-title">Air quality prediction</h2>
            <div aria-live="polite">
              <div className="aqi-reading">
                <strong>{aqi?.value?.toFixed(0) ?? "—"}</strong>
                <span>AQI</span>
              </div>
              <p className="aqi-status">{aqi?.level ?? "Awaiting prediction"}</p>
            </div>
            <div className="aqi-scale" aria-hidden="true">
              <div className="aqi-track">
                {aqi && <span className="aqi-marker" style={{ left: `${Math.min(100, Math.max(0, aqi.value / 2))}%` }} />}
              </div>
              <div className="aqi-labels"><span>0</span><span>50</span><span>100</span><span>150</span><span>200+</span></div>
            </div>
            <button className="predict-button" type="button" onClick={handlePredict} disabled={loading}>
              {loading ? <span className="spinner" aria-hidden="true" /> : null}
              {loading ? "Running prediction…" : result ? "Run new prediction" : "Predict air quality"}
              {!loading && <span aria-hidden="true">↗</span>}
            </button>
            {predictionError && <p className="prediction-error" role="alert">Prediction failed. {predictionError}</p>}
          </section>

          <section className="pollutants" aria-labelledby="pollutants-title">
            <h2 id="pollutants-title">Pollutant breakdown</h2>
            <div className="pollutant-grid">
              {pollutants.map(({ key, symbol, name, tint, color, isPrediction }) => (
                <article className="panel pollutant" key={key}>
                  <div className="pollutant-heading">
                    <span className="pollutant-symbol" style={{ backgroundColor: tint, color }}>{symbol}</span>
                    <div><h3>{name}</h3><p>{isPrediction ? "Model estimate" : "Current reading"}</p></div>
                  </div>
                  <p className="pollutant-reading"><strong>{result?.predicted_values?.[key]?.toFixed(2) ?? "—"}</strong> <span>µg/m³</span></p>
                </article>
              ))}
            </div>
          </section>
        </div>

        <div className="report-grid">
          <Forecast data={result?.chart_data} />
          <aside className="panel model" aria-labelledby="model-title">
            <h2 id="model-title">Prediction details</h2>
            <dl className="model-list">
              <div><dt>Model</dt><dd>Random forest + LSTM</dd></div>
              <div><dt>R² score</dt><dd>{metrics?.r2?.toFixed(2) ?? "—"}</dd></div>
              <div><dt>Mean absolute error</dt><dd>{metrics?.mae?.toFixed(2) ?? "—"}</dd></div>
              <div><dt>Last updated</dt><dd>{updatedAt ? <time dateTime={updatedAt.toISOString()}>{londonTime.format(updatedAt)}</time> : "Awaiting prediction"}</dd></div>
            </dl>
          </aside>
        </div>

        <footer className="dashboard-footer">
          <span>London air quality dashboard</span>
          <span>Air and weather data from <a href="https://open-meteo.com/">Open-Meteo</a></span>
        </footer>
      </main>
    </>
  );
}

export default AQIPredictor;
