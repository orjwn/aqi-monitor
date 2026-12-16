import { useEffect, useState } from "react";
import {
  Chart as ChartJS,
  CategoryScale,
  Filler,
  LinearScale,
  LineElement,
  PointElement,
  Tooltip,
} from "chart.js";
import { Line } from "react-chartjs-2";
import { forecast, getWeather, getAir } from "../utils/api";

ChartJS.register(CategoryScale, Filler, LinearScale, LineElement, PointElement, Tooltip);

const pollutants = [
  { key: "pm2_5", symbol: "PM₂.₅", name: "Fine particles", color: "#007e72", tint: "#e1f4ef" },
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
      ticks: { color: "#566977", maxRotation: 0, maxTicksLimit: 3, padding: 8 },
    },
  },
};

function Forecast({ data }) {
  const particulate = pollutants.slice(0, 1);

  return (
    <section className="panel forecast" aria-labelledby="forecast-title">
      <div className="forecast-heading">
        <div>
          <h2 id="forecast-title">24-hour forecast</h2>
          <p>Hybrid model · µg/m³</p>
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
            aria-label="24-hour forecast of PM2.5 concentrations"
            role="img"
            options={chartOptions}
            data={{
              labels: data.map(p => londonTime.format(new Date(p.time))),
              datasets: particulate.map(({ key, symbol, color }, index) => ({
                label: symbol,
                data: data.map(p => p[key]),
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
          <p>No forecast to display.</p>
        </div>
      )}
    </section>
  );
}

function Weather() {
  const [data, setData] = useState(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let active = true;
    function load() {
      getWeather().then(value => {
        if (active) { setData(value); setFailed(false); }
      }).catch(() => { if (active) setFailed(true); });
    }
    load();
    const timer = setInterval(load, 600000);
    return () => { active = false; clearInterval(timer); };
  }, []);
  if (failed || !data) return <section className="panel weather" role="status">
    {failed ? "Weather unavailable. PM₂.₅ forecasts are independent." : "Loading London weather…"}
  </section>;
  const current = data.current;
  return <section className="panel weather" aria-label="Current London weather">
    <h2>London weather now · {londonTime.format(new Date(current.time))}</h2>
    <div className="weather-readings">
      <strong>{current.temperature.toFixed(1)} °C</strong>
      <span>Humidity {current.humidity}%</span>
      <span>Wind {current.wind.toFixed(1)} m/s</span>
      <span>Pressure {current.pressure} hPa</span>
    </div>
    <details>
      <summary>Three-hourly forecast from <a href={data.provider === "OpenWeatherMap" ? "https://openweathermap.org/" : "https://open-meteo.com/"}>{data.provider}</a>{data.fallback && " · OpenWeatherMap unavailable"}</summary>
      <div className="weather-hours">{data.forecast.map(p =>
        <div key={p.time}><time dateTime={p.time}>{londonTime.format(new Date(p.time))}</time>
          <strong>{p.temperature.toFixed(1)} °C</strong><span>{p.wind.toFixed(1)} m/s</span></div>
      )}</div>
    </details>
    <p>Current conditions and provider forecasts are separate from the PM₂.₅ model and historical replay.</p>
  </section>;
}

function AQIPredictor() {
  const [weather, setWeather] = useState(false);
  const [result, setResult] = useState(null);
  const [mode, setMode] = useState({ name: new URLSearchParams(window.location.search).get("mode") === "replay" ? "replay" : "live" });
  const [loading, setLoading] = useState(true);
  const [predictionError, setPredictionError] = useState(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setResult(null);
    setPredictionError(null);
    forecast(mode.name, weather)
      .then(data => { if (active) setResult(data); })
      .catch(error => { if (active) setPredictionError(error.message); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [mode, weather]);

  const [air, setAir] = useState(null);
  const live = mode.name === "live";
  useEffect(() => {
    if (!live) return;
    let active = true;
    function refresh() {
      getAir().then(value => { if (active) setAir(value); })
        .catch(() => { if (active) setAir(null); });
    }
    refresh();
    const timer = setInterval(refresh, 600000);
    return () => { active = false; clearInterval(timer); };
  }, [mode, live]);

  useEffect(() => {
    if (!live) return;
    const timer = setTimeout(() => setMode({ name: "live" }), 3600000 - Date.now() % 3600000 + 1000);
    return () => clearTimeout(timer);
  }, [live, mode]);

  const first = result?.forecast[0];
  const metrics = result?.offline_test;
  const origin = result && londonTime.format(new Date(result.origin));

  return (
    <>
      <header className="topbar">
        <div className="shell topbar-inner">
          <div className="brand">
            <span className="brand-mark" aria-hidden="true"><i /><i /><i /></span>
            London Air Monitor
          </div>
          <a className="topbar-link" href="#forecast-title">Forecast <span aria-hidden="true">↓</span></a>
        </div>
      </header>

      <main className="shell dashboard">
        <section className="hero" aria-labelledby="page-title">
          <div className="hero-content">
            <div className="location"><span className="location-pin" aria-hidden="true" />London, United Kingdom</div>
            <h1 id="page-title">London air quality</h1>
            <p>Marylebone Road · Air quality forecasting prototype</p>
          </div>
        </section>

        <Weather />
        <div className="dashboard-grid">
          <section className="panel aqi-panel" aria-labelledby="aqi-title">
            <h2 id="aqi-title">PM₂.₅ · next hour</h2>
            <div aria-live="polite">
              <div className="aqi-reading">
                <strong>{first?.pm2_5.toFixed(2) ?? "—"}</strong>
                <span>µg/m³</span>
              </div>
              <p className="aqi-status">{first
                ? (result.mode === "replay" ? "Historical replay · " : "Live forecast · ") + londonTime.format(new Date(first.time))
                : loading ? "Loading forecast…" : "Forecast unavailable"}</p>
            </div>
            {live && origin && <p className="model-origin">Forecast uses Defra readings through {origin} (48h delay).</p>}
            <label className="weather-switch"><input type="checkbox" checked={weather} disabled={loading}
              onChange={e => setWeather(e.target.checked)} /> Include historical weather (experimental)</label>
            <button className="predict-button" type="button" onClick={() => setMode({ name: "live" })} disabled={loading}>
              {loading ? <span className="spinner" aria-hidden="true" /> : "Forecast next 24 hours ↗"}
            </button>
            <button className="replay" type="button" onClick={() => setMode({ name: "replay" })} disabled={loading}>
              Replay 31 December 2024
            </button>
            {predictionError && <p className="prediction-error" role="alert">Prediction failed. {predictionError}</p>}
          </section>

          <section className="pollutants" aria-labelledby="pollutants-title">
            <h2 id="pollutants-title">{live && air ? "Current estimates · " + londonTime.format(new Date(air.time)) : live ? (origin ? "Delayed station readings · " + origin : "Air quality") : "Station replay · " + (origin || "2024")}</h2>
            <div className="pollutant-grid">
              {pollutants.map(({ key, symbol, name, tint, color }) => (
                <article className="panel pollutant" key={key}>
                  <div className="pollutant-heading">
                    <span className="pollutant-symbol" style={{ backgroundColor: tint, color }}>{symbol}</span>
                    <div><h3>{name}</h3><p>{live && air ? "OpenWeatherMap" : result?.observations[key] == null ? "Unavailable" : "Defra · MY1"}</p></div>
                  </div>
                  <p className="pollutant-reading"><strong>{(live && air ? air : result?.observations)?.[key]?.toFixed(2) ?? "—"}</strong> <span>µg/m³</span></p>
                </article>
              ))}
            </div>
          </section>
        </div>

        <div className="report-grid">
          <Forecast data={result?.forecast} />
          <aside className="panel model" aria-labelledby="model-title">
            <h2 id="model-title">Historical accuracy · Nov–Dec 2024{result?.delay_hours ? " · 48h delay" : ""}</h2>
            <dl className="model-list">
              <div><dt>Model</dt><dd>Random forest + LSTM{result?.weather_history && " · IFS weather"}</dd></div>
              {metrics ? <>
                <div><dt>R²</dt><dd>{metrics.r2.toFixed(3)}</dd></div>
                <div><dt>MAE</dt><dd>{metrics.mae.toFixed(3)} µg/m³</dd></div>
                <div><dt>RMSE</dt><dd>{metrics.rmse.toFixed(3)} µg/m³</dd></div>
              </> : <div><dt>Performance</dt><dd>{result ? "Not evaluated" : "Unavailable"}</dd></div>}
            </dl>
          </aside>
        </div>

        <footer className="dashboard-footer">
          <span>London air quality dashboard</span>
          <span>Station data from <a href="https://uk-air.defra.gov.uk/">Defra AURN</a></span>
        </footer>
      </main>
    </>
  );
}

export default AQIPredictor;
