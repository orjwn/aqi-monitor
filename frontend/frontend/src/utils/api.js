const base = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

export async function forecast(mode, weather = false) {
  let response;
  try {
    response = await fetch(`${base}/forecast?mode=${mode}&weather=${weather}`, {
      signal: AbortSignal.timeout(65000),
    });
  } catch {
    throw new Error("Forecast API unavailable. Check the backend and retry.");
  }
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Forecast unavailable.");
  if (data.forecast?.length !== 24 || data.forecast.some(
    p => !Number.isFinite(p.pm2_5) || !Number.isFinite(Date.parse(p.time))
  )) throw new Error("Incomplete forecast.");
  return data;
}

export async function getWeather() {
  const response = await fetch(`${base}/weather`, { signal: AbortSignal.timeout(35000) });
  if (!response.ok) throw new Error("Weather unavailable");
  return response.json();
}

export async function getAir() {
  const response = await fetch(`${base}/air`, { signal: AbortSignal.timeout(15000) });
  if (!response.ok) throw new Error("Current estimates unavailable");
  return response.json();
}
