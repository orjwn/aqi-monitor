const london = "latitude=51.5074&longitude=-0.1278";
const airUrl = `https://air-quality-api.open-meteo.com/v1/air-quality?${london}&current=pm10,ozone,nitrogen_dioxide&hourly=pm10,pm2_5&past_days=1&forecast_days=1&timeformat=unixtime`;
const weatherUrl = `https://api.open-meteo.com/v1/forecast?${london}&current=temperature_2m,relative_humidity_2m,pressure_msl,wind_speed_10m&wind_speed_unit=ms`;

async function fetchLondonData(url, source) {
  try {
    const response = await fetch(url, { signal: AbortSignal.timeout(20000) });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return await response.json();
  } catch (error) {
    throw new Error(`Couldn't load London's ${source} data. Try again.`, { cause: error });
  }
}

function averageLast24Hours(values, currentHourIndex) {
  const samples = values?.slice(currentHourIndex - 23, currentHourIndex + 1);
  if (currentHourIndex < 23 || samples?.length !== 24 || !samples.every(Number.isFinite)) {
    throw new Error("London's 24-hour air quality history is incomplete. Try again later.");
  }
  return samples.reduce((sum, value) => sum + value, 0) / samples.length;
}

export const getLondonAQIWeather = async () => {
  const [air, weather] = await Promise.all([
    fetchLondonData(airUrl, "air quality"),
    fetchLondonData(weatherUrl, "weather"),
  ]);
  const currentAir = air.current;
  const currentWeather = weather.current;
  const hourly = air.hourly;
  const currentHourIndex = hourly?.time?.indexOf(currentAir?.time) ?? -1;

  const inputs = {
    pm10: currentAir?.pm10,
    ozone: currentAir?.ozone,
    nitrogen_dioxide: currentAir?.nitrogen_dioxide,
    temp: currentWeather?.temperature_2m,
    humidity: currentWeather?.relative_humidity_2m,
    pressure: currentWeather?.pressure_msl,
    wind_speed: currentWeather?.wind_speed_10m,
  };
  if (!Object.values(inputs).every(Number.isFinite)) {
    throw new Error("London's current air quality or weather data is incomplete. Try again later.");
  }

  return {
    ...inputs,
    pm2_5_24h_avg: averageLast24Hours(hourly?.pm2_5, currentHourIndex),
    pm10_24h_avg: averageLast24Hours(hourly?.pm10, currentHourIndex),
  };
};
