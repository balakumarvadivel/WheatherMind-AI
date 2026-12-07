import { useEffect, useState } from "react";
import { CloudRain, Compass, Droplets, Gauge, Thermometer, Wind } from "lucide-react";
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { apiFetch } from "../lib/api";
import { Card, ErrorBanner, LoadingPanel, MetricTile, PageHeader } from "../components/Ui";
import { StationMap, StationPoint } from "../components/StationMap";

export function OverviewPage({
  stationCode,
  stations,
  onSelectStation,
}: {
  stationCode: string;
  stations: StationPoint[];
  onSelectStation: (code: string) => void;
}) {
  const [current, setCurrent] = useState<any>(null);
  const [forecast, setForecast] = useState<any>(null);
  const [health, setHealth] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setErr(null);
    Promise.all([
      apiFetch("/health"),
      apiFetch(`/weather/current?location_code=${encodeURIComponent(stationCode)}`),
      apiFetch(`/weather/forecast?location_code=${encodeURIComponent(stationCode)}&persist=false`).catch(() => null),
    ])
      .then(([h, c, f]) => {
        if (!active) return;
        setHealth(h);
        setCurrent(c);
        setForecast(f);
      })
      .catch((e) => active && setErr(e.message))
      .finally(() => active && setLoading(false));
    return () => {
      active = false;
    };
  }, [stationCode]);

  if (loading) return <LoadingPanel />;
  if (err) return <ErrorBanner message={err} />;

  const obs = current?.latest_hourly || {};
  const pred = forecast?.predictions || {};
  const ext = forecast?.extreme_weather || {};

  return (
    <div className="space-y-6">
      <PageHeader
        title="WeatherMind Overview"
        subtitle={`Live observations and ML predictions for ${current?.location?.name || stationCode} (${current?.location?.region || ""})`}
        badge={forecast ? `Model ${forecast.model_version}` : "Models Not Trained"}
      />

      <div className="kpi-grid">
        <MetricTile
          label="Observed Temp"
          value={`${obs.temperature_c?.toFixed(1) ?? "—"} °C`}
          sub={pred.temperature_c != null ? `ML +1h: ${pred.temperature_c} ± ${pred.temperature_uncertainty_c} °C` : "Train models for ML forecast"}
          icon={<Thermometer className="h-4 w-4" />}
          tone="sky"
        />
        <MetricTile
          label="Rain Probability (+1h)"
          value={pred.rainfall_probability != null ? `${(pred.rainfall_probability * 100).toFixed(1)}%` : "—"}
          sub={pred.rainfall_mm != null ? `Expected: ${pred.rainfall_mm} mm/h` : "Observed: " + (obs.rainfall_mm ?? 0) + " mm"}
          icon={<CloudRain className="h-4 w-4" />}
          tone="navy"
        />
        <MetricTile
          label="Humidity & Pressure"
          value={`${obs.humidity_pct?.toFixed(0) ?? "—"}%`}
          sub={`${obs.pressure_hpa?.toFixed(0) ?? "—"} hPa surface`}
          icon={<Droplets className="h-4 w-4" />}
          tone="sky"
        />
        <MetricTile
          label="Wind Speed & Dir"
          value={`${obs.wind_speed_kmh?.toFixed(1) ?? "—"} km/h`}
          sub={pred.wind_direction_deg != null ? `ML Dir: ${pred.wind_direction_deg}°` : `Dir: ${obs.wind_direction_deg ?? "—"}°`}
          icon={<Wind className="h-4 w-4" />}
          tone="emerald"
        />
        <MetricTile
          label="Heatwave Risk"
          value={ext.heatwave_probability != null ? `${(ext.heatwave_probability * 100).toFixed(1)}%` : "—"}
          sub={ext.heavy_rain_probability != null ? `Heavy Rain: ${(ext.heavy_rain_probability * 100).toFixed(1)}%` : "IMD threshold classifier"}
          icon={<Gauge className="h-4 w-4" />}
          tone={(ext.heatwave_probability ?? 0) > 0.4 ? "rose" : "amber"}
        />
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <Card
          title="Next 24h ML Temperature Trajectory"
          subtitle={forecast ? `Sequence architecture: ${forecast.sequence_model} (90% uncertainty band)` : "Train ML models to view sequence forecast"}
          className="lg:col-span-2"
        >
          {forecast?.hourly_24h?.length ? (
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={forecast.hourly_24h}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="horizon_h" tickFormatter={(v) => `+${v}h`} tick={{ fontSize: 11 }} />
                  <YAxis domain={["auto", "auto"]} tick={{ fontSize: 11 }} unit="°C" />
                  <Tooltip formatter={(v: any) => [`${v}°C`, ""]} labelFormatter={(l) => `Horizon +${l}h`} />
                  <Area type="monotone" dataKey="temp_upper_90" stroke="none" fill="#bae6fd" fillOpacity={0.5} name="Upper 90%" />
                  <Area type="monotone" dataKey="temperature_c" stroke="#0284c7" strokeWidth={2.5} fill="#e0f2fe" fillOpacity={0.3} name="ML Temp" />
                  <Area type="monotone" dataKey="temp_lower_90" stroke="none" fill="#ffffff" fillOpacity={0.8} name="Lower 90%" />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="py-12 text-center text-sm text-slate-500">No trained model active yet.</div>
          )}
        </Card>

        <Card title="Station Network (Tamil Nadu & Global)" subtitle="Click a station marker to switch telemetry">
          <StationMap stations={stations} selectedCode={stationCode} onSelect={onSelectStation} heightClass="h-72" />
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card title="Recent 24h Observed Meteorology" subtitle={`Source: ${current?.data_mode || "archive"}`}>
          <div className="h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={current?.recent_24h || []}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="timestamp" tickFormatter={(v) => String(v).slice(11, 16)} tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Area type="monotone" dataKey="temperature_c" stroke="#0f2342" fill="#e0f2fe" name="Temp (°C)" />
                <Area type="monotone" dataKey="rainfall_mm" stroke="#0ea5e9" fill="#38bdf8" fillOpacity={0.4} name="Rain (mm)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card title="Platform Diagnostics & Integrity" subtitle="Live backend, database, and ML model readiness">
          <dl className="grid grid-cols-2 gap-3 text-sm">
            <div className="rounded-lg bg-slate-50 p-3">
              <dt className="text-xs text-slate-500">Database Active Engine</dt>
              <dd className="mt-0.5 font-semibold text-navy-900">{health?.database?.active_dialect || "—"}</dd>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <dt className="text-xs text-slate-500">Active ML Version</dt>
              <dd className="mt-0.5 font-semibold text-navy-900">{health?.active_model_version || "None"}</dd>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <dt className="text-xs text-slate-500">Next 24h Tmax / Tmin</dt>
              <dd className="mt-0.5 font-semibold text-navy-900">
                {pred.tmax_24h_c != null ? `${pred.tmax_24h_c}°C / ${pred.tmin_24h_c}°C` : "—"}
              </dd>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <dt className="text-xs text-slate-500">Anomaly Consensus</dt>
              <dd className="mt-0.5 font-semibold text-navy-900">
                {forecast?.anomaly?.is_anomalous ? "ANOMALY DETECTED" : "Normal Conditions"}
              </dd>
            </div>
          </dl>
          {health?.database?.error && (
            <p className="mt-3 rounded-lg border border-amber-200 bg-amber-50 p-2.5 text-xs text-amber-800">
              {health.database.error}
            </p>
          )}
        </Card>
      </div>
    </div>
  );
}
