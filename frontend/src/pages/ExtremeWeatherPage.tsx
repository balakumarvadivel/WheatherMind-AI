import { useEffect, useState } from "react";
import { apiFetch } from "../lib/api";
import { Card, ErrorBanner, LoadingPanel, MetricTile, PageHeader } from "../components/Ui";

export function ExtremeWeatherPage({ stationCode }: { stationCode: string }) {
  const [data, setData] = useState<any>(null);
  const [alerts, setAlerts] = useState<any[]>([]);
  const [temp, setTemp] = useState("39.5");
  const [rain, setRain] = useState("12.0");
  const [wind, setWind] = useState("42.0");
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    Promise.all([
      apiFetch("/predictions/extreme-weather", { method: "POST", body: JSON.stringify({ location_code: stationCode, use_live_context: true }) }),
      apiFetch("/alerts"),
    ])
      .then(([ew, al]) => {
        setData(ew);
        setAlerts(al.alerts || []);
      })
      .catch((e) => setErr(e.message))
      .finally(() => setLoading(false));
  }, [stationCode]);

  async function runStressTest(e: React.FormEvent) {
    e.preventDefault();
    try {
      const ew = await apiFetch("/predictions/extreme-weather", {
        method: "POST",
        body: JSON.stringify({
          location_code: stationCode,
          temperature_c: Number(temp),
          rainfall_mm: Number(rain),
          wind_speed_kmh: Number(wind),
          use_live_context: true,
        }),
      });
      setData(ew);
    } catch (ex: any) {
      setErr(ex.message);
    }
  }

  if (loading) return <LoadingPanel />;
  if (err) return <ErrorBanner message={err} />;

  const ew = data?.extreme_weather || {};

  return (
    <div className="space-y-6">
      <PageHeader
        title="Extreme Weather Intelligence"
        subtitle="IMD-aligned regional classifiers: Heavy Rain (≥64.5 mm/24h), Extreme Rain (≥204.5 mm/24h), Heatwave (37°C coastal / 40°C plains / 30°C hills)"
        badge={data?.model_version}
      />

      <div className="kpi-grid">
        <MetricTile label="Heavy Rain Risk" value={`${((ew.heavy_rain_probability ?? 0) * 100).toFixed(1)}%`} tone={(ew.heavy_rain_probability ?? 0) > 0.4 ? "rose" : "sky"} />
        <MetricTile label="Extreme Rain Risk" value={`${((ew.extreme_rain_probability ?? 0) * 100).toFixed(1)}%`} tone={(ew.extreme_rain_probability ?? 0) > 0.3 ? "rose" : "navy"} />
        <MetricTile label="Heatwave Probability" value={`${((ew.heatwave_probability ?? 0) * 100).toFixed(1)}%`} tone={(ew.heatwave_probability ?? 0) > 0.4 ? "amber" : "emerald"} />
        <MetricTile label="Unusual Temperature" value={`${((ew.unusual_temperature_probability ?? 0) * 100).toFixed(1)}%`} tone="sky" />
        <MetricTile label="Unusual Wind" value={`${((ew.unusual_wind_probability ?? 0) * 100).toFixed(1)}%`} tone="navy" />
      </div>

      <Card title="Scenario Stress-Test (Evaluate Extreme Weather Classifiers)">
        <form onSubmit={runStressTest} className="grid grid-cols-1 gap-4 sm:grid-cols-4 items-end">
          <label className="text-xs font-medium text-slate-600">
            Temperature (°C)
            <input type="number" step="0.5" value={temp} onChange={(e) => setTemp(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm" />
          </label>
          <label className="text-xs font-medium text-slate-600">
            Hourly Rainfall (mm)
            <input type="number" step="0.5" value={rain} onChange={(e) => setRain(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm" />
          </label>
          <label className="text-xs font-medium text-slate-600">
            Wind Speed (km/h)
            <input type="number" step="1" value={wind} onChange={(e) => setWind(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm" />
          </label>
          <button type="submit" className="rounded-lg bg-sky-600 px-4 py-2 text-sm font-semibold text-white hover:bg-sky-700">
            Evaluate Scenario
          </button>
        </form>
      </Card>

      <Card title="Persisted Weather Alerts Log">
        {alerts.length ? (
          <div className="space-y-2 text-xs">
            {alerts.map((a) => (
              <div key={a.id} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2">
                <span className="font-semibold text-navy-900">{a.location_name} ({a.location_code}) — {a.alert_type}</span>
                <span>{a.message}</span>
                <span className="font-mono text-slate-500">{String(a.issued_at).slice(0, 19)}</span>
              </div>
            ))}
          </div>
        ) : (
          <p className="text-sm text-slate-500">No high-severity alerts triggered yet.</p>
        )}
      </Card>
    </div>
  );
}
