import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, ComposedChart, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { apiFetch } from "../lib/api";
import { Card, ErrorBanner, LoadingPanel, PageHeader } from "../components/Ui";

export function ForecastingPage({ stationCode }: { stationCode: string }) {
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);

  // Interactive custom prediction inputs
  const [customTemp, setCustomTemp] = useState("31.5");
  const [customHum, setCustomHum] = useState("74");
  const [customPres, setCustomPres] = useState("1008");
  const [customRain, setCustomRain] = useState("1.2");
  const [customWind, setCustomWind] = useState("15");
  const [customResult, setCustomResult] = useState<any>(null);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    setLoading(true);
    setErr(null);
    apiFetch(`/weather/forecast?location_code=${encodeURIComponent(stationCode)}`)
      .then(setData)
      .catch((e) => setErr(e.message))
      .finally(() => setLoading(false));
  }, [stationCode]);

  async function runCustomPrediction(e: React.FormEvent) {
    e.preventDefault();
    setSubmitting(true);
    try {
      const payload = {
        location_code: stationCode,
        temperature_c: Number(customTemp),
        humidity_pct: Number(customHum),
        pressure_hpa: Number(customPres),
        rainfall_mm: Number(customRain),
        wind_speed_kmh: Number(customWind),
        use_live_context: true,
      };
      const [t, r, h, w] = await Promise.all([
        apiFetch("/predictions/temperature", { method: "POST", body: JSON.stringify(payload) }),
        apiFetch("/predictions/rainfall", { method: "POST", body: JSON.stringify(payload) }),
        apiFetch("/predictions/humidity", { method: "POST", body: JSON.stringify(payload) }),
        apiFetch("/predictions/wind", { method: "POST", body: JSON.stringify(payload) }),
      ]);
      setCustomResult({ t, r, h, w });
    } catch (ex: any) {
      setErr(ex.message);
    } finally {
      setSubmitting(false);
    }
  }

  if (loading) return <LoadingPanel />;
  if (err) return <ErrorBanner message={err} />;

  const checkpoints = Object.entries(data?.horizon_checkpoints || {});

  return (
    <div className="space-y-6">
      <PageHeader
        title="Multi-Horizon Weather Forecasting"
        subtitle={data?.forecast_note || ""}
        badge={`${data?.sequence_model || "ml"} • ${data?.model_version || ""}`}
      />

      <div className="grid grid-cols-2 gap-4 sm:grid-cols-5">
        {checkpoints.map(([k, v]: [string, any]) => (
          <div key={k} className="rounded-xl border border-sky-200 bg-white p-4 shadow-sm">
            <div className="text-xs font-semibold uppercase text-sky-700">+{k} Forecast</div>
            <div className="mt-1 text-xl font-bold text-navy-900">{v.temperature_c} °C</div>
            <div className="mt-1 text-xs text-slate-500">
              Rain: {v.rainfall_mm} mm • RH: {v.humidity_pct}%
            </div>
            <div className="text-xs text-slate-400">Wind: {v.wind_speed_kmh} km/h</div>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card title="24-Hour Hourly ML Forecast (Temperature & Rainfall)" subtitle="Trained PyTorch Sequence Forecaster">
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={data?.hourly_24h || []}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="horizon_h" tickFormatter={(v) => `+${v}h`} tick={{ fontSize: 11 }} />
                <YAxis yAxisId="t" tick={{ fontSize: 11 }} unit="°C" />
                <YAxis yAxisId="r" orientation="right" tick={{ fontSize: 11 }} unit="mm" />
                <Tooltip />
                <Bar yAxisId="r" dataKey="rainfall_mm" fill="#38bdf8" name="Rainfall (mm)" />
                <Line yAxisId="t" type="monotone" dataKey="temperature_c" stroke="#0f2342" strokeWidth={2.5} dot={false} name="Temp (°C)" />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card title="7-Day Outlook (ML Post-Processed NWP)" subtitle="Combines trained ML models with Open-Meteo NWP inputs">
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data?.daily_7d || []}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="date" tickFormatter={(v) => String(v).slice(5)} tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="temp_max_c" fill="#0284c7" name="Max Temp (°C)" />
                <Bar dataKey="temp_min_c" fill="#7dd3fc" name="Min Temp (°C)" />
                <Bar dataKey="rainfall_total_mm" fill="#0f2342" name="Rain Total (mm)" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      <Card title="On-Demand Model Inference Studio" subtitle="Override current conditions and query /api/predictions/* models directly">
        <form onSubmit={runCustomPrediction} className="grid grid-cols-2 gap-4 sm:grid-cols-6 items-end">
          <label className="text-xs font-medium text-slate-600">
            Temp (°C)
            <input type="number" step="0.1" value={customTemp} onChange={(e) => setCustomTemp(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm" />
          </label>
          <label className="text-xs font-medium text-slate-600">
            Humidity (%)
            <input type="number" step="1" value={customHum} onChange={(e) => setCustomHum(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm" />
          </label>
          <label className="text-xs font-medium text-slate-600">
            Pressure (hPa)
            <input type="number" step="0.5" value={customPres} onChange={(e) => setCustomPres(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm" />
          </label>
          <label className="text-xs font-medium text-slate-600">
            Rain (mm/h)
            <input type="number" step="0.1" value={customRain} onChange={(e) => setCustomRain(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm" />
          </label>
          <label className="text-xs font-medium text-slate-600">
            Wind (km/h)
            <input type="number" step="0.5" value={customWind} onChange={(e) => setCustomWind(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm" />
          </label>
          <button
            type="submit"
            disabled={submitting}
            className="rounded-lg bg-sky-600 px-4 py-2 text-sm font-semibold text-white hover:bg-sky-700 disabled:opacity-50"
          >
            {submitting ? "Running..." : "Predict +1h"}
          </button>
        </form>

        {customResult && (
          <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4 rounded-xl bg-sky-50 p-4 border border-sky-200 text-sm">
            <div>
              <div className="text-xs text-slate-500">Predicted Temp (+1h)</div>
              <div className="font-bold text-navy-900">{customResult.t.temperature_c} ± {customResult.t.uncertainty_c} °C</div>
              <div className="text-xs text-slate-500">24h Range: {customResult.t.tmin_24h_c}..{customResult.t.tmax_24h_c} °C</div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Predicted Rainfall (+1h)</div>
              <div className="font-bold text-navy-900">{customResult.r.rainfall_mm} mm</div>
              <div className="text-xs text-slate-500">Rain Prob: {(customResult.r.rainfall_probability * 100).toFixed(1)}%</div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Predicted Humidity & Pressure</div>
              <div className="font-bold text-navy-900">{customResult.h.humidity_pct}%</div>
              <div className="text-xs text-slate-500">{customResult.h.pressure_hpa} hPa</div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Predicted Wind</div>
              <div className="font-bold text-navy-900">{customResult.w.wind_speed_kmh} km/h</div>
              <div className="text-xs text-slate-500">Direction: {customResult.w.wind_direction_deg}°</div>
            </div>
          </div>
        )}
      </Card>
    </div>
  );
}
