import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { apiFetch } from "../lib/api";
import { Card, ErrorBanner, LoadingPanel, PageHeader } from "../components/Ui";

export function EdaPage() {
  const [eda, setEda] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    apiFetch("/analytics/eda")
      .then(setEda)
      .catch((e) => setErr(e.message))
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <LoadingPanel />;
  if (err) return <ErrorBanner message={err} />;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Exploratory Data Analysis (EDA)"
        subtitle={`Computed across ${eda.rows_processed?.toLocaleString()} validated hourly observations from ${eda.locations_count} stations`}
        badge={`${eda.date_range?.start?.slice(0, 10)} → ${eda.date_range?.end?.slice(0, 10)}`}
      />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card title="Temperature Distribution (°C)">
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={eda.distributions?.temperature_c || []}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="label" tick={{ fontSize: 10 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="count" fill="#0284c7" name="Hours" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card title="Monthly Rainfall & Temperature Pattern">
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={eda.monthly_patterns || []}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="month" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="total_rainfall_mm" fill="#0ea5e9" name="Total Rain (mm)" />
                <Bar dataKey="mean_temp_c" fill="#0f2342" name="Mean Temp (°C)" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card title={`Seasonal Decomposition (${eda.seasonal_decomposition?.station || ""})`}>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={eda.seasonal_decomposition?.points || []}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="date" tickFormatter={(v) => String(v).slice(5)} tick={{ fontSize: 10 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Line type="monotone" dataKey="observed" stroke="#94a3b8" dot={false} name="Observed" />
                <Line type="monotone" dataKey="trend" stroke="#0f2342" dot={false} strokeWidth={2} name="Trend" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card title="Wind Rose Sector Distribution">
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={eda.wind_rose || []}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="direction" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="share_pct" fill="#0284c7" name="Share (%)" />
                <Bar dataKey="mean_speed_kmh" fill="#0f2342" name="Mean Speed (km/h)" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      <Card title="Station Climate Comparison">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-100 text-slate-600">
              <tr>
                <th className="p-2">Code</th>
                <th className="p-2">Location</th>
                <th className="p-2">Mean Temp (°C)</th>
                <th className="p-2">Min / Max (°C)</th>
                <th className="p-2">Total Rain (mm)</th>
                <th className="p-2">Humidity (%)</th>
                <th className="p-2">Heavy Rain Hrs</th>
                <th className="p-2">Heatwave Hrs</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(eda.location_comparison || []).map((r: any) => (
                <tr key={r.location_code}>
                  <td className="p-2 font-semibold">{r.location_code}</td>
                  <td className="p-2">{r.location_name}</td>
                  <td className="p-2">{r.mean_temp_c}</td>
                  <td className="p-2">{r.min_temp_c} / {r.max_temp_c}</td>
                  <td className="p-2">{r.total_rainfall_mm}</td>
                  <td className="p-2">{r.mean_humidity_pct}</td>
                  <td className="p-2">{r.heavy_rain_hours}</td>
                  <td className="p-2">{r.heatwave_hours}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
