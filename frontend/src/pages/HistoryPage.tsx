import { useEffect, useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { apiFetch } from "../lib/api";
import { Card, ErrorBanner, LoadingPanel, PageHeader } from "../components/Ui";

export function HistoryPage({ stationCode }: { stationCode: string }) {
  const [startDate, setStartDate] = useState("");
  const [endDate, setEndDate] = useState("");
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);

  function load() {
    setLoading(true);
    setErr(null);
    const params = new URLSearchParams({ location_code: stationCode, limit: "360" });
    if (startDate) params.set("start_date", startDate);
    if (endDate) params.set("end_date", endDate);
    apiFetch(`/weather/history?${params.toString()}`)
      .then(setData)
      .catch((e) => setErr(e.message))
      .finally(() => setLoading(false));
  }

  useEffect(() => {
    load();
  }, [stationCode]);

  return (
    <div className="space-y-6">
      <PageHeader
        title="Historical Weather Explorer"
        subtitle={`Processed meteorological archive for ${stationCode}`}
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <input type="date" value={startDate} onChange={(e) => setStartDate(e.target.value)} className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs" />
            <input type="date" value={endDate} onChange={(e) => setEndDate(e.target.value)} className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs" />
            <button onClick={load} className="rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-sky-700">Apply Filter</button>
          </div>
        }
      />

      {loading && <LoadingPanel />}
      {err && <ErrorBanner message={err} />}

      {!loading && !err && data && (
        <>
          <Card title={`Temperature & Humidity Series (${data.returned} of ${data.total_matching} rows)`}>
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={data.observations}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="timestamp" tickFormatter={(v) => String(v).slice(0, 10)} tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Line type="monotone" dataKey="temperature_c" stroke="#0284c7" dot={false} strokeWidth={2} name="Temp (°C)" />
                  <Line type="monotone" dataKey="humidity_pct" stroke="#0f2342" dot={false} strokeWidth={1.5} name="Humidity (%)" />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </Card>

          <Card title="Recent Observations Table">
            <div className="overflow-x-auto max-h-80">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-slate-100 text-slate-600">
                  <tr>
                    <th className="p-2">Timestamp (UTC)</th>
                    <th className="p-2">Temp (°C)</th>
                    <th className="p-2">Humidity (%)</th>
                    <th className="p-2">Rain (mm)</th>
                    <th className="p-2">Pressure (hPa)</th>
                    <th className="p-2">Wind (km/h)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {data.observations.slice(-50).reverse().map((r: any, i: number) => (
                    <tr key={i} className="hover:bg-sky-50/50">
                      <td className="p-2 font-mono">{r.timestamp.replace("T", " ").slice(0, 16)}</td>
                      <td className="p-2">{r.temperature_c}</td>
                      <td className="p-2">{r.humidity_pct}</td>
                      <td className="p-2">{r.rainfall_mm}</td>
                      <td className="p-2">{r.pressure_hpa}</td>
                      <td className="p-2">{r.wind_speed_kmh}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </>
      )}
    </div>
  );
}
