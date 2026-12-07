import { useEffect, useState } from "react";
import { apiFetch } from "../lib/api";
import { Card, ErrorBanner, LoadingPanel, MetricTile, PageHeader } from "../components/Ui";

export function AnomaliesPage({ stationCode }: { stationCode: string }) {
  const [data, setData] = useState<any>(null);
  const [perf, setPerf] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    Promise.all([apiFetch(`/anomalies?location_code=${encodeURIComponent(stationCode)}&limit=200`), apiFetch("/models/performance").catch(() => null)])
      .then(([a, p]) => {
        setData(a);
        setPerf(p);
      })
      .catch((e) => setErr(e.message))
      .finally(() => setLoading(false));
  }, [stationCode]);

  if (loading) return <LoadingPanel />;
  if (err) return <ErrorBanner message={err} />;

  const anomSummary = perf?.anomaly || {};

  return (
    <div className="space-y-6">
      <PageHeader
        title="Weather Anomaly Detection"
        subtitle={`Consensus detection using Isolation Forest, Local Outlier Factor (LOF), and PyTorch Autoencoder for ${stationCode}`}
      />

      <div className="kpi-grid">
        <MetricTile label="Isolation Forest Rate" value={anomSummary.isolation_forest ? `${(anomSummary.isolation_forest.test_anomaly_rate * 100).toFixed(2)}%` : "—"} sub="Test split detection rate" />
        <MetricTile label="LOF Rate" value={anomSummary.local_outlier_factor ? `${(anomSummary.local_outlier_factor.test_anomaly_rate * 100).toFixed(2)}%` : "—"} sub="Density-based novelty detector" />
        <MetricTile label="Autoencoder Rate" value={anomSummary.autoencoder ? `${(anomSummary.autoencoder.test_anomaly_rate * 100).toFixed(2)}%` : "—"} sub={`98th pct thresh: ${anomSummary.autoencoder?.threshold_98pct ?? "—"}`} />
        <MetricTile label="Consensus Anomalies" value={data?.detected_in_recent_window?.length ?? 0} sub="Flagged in last 200 hours" />
      </div>

      <Card title="Detected Anomalies in Recent 200-Hour Window">
        <div className="overflow-x-auto max-h-96">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-100 text-slate-600">
              <tr>
                <th className="p-2">Timestamp</th>
                <th className="p-2">Temp (°C)</th>
                <th className="p-2">Rain (mm)</th>
                <th className="p-2">Pressure (hPa)</th>
                <th className="p-2">Wind (km/h)</th>
                <th className="p-2">ISO</th>
                <th className="p-2">LOF</th>
                <th className="p-2">Autoencoder</th>
                <th className="p-2">Votes</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(data?.detected_in_recent_window || []).map((r: any, i: number) => (
                <tr key={i} className={r.consensus_votes >= 2 ? "bg-rose-50/70" : ""}>
                  <td className="p-2 font-mono">{String(r.timestamp).slice(0, 16)}</td>
                  <td className="p-2">{r.temperature_c}</td>
                  <td className="p-2">{r.rainfall_mm}</td>
                  <td className="p-2">{r.pressure_hpa}</td>
                  <td className="p-2">{r.wind_speed_kmh}</td>
                  <td className="p-2">{r.isolation_forest ? "Yes" : "No"}</td>
                  <td className="p-2">{r.lof ? "Yes" : "No"}</td>
                  <td className="p-2">{r.autoencoder ? `Yes (${r.ae_error})` : "No"}</td>
                  <td className="p-2 font-bold">{r.consensus_votes}/3</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
