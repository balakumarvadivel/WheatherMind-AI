import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { apiFetch } from "../lib/api";
import { Card, ErrorBanner, LoadingPanel, MetricTile, PageHeader } from "../components/Ui";

export function MonitoringPage() {
  const [mon, setMon] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    apiFetch("/models/monitoring")
      .then(setMon)
      .catch((e) => setErr(e.message))
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <LoadingPanel />;
  if (err) return <ErrorBanner message={err} />;

  const drift = mon?.data_drift || {};
  const fc = mon?.forecast_vs_observed || {};

  return (
    <div className="space-y-6">
      <PageHeader
        title="Model Monitoring & Drift Detection"
        subtitle="Population Stability Index (PSI), concept drift indicators, and forecast-vs-observed accuracy tracking"
        badge={mon?.retrain_recommended ? "Retraining Recommended" : "Healthy"}
      />

      <div className="kpi-grid">
        <MetricTile label="Active Version" value={mon?.active_version || "None"} />
        <MetricTile label="Max Feature PSI" value={drift.max_psi ?? 0} sub={drift.drift_detected ? "Drift >= 0.25 detected" : "Within stability bounds (<0.25)"} tone={drift.drift_detected ? "rose" : "emerald"} />
        <MetricTile label="Baseline Test Temp MAE" value={mon?.baseline_test_temp_mae ?? "—"} sub="°C on chronological test set" />
        <MetricTile label="Matched Forecast Evals" value={fc.evaluated_count ?? 0} sub={fc.reason || ""} />
      </div>

      <Card title="Feature Population Stability Index (Training Reference vs Latest Window)">
        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={drift.features || []}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="feature" tick={{ fontSize: 11 }} />
              <YAxis tick={{ fontSize: 11 }} />
              <Tooltip />
              <Bar dataKey="psi" fill="#0284c7" name="PSI" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Card>

      <Card title="Feature Mean Shift Table">
        <table className="w-full text-left text-xs">
          <thead className="bg-slate-100 text-slate-600">
            <tr><th className="p-2">Feature</th><th className="p-2">PSI</th><th className="p-2">Ref Mean</th><th className="p-2">Recent Mean</th><th className="p-2">Status</th></tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {(drift.features || []).map((f: any) => (
              <tr key={f.feature}>
                <td className="p-2 font-mono font-semibold">{f.feature}</td>
                <td className="p-2">{f.psi}</td>
                <td className="p-2">{f.ref_mean}</td>
                <td className="p-2">{f.recent_mean}</td>
                <td className="p-2">{f.status}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
    </div>
  );
}
