import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { apiFetch } from "../lib/api";
import { Card, ErrorBanner, LoadingPanel, MetricTile, PageHeader } from "../components/Ui";

export function EvaluationPage() {
  const [perf, setPerf] = useState<any>(null);
  const [task, setTask] = useState("temperature");
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    apiFetch("/models/performance")
      .then(setPerf)
      .catch((e) => setErr(e.message))
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <LoadingPanel />;
  if (err) return <ErrorBanner message={err} />;

  const regTasks = perf?.tabular?.regression || {};
  const tInfo = regTasks[task] || {};
  const bestName = tInfo.best_model;
  const cand = tInfo.candidates?.[bestName] || {};
  const tm = cand.test || {};

  return (
    <div className="space-y-6">
      <PageHeader
        title="Model Evaluation & Error Diagnostics"
        subtitle={`Untouched chronological test split (${perf?.dataset?.test_rows?.toLocaleString()} rows)`}
        badge={`${task} • ${bestName}`}
        actions={
          <select value={task} onChange={(e) => setTask(e.target.value)} className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs">
            {Object.keys(regTasks).map((t) => (
              <option key={t} value={t}>{t}</option>
            ))}
          </select>
        }
      />

      <div className="kpi-grid">
        <MetricTile label="Test MAE" value={tm.mae ?? "—"} sub={`Validation MAE: ${cand.validation?.mae ?? "—"}`} />
        <MetricTile label="Test RMSE" value={tm.rmse ?? "—"} sub={`Baseline mean RMSE: ${perf?.validation_gate?.naive_mean_baseline_rmse ?? "—"}`} />
        <MetricTile label="R² Score" value={tm.r2 ?? "—"} sub="Explained variance on test set" />
        <MetricTile label="Forecast Bias" value={tm.bias ?? "—"} sub="Mean (Predicted - Actual)" />
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card title="Actual vs Predicted Scatter (Test Sample)">
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="actual" name="Actual" tick={{ fontSize: 11 }} />
                <YAxis dataKey="predicted" name="Predicted" tick={{ fontSize: 11 }} />
                <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                <Scatter data={cand.actual_vs_predicted || []} fill="#0284c7" />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card title="Residual Error Distribution (Predicted - Actual)">
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={cand.residual_histogram || []}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="bin_center" tick={{ fontSize: 10 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="count" fill="#0f2342" name="Test Samples" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card title="Seasonal Performance Report">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-100 text-slate-600">
              <tr><th className="p-2">Season</th><th className="p-2">MAE</th><th className="p-2">RMSE</th><th className="p-2">R²</th><th className="p-2">Bias</th></tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(cand.seasonal_performance || []).map((s: any) => (
                <tr key={s.season}>
                  <td className="p-2 font-semibold">{s.season}</td>
                  <td className="p-2">{s.mae}</td>
                  <td className="p-2">{s.rmse}</td>
                  <td className="p-2">{s.r2}</td>
                  <td className="p-2">{s.bias}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>

        <Card title="Location-Wise Performance Report">
          <div className="max-h-64 overflow-y-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-100 text-slate-600">
                <tr><th className="p-2">Station</th><th className="p-2">MAE</th><th className="p-2">RMSE</th><th className="p-2">R²</th><th className="p-2">Bias</th></tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {(cand.location_performance || []).map((l: any) => (
                  <tr key={l.location_code}>
                    <td className="p-2 font-semibold">{l.location_name} ({l.location_code})</td>
                    <td className="p-2">{l.mae}</td>
                    <td className="p-2">{l.rmse}</td>
                    <td className="p-2">{l.r2}</td>
                    <td className="p-2">{l.bias}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>
    </div>
  );
}
