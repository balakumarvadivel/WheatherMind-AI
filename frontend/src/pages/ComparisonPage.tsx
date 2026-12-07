import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { apiFetch } from "../lib/api";
import { Card, ErrorBanner, LoadingPanel, PageHeader } from "../components/Ui";

export function ComparisonPage() {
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
  const clfTasks = perf?.tabular?.classification || {};
  const selectedReg = regTasks[task];
  const chartData = selectedReg
    ? Object.entries(selectedReg.candidates || {}).map(([name, info]: [string, any]) => ({
        model: name,
        rmse: info.test?.rmse,
        mae: info.test?.mae,
        r2: info.test?.r2,
        fit_seconds: info.fit_seconds,
      }))
    : [];

  const seqData = Object.entries(perf?.timeseries?.sequence || {}).map(([name, info]: [string, any]) => ({
    model: name,
    rmse_1h: info.test_temp_1h?.rmse,
    rmse_6h: info.test_temp_6h?.rmse,
    rmse_24h: info.test_temp_24h?.rmse,
    fit_seconds: info.fit_seconds,
  }));

  return (
    <div className="space-y-6">
      <PageHeader
        title="Model Comparison"
        subtitle="Untouched chronological test-set metrics across regression, classification, time-series & anomaly models"
        badge={perf?.version}
        actions={
          <select value={task} onChange={(e) => setTask(e.target.value)} className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium">
            {Object.keys(regTasks).map((t) => (
              <option key={t} value={t}>{t}</option>
            ))}
          </select>
        }
      />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card title={`Regression Comparison: ${task}`} subtitle={`Selected Best: ${selectedReg?.best_model || "—"}`}>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="model" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="rmse" fill="#0284c7" name="Test RMSE" />
                <Bar dataKey="mae" fill="#0f2342" name="Test MAE" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card title="Time-Series Sequence Comparison (LSTM / GRU / TFT)" subtitle={`Best Sequence: ${perf?.timeseries?.best_sequence_model || "—"}`}>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={seqData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="model" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="rmse_1h" fill="#7dd3fc" name="+1h Temp RMSE" />
                <Bar dataKey="rmse_6h" fill="#0284c7" name="+6h Temp RMSE" />
                <Bar dataKey="rmse_24h" fill="#0f2342" name="+24h Temp RMSE" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      <Card title="Classification Benchmarks (Rainfall & Extreme Events)">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-100 text-slate-600">
              <tr>
                <th className="p-2">Task</th>
                <th className="p-2">Best Model</th>
                <th className="p-2">Accuracy</th>
                <th className="p-2">Precision</th>
                <th className="p-2">Recall</th>
                <th className="p-2">F1</th>
                <th className="p-2">ROC-AUC</th>
                <th className="p-2">PR-AUC</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {Object.entries(clfTasks).map(([tname, info]: [string, any]) => {
                const tm = info.candidates?.[info.best_model]?.test || {};
                return (
                  <tr key={tname}>
                    <td className="p-2 font-semibold">{tname}</td>
                    <td className="p-2">{info.best_model}</td>
                    <td className="p-2">{tm.accuracy}</td>
                    <td className="p-2">{tm.precision}</td>
                    <td className="p-2">{tm.recall}</td>
                    <td className="p-2">{tm.f1}</td>
                    <td className="p-2">{tm.roc_auc ?? "—"}</td>
                    <td className="p-2">{tm.pr_auc ?? "—"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
