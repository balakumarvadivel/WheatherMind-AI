import { useEffect, useState } from "react";
import { apiFetch } from "../lib/api";
import { Card, ErrorBanner, LoadingPanel, PageHeader } from "../components/Ui";

export function TrainingPage() {
  const [status, setStatus] = useState<any>(null);
  const [exps, setExps] = useState<any>(null);
  const [fast, setFast] = useState(true);
  const [trials, setTrials] = useState(3);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  function refresh() {
    Promise.all([apiFetch("/models/train/status"), apiFetch("/models/experiments")])
      .then(([s, e]) => {
        setStatus(s);
        setExps(e);
      })
      .catch((e) => setErr(e.message))
      .finally(() => setLoading(false));
  }

  useEffect(() => {
    refresh();
    const id = setInterval(refresh, 4000);
    return () => clearInterval(id);
  }, []);

  async function startTraining() {
    setErr(null);
    try {
      await apiFetch("/models/train", { method: "POST", body: JSON.stringify({ fast, n_trials: trials, use_mlflow: true }) });
      refresh();
    } catch (e: any) {
      setErr(e.message + " (Requires admin/analyst sign-in in Settings)");
    }
  }

  if (loading) return <LoadingPanel />;

  return (
    <div className="space-y-6">
      <PageHeader
        title="ML Training Laboratory"
        subtitle="Chronological train/val/test splitting, Optuna hyperparameter optimization, early stopping & MLflow tracking"
        badge={status?.running ? "Training Running" : "Idle"}
      />

      {err && <ErrorBanner message={err} />}

      <Card title="Launch Training Run" subtitle="Trains Temperature, Rainfall, Humidity, Wind, Extreme Weather, Time-Series (ARIMA/SARIMAX/LSTM/GRU/TFT) & Anomaly models">
        <div className="flex flex-wrap items-center gap-4">
          <label className="flex items-center gap-2 text-sm text-slate-700">
            <input type="checkbox" checked={fast} onChange={(e) => setFast(e.target.checked)} className="rounded border-slate-300" />
            Fast tuning mode
          </label>
          <label className="flex items-center gap-2 text-sm text-slate-700">
            Optuna trials:
            <input type="number" min={1} max={20} value={trials} onChange={(e) => setTrials(Number(e.target.value))} className="w-20 rounded-lg border border-slate-300 px-2.5 py-1 text-sm" />
          </label>
          <button
            onClick={startTraining}
            disabled={status?.running}
            className="rounded-lg bg-sky-600 px-4 py-2 text-sm font-semibold text-white hover:bg-sky-700 disabled:opacity-50"
          >
            {status?.running ? "Training in Progress..." : "Start Training Pipeline"}
          </button>
        </div>

        <div className="mt-4 rounded-xl bg-navy-950 p-4 font-mono text-xs text-sky-100 max-h-64 overflow-y-auto">
          {(status?.logs || ["No active training logs in this session."]).map((line: string, i: number) => (
            <div key={i}>{line}</div>
          ))}
        </div>
      </Card>

      <Card title="Model Version & Experiment History" subtitle={`MLflow URI: ${exps?.mlflow_tracking_uri || "local"}`}>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-100 text-slate-600">
              <tr>
                <th className="p-2">Version</th>
                <th className="p-2">Best Temp Model</th>
                <th className="p-2">Temp RMSE</th>
                <th className="p-2">Temp R²</th>
                <th className="p-2">Best Sequence</th>
                <th className="p-2">Validated</th>
                <th className="p-2">Trained At</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(exps?.registry_history || []).slice().reverse().map((h: any) => (
                <tr key={h.version}>
                  <td className="p-2 font-mono font-semibold">{h.version}</td>
                  <td className="p-2">{h.best_temp_model}</td>
                  <td className="p-2">{h.temp_rmse}</td>
                  <td className="p-2">{h.temp_r2}</td>
                  <td className="p-2">{h.best_ts_model || "—"}</td>
                  <td className="p-2">
                    <span className={`rounded-full px-2 py-0.5 text-xs font-semibold ${h.passed_validation ? "bg-emerald-100 text-emerald-800" : "bg-rose-100 text-rose-800"}`}>
                      {h.passed_validation ? "Promoted" : "Rejected"}
                    </span>
                  </td>
                  <td className="p-2">{String(h.trained_at).slice(0, 19)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
