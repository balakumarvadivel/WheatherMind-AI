import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { apiFetch } from "../lib/api";
import { Card, ErrorBanner, LoadingPanel, PageHeader } from "../components/Ui";

export function ExplainabilityPage({ stationCode }: { stationCode: string }) {
  const [perf, setPerf] = useState<any>(null);
  const [localShap, setLocalShap] = useState<any>(null);
  const [target, setTarget] = useState<"temperature" | "rainfall_amount">("temperature");
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    Promise.all([
      apiFetch("/models/performance"),
      apiFetch("/predictions/explain", { method: "POST", body: JSON.stringify({ location_code: stationCode, use_live_context: true }) }),
    ])
      .then(([p, l]) => {
        setPerf(p);
        setLocalShap(l);
      })
      .catch((e) => setErr(e.message))
      .finally(() => setLoading(false));
  }, [stationCode]);

  if (loading) return <LoadingPanel />;
  if (err) return <ErrorBanner message={err} />;

  const globalShap = perf?.shap_global?.[target] || {};
  const localBlock = target === "temperature" ? localShap?.explainability?.temperature : localShap?.explainability?.rainfall;
  const groupData = Object.entries(globalShap.group_share || {}).map(([group, share]: [string, any]) => ({
    group,
    pct: Number((share * 100).toFixed(1)),
  }));

  return (
    <div className="space-y-6">
      <PageHeader
        title="Explainable AI (SHAP Attribution)"
        subtitle="Global feature importance and local prediction explanations. Note: SHAP reflects model feature associations, not physical causation."
        actions={
          <select value={target} onChange={(e) => setTarget(e.target.value as any)} className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium">
            <option value="temperature">Temperature Model</option>
            <option value="rainfall_amount">Rainfall Model</option>
          </select>
        }
      />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card title="Global Mean |SHAP| Importance" subtitle={`Base value: ${globalShap.base_value ?? "—"} (n=${globalShap.sample_size ?? 0})`}>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={(globalShap.top_features || []).slice(0, 10)} layout="vertical" margin={{ left: 90 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="feature" tick={{ fontSize: 10 }} width={120} />
                <Tooltip />
                <Bar dataKey="mean_abs_shap" fill="#0284c7" name="Mean |SHAP|" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card title={`Local Prediction Attribution (${stationCode})`} subtitle={localBlock?.summary || ""}>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={localBlock?.contributions || []} layout="vertical" margin={{ left: 90 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="feature" tick={{ fontSize: 10 }} width={120} />
                <Tooltip />
                <Bar dataKey="shap_value" name="SHAP Contribution">
                  {(localBlock?.contributions || []).map((c: any, idx: number) => (
                    <Cell key={idx} fill={c.shap_value >= 0 ? "#0284c7" : "#0f2342"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      <Card title="Feature Group Attribution Share (%)">
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-6">
          {groupData.map((g) => (
            <div key={g.group} className="rounded-lg bg-sky-50 border border-sky-200 p-3">
              <div className="text-xs text-slate-600">{g.group}</div>
              <div className="mt-1 text-lg font-bold text-navy-900">{g.pct}%</div>
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}
