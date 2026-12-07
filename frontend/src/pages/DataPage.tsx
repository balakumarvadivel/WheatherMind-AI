import { useEffect, useState } from "react";
import { apiFetch } from "../lib/api";
import { Card, ErrorBanner, LoadingPanel, MetricTile, PageHeader } from "../components/Ui";

export function DataPage() {
  const [status, setStatus] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const [ingesting, setIngesting] = useState(false);
  const [provider, setProvider] = useState("open_meteo_archive");
  const [msg, setMsg] = useState<string | null>(null);

  function load() {
    setLoading(true);
    apiFetch("/data/status")
      .then(setStatus)
      .catch((e) => setErr(e.message))
      .finally(() => setLoading(false));
  }

  useEffect(() => {
    load();
  }, []);

  async function runIngest() {
    setIngesting(true);
    setErr(null);
    setMsg(null);
    try {
      const res = await apiFetch("/data/ingest", {
        method: "POST",
        body: JSON.stringify({ provider, incremental: true, run_preprocessing: true }),
      });
      setMsg(`Ingested ${res.ingestion.total_rows} rows across ${res.ingestion.stations_ingested} stations; processed=${res.quality_report?.processed_rows}.`);
      load();
    } catch (e: any) {
      setErr(e.message + " (Sign in as admin/analyst in Settings to run ingestion)");
    } finally {
      setIngesting(false);
    }
  }

  if (loading) return <LoadingPanel />;

  const q = status?.quality_report;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Data Collection & Quality Management"
        subtitle="Multi-source meteorological ingestion, raw/intermediate/processed lineage, and physical range audits"
        actions={
          <div className="flex items-center gap-2">
            <select value={provider} onChange={(e) => setProvider(e.target.value)} className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs">
              <option value="open_meteo_archive">Open-Meteo Archive</option>
              <option value="nasa_power">NASA POWER</option>
            </select>
            <button onClick={runIngest} disabled={ingesting} className="rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-sky-700 disabled:opacity-50">
              {ingesting ? "Ingesting..." : "Incremental Update"}
            </button>
          </div>
        }
      />

      {err && <ErrorBanner message={err} />}
      {msg && <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-3 text-sm text-emerald-800">{msg}</div>}

      <div className="kpi-grid">
        <MetricTile label="Raw Parquet Files" value={status?.raw_files_count ?? 0} sub="Untouched source archives" />
        <MetricTile label="Processed Rows" value={q?.processed_rows?.toLocaleString() ?? "—"} sub={`${q?.locations ?? 0} active stations`} />
        <MetricTile label="Duplicates Removed" value={q?.duplicate_rows_removed ?? 0} sub="Strict timestamp deduplication" />
        <MetricTile label="Date Coverage" value={q ? `${q.date_range.start.slice(0, 10)}` : "—"} sub={q ? `through ${q.date_range.end.slice(0, 10)}` : ""} />
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card title="Configured Meteorological Providers">
          <div className="space-y-2 text-sm">
            {(status?.providers || []).map((p: any) => (
              <div key={p.name} className="flex items-center justify-between rounded-lg border border-slate-100 bg-slate-50 px-3 py-2">
                <span className="font-medium text-navy-900">{p.name}</span>
                <span className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${p.configured ? "bg-emerald-100 text-emerald-800" : "bg-amber-100 text-amber-800"}`}>
                  {p.configured ? "Ready" : "Credentials Needed in .env"}
                </span>
              </div>
            ))}
          </div>
        </Card>

        <Card title="Physical Range Violations & Missingness Audit">
          {q ? (
            <div className="grid grid-cols-2 gap-2 text-xs">
              {Object.entries(q.missing_pct_by_column || {}).map(([col, pct]: [string, any]) => (
                <div key={col} className="flex justify-between rounded bg-slate-50 px-2.5 py-1.5">
                  <span className="font-mono text-slate-700">{col}</span>
                  <span className="font-semibold text-navy-900">{pct}% missing</span>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-sm text-slate-500">No quality audit report generated yet.</p>
          )}
        </Card>
      </div>

      <Card title="Dataset Provenance Manifest (Latest 30 Collects)">
        <div className="overflow-x-auto max-h-72">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-100 text-slate-600">
              <tr>
                <th className="p-2">Location</th>
                <th className="p-2">Source</th>
                <th className="p-2">Range</th>
                <th className="p-2">Rows</th>
                <th className="p-2">SHA-256</th>
                <th className="p-2">Collected At</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(status?.provenance_manifest || []).map((m: any, idx: number) => (
                <tr key={idx}>
                  <td className="p-2 font-semibold">{m.location_code}</td>
                  <td className="p-2">{m.source}</td>
                  <td className="p-2">{m.start_date} .. {m.end_date}</td>
                  <td className="p-2">{m.row_count}</td>
                  <td className="p-2 font-mono">{String(m.sha256).slice(0, 12)}…</td>
                  <td className="p-2">{String(m.collected_at).slice(0, 19)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
