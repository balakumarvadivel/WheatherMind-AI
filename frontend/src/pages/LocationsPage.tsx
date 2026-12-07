import { useState } from "react";
import { apiFetch } from "../lib/api";
import { Card, ErrorBanner, PageHeader } from "../components/Ui";
import { StationMap, StationPoint } from "../components/StationMap";

export function LocationsPage({
  stations,
  selectedCode,
  onSelectStation,
  onReloadStations,
}: {
  stations: StationPoint[];
  selectedCode: string;
  onSelectStation: (code: string) => void;
  onReloadStations: () => void;
}) {
  const [scope, setScope] = useState<string>("all");
  const [geoQuery, setGeoQuery] = useState("");
  const [geoResults, setGeoResults] = useState<any[]>([]);
  const [code, setCode] = useState("TN-VLR");
  const [name, setName] = useState("Vellore");
  const [lat, setLat] = useState("12.9165");
  const [lon, setLon] = useState("79.1325");
  const [err, setErr] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);

  const filtered = scope === "all" ? stations : stations.filter((s) => s.scope === scope);

  async function searchGeo(e: React.FormEvent) {
    e.preventDefault();
    const res = await apiFetch(`/locations/geocode?q=${encodeURIComponent(geoQuery)}`);
    setGeoResults(res.results || []);
  }

  async function createStation(e: React.FormEvent) {
    e.preventDefault();
    setErr(null);
    setMsg(null);
    try {
      await apiFetch("/locations", {
        method: "POST",
        body: JSON.stringify({ code, name, latitude: Number(lat), longitude: Number(lon), region: "Tamil Nadu", country: "India", scope: "tamil_nadu" }),
      });
      setMsg(`Added station ${name} (${code})`);
      onReloadStations();
    } catch (ex: any) {
      setErr(ex.message + " (Sign in as admin/analyst in Settings)");
    }
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Geographical Station Management"
        subtitle="Tamil Nadu priority stations, India reference cities, and international benchmarks"
        actions={
          <select value={scope} onChange={(e) => setScope(e.target.value)} className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs">
            <option value="all">All Regions ({stations.length})</option>
            <option value="tamil_nadu">Tamil Nadu</option>
            <option value="india">India</option>
            <option value="international">International</option>
          </select>
        }
      />

      {err && <ErrorBanner message={err} />}
      {msg && <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-3 text-sm text-emerald-800">{msg}</div>}

      <Card title="Interactive Station Map">
        <StationMap stations={filtered} selectedCode={selectedCode} onSelect={onSelectStation} heightClass="h-80" />
      </Card>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card title="Geocode Search (Open-Meteo)">
          <form onSubmit={searchGeo} className="flex gap-2">
            <input value={geoQuery} onChange={(e) => setGeoQuery(e.target.value)} placeholder="Search city (e.g. Thanjavur, London)..." className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-sm" />
            <button type="submit" className="rounded-lg bg-sky-600 px-4 py-2 text-sm font-semibold text-white">Search</button>
          </form>
          <div className="mt-3 space-y-2 text-xs">
            {geoResults.map((r, i) => (
              <div key={i} className="flex items-center justify-between rounded-lg bg-slate-50 p-2">
                <span>{r.name}, {r.admin1 || ""} ({r.country})</span>
                <button
                  type="button"
                  onClick={() => {
                    setName(r.name);
                    setLat(String(r.latitude));
                    setLon(String(r.longitude));
                    setCode(`LOC-${String(r.name).slice(0, 4).toUpperCase()}`);
                  }}
                  className="text-sky-700 font-semibold hover:underline"
                >
                  Use Coords ({r.latitude.toFixed(2)}, {r.longitude.toFixed(2)})
                </button>
              </div>
            ))}
          </div>
        </Card>

        <Card title="Register New Monitoring Location">
          <form onSubmit={createStation} className="grid grid-cols-2 gap-3 text-xs">
            <label>Code<input value={code} onChange={(e) => setCode(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-sm" /></label>
            <label>Name<input value={name} onChange={(e) => setName(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-sm" /></label>
            <label>Latitude<input value={lat} onChange={(e) => setLat(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-sm" /></label>
            <label>Longitude<input value={lon} onChange={(e) => setLon(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-sm" /></label>
            <button type="submit" className="col-span-2 rounded-lg bg-navy-900 py-2 text-sm font-semibold text-white hover:bg-navy-800">
              Add Station to Database
            </button>
          </form>
        </Card>
      </div>
    </div>
  );
}
