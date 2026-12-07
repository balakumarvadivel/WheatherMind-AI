import { useEffect, useState } from "react";
import { BrowserRouter, NavLink, Route, Routes } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Brain,
  CloudSun,
  Database,
  FlaskConical,
  Gauge,
  History,
  LayoutDashboard,
  MapPin,
  Menu,
  Scale,
  Settings,
  ShieldAlert,
  X,
} from "lucide-react";
import { apiFetch } from "./lib/api";
import { StationPoint } from "./components/StationMap";
import { OverviewPage } from "./pages/OverviewPage";
import { ForecastingPage } from "./pages/ForecastingPage";
import { HistoryPage } from "./pages/HistoryPage";
import { DataPage } from "./pages/DataPage";
import { EdaPage } from "./pages/EdaPage";
import { TrainingPage } from "./pages/TrainingPage";
import { ComparisonPage } from "./pages/ComparisonPage";
import { EvaluationPage } from "./pages/EvaluationPage";
import { ExplainabilityPage } from "./pages/ExplainabilityPage";
import { ExtremeWeatherPage } from "./pages/ExtremeWeatherPage";
import { AnomaliesPage } from "./pages/AnomaliesPage";
import { MonitoringPage } from "./pages/MonitoringPage";
import { LocationsPage } from "./pages/LocationsPage";
import { SettingsPage } from "./pages/SettingsPage";

const NAV_ITEMS = [
  { to: "/", label: "Overview", icon: LayoutDashboard },
  { to: "/forecasting", label: "Forecasting", icon: CloudSun },
  { to: "/history", label: "Historical Explorer", icon: History },
  { to: "/data", label: "Data Management", icon: Database },
  { to: "/eda", label: "EDA Analytics", icon: BarChart3 },
  { to: "/training", label: "ML Training Lab", icon: FlaskConical },
  { to: "/comparison", label: "Model Comparison", icon: Scale },
  { to: "/evaluation", label: "Model Evaluation", icon: Gauge },
  { to: "/explainability", label: "Explainable AI", icon: Brain },
  { to: "/extreme-weather", label: "Extreme Weather", icon: AlertTriangle },
  { to: "/anomalies", label: "Anomaly Detection", icon: ShieldAlert },
  { to: "/monitoring", label: "Model Monitoring", icon: Activity },
  { to: "/locations", label: "Locations", icon: MapPin },
  { to: "/settings", label: "Settings", icon: Settings },
];

export default function App() {
  const [stations, setStations] = useState<StationPoint[]>([]);
  const [stationCode, setStationCode] = useState("TN-CHN");
  const [mobileOpen, setMobileOpen] = useState(false);

  function loadStations() {
    apiFetch("/locations")
      .then((res) => setStations(res.locations || []))
      .catch(() => {});
  }

  useEffect(() => {
    loadStations();
  }, []);

  const SidebarContent = (
    <div className="flex h-full flex-col bg-navy-900 text-slate-100">
      <div className="flex items-center justify-between border-b border-navy-700 px-5 py-4">
        <div>
          <div className="text-base font-bold tracking-tight text-white">WeatherMind AI</div>
          <div className="text-[11px] text-sky-300">ML Meteorological Platform</div>
        </div>
        <button onClick={() => setMobileOpen(false)} className="lg:hidden text-slate-300">
          <X className="h-5 w-5" />
        </button>
      </div>

      <div className="border-b border-navy-700 px-4 py-3">
        <label className="block text-[11px] font-medium uppercase tracking-wider text-sky-200 mb-1">
          Active Station
        </label>
        <select
          value={stationCode}
          onChange={(e) => setStationCode(e.target.value)}
          className="w-full rounded-lg border border-navy-700 bg-navy-950 px-2.5 py-1.5 text-xs text-white"
        >
          {stations.length ? (
            stations.map((s) => (
              <option key={s.code} value={s.code}>
                {s.name} ({s.code})
              </option>
            ))
          ) : (
            <option value="TN-CHN">Chennai (TN-CHN)</option>
          )}
        </select>
      </div>

      <nav className="sidebar-scroll flex-1 space-y-0.5 px-3 py-3">
        {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
          <NavLink
            key={to}
            to={to}
            end={to === "/"}
            onClick={() => setMobileOpen(false)}
            className={({ isActive }) =>
              `flex items-center gap-2.5 rounded-lg px-3 py-2 text-xs font-medium transition ${
                isActive ? "bg-sky-600 text-white shadow-sm" : "text-slate-300 hover:bg-navy-800 hover:text-white"
              }`
            }
          >
            <Icon className="h-4 w-4 shrink-0" />
            <span>{label}</span>
          </NavLink>
        ))}
      </nav>
    </div>
  );

  return (
    <BrowserRouter>
      <div className="app-shell">
        <aside className="hidden lg:block sticky top-0 h-dvh border-r border-slate-200">
          {SidebarContent}
        </aside>

        {mobileOpen && (
          <div className="fixed inset-0 z-50 flex lg:hidden">
            <div className="w-64 shadow-xl">{SidebarContent}</div>
            <div className="flex-1 bg-slate-900/40" onClick={() => setMobileOpen(false)} />
          </div>
        )}

        <div className="flex min-w-0 flex-col bg-slate-50">
          <header className="flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3 lg:hidden">
            <button onClick={() => setMobileOpen(true)} className="rounded-lg border border-slate-200 p-1.5 text-navy-900">
              <Menu className="h-5 w-5" />
            </button>
            <span className="text-sm font-bold text-navy-900">WeatherMind AI</span>
            <span className="rounded bg-sky-100 px-2 py-0.5 text-xs font-semibold text-sky-800">{stationCode}</span>
          </header>

          <main className="mx-auto w-full max-w-7xl flex-1 p-5 sm:p-7">
            <Routes>
              <Route path="/" element={<OverviewPage stationCode={stationCode} stations={stations} onSelectStation={setStationCode} />} />
              <Route path="/forecasting" element={<ForecastingPage stationCode={stationCode} />} />
              <Route path="/history" element={<HistoryPage stationCode={stationCode} />} />
              <Route path="/data" element={<DataPage />} />
              <Route path="/eda" element={<EdaPage />} />
              <Route path="/training" element={<TrainingPage />} />
              <Route path="/comparison" element={<ComparisonPage />} />
              <Route path="/evaluation" element={<EvaluationPage />} />
              <Route path="/explainability" element={<ExplainabilityPage stationCode={stationCode} />} />
              <Route path="/extreme-weather" element={<ExtremeWeatherPage stationCode={stationCode} />} />
              <Route path="/anomalies" element={<AnomaliesPage stationCode={stationCode} />} />
              <Route path="/monitoring" element={<MonitoringPage />} />
              <Route path="/locations" element={<LocationsPage stations={stations} selectedCode={stationCode} onSelectStation={setStationCode} onReloadStations={loadStations} />} />
              <Route path="/settings" element={<SettingsPage />} />
            </Routes>
          </main>
        </div>
      </div>
    </BrowserRouter>
  );
}
