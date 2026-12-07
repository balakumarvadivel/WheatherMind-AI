import { useEffect, useState } from "react";
import { apiFetch, getToken, setToken } from "../lib/api";
import { Card, ErrorBanner, PageHeader } from "../components/Ui";

export function SettingsPage() {
  const [health, setHealth] = useState<any>(null);
  const [user, setUser] = useState<any>(null);
  const [email, setEmail] = useState("admin@weathermind.ai");
  const [password, setPassword] = useState("WeatherMindAdmin!2026");
  const [fullName, setFullName] = useState("");
  const [mode, setMode] = useState<"login" | "register">("login");
  const [err, setErr] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);

  function loadSession() {
    apiFetch("/health").then(setHealth).catch(() => {});
    if (getToken()) {
      apiFetch("/auth/me").then(setUser).catch(() => setUser(null));
    } else {
      setUser(null);
    }
  }

  useEffect(() => {
    loadSession();
  }, []);

  async function submitAuth(e: React.FormEvent) {
    e.preventDefault();
    setErr(null);
    setMsg(null);
    try {
      const path = mode === "login" ? "/auth/login" : "/auth/register";
      const body = mode === "login" ? { email, password } : { email, full_name: fullName || "Weather User", password };
      const res = await apiFetch(path, { method: "POST", body: JSON.stringify(body) });
      setToken(res.access_token);
      setUser(res.user);
      setMsg(`Signed in as ${res.user.email} (${res.user.role})`);
    } catch (ex: any) {
      setErr(ex.message);
    }
  }

  return (
    <div className="space-y-6">
      <PageHeader title="System Settings & Access Control" subtitle="Role-based authentication (admin/analyst/viewer) and database diagnostics" />

      {err && <ErrorBanner message={err} />}
      {msg && <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-3 text-sm text-emerald-800">{msg}</div>}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card title="Authentication & RBAC Session" subtitle={user ? `Active: ${user.email} (${user.role})` : "Sign in for model training & ingestion controls"}>
          {user ? (
            <div className="space-y-3 text-sm">
              <div className="rounded-lg bg-sky-50 border border-sky-200 p-3">
                <div><strong>User:</strong> {user.full_name} ({user.email})</div>
                <div><strong>Role:</strong> {user.role}</div>
              </div>
              <button onClick={() => { setToken(null); setUser(null); }} className="rounded-lg border border-slate-300 px-4 py-2 text-xs font-semibold hover:bg-slate-50">
                Sign Out
              </button>
            </div>
          ) : (
            <form onSubmit={submitAuth} className="space-y-3 text-xs">
              <div className="flex gap-2">
                <button type="button" onClick={() => setMode("login")} className={`rounded-lg px-3 py-1 font-semibold ${mode === "login" ? "bg-sky-600 text-white" : "bg-slate-100"}`}>Login</button>
                <button type="button" onClick={() => setMode("register")} className={`rounded-lg px-3 py-1 font-semibold ${mode === "register" ? "bg-sky-600 text-white" : "bg-slate-100"}`}>Register Viewer</button>
              </div>
              {mode === "register" && (
                <label className="block">Full Name<input value={fullName} onChange={(e) => setFullName(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm" /></label>
              )}
              <label className="block">Email<input value={email} onChange={(e) => setEmail(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm" /></label>
              <label className="block">Password<input type="password" value={password} onChange={(e) => setPassword(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm" /></label>
              <button type="submit" className="rounded-lg bg-navy-900 px-4 py-2 text-sm font-semibold text-white">
                {mode === "login" ? "Sign In" : "Create Account"}
              </button>
            </form>
          )}
        </Card>

        <Card title="Backend & Database Diagnostics">
          <pre className="rounded-xl bg-slate-900 p-4 text-xs text-sky-100 overflow-x-auto">
            {JSON.stringify(health, null, 2)}
          </pre>
        </Card>
      </div>
    </div>
  );
}
