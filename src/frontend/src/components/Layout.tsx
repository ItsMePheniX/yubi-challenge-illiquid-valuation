import type { ReactNode } from "react";
import { useActiveRun } from "../lib/run";
import { hrefFor, type Route } from "../lib/route";

const NAV: { route: Route; label: string }[] = [
  { route: { page: "monitor" }, label: "Market Monitor" },
  { route: { page: "workbench" }, label: "Pricing Workbench" },
  { route: { page: "health" }, label: "Model Health" },
  { route: { page: "curve" }, label: "Curve Explorer" },
  { route: { page: "runs" }, label: "Runs" },
];

export function Layout({ route, children }: { route: Route; children: ReactNode }) {
  const { runId, choose, runs } = useActiveRun();
  const done = (runs.data ?? []).filter((r) => r.state === "done");
  const busy = (runs.data ?? []).filter((r) => r.state === "queued" || r.state === "running").length;
  const current = route.page === "bond" ? "monitor" : route.page;
  return (
    <div className="min-h-screen bg-slate-950 text-slate-200">
      <header className="flex flex-wrap items-center gap-6 border-b border-slate-800 bg-slate-900 px-6 py-3">
        <span className="font-semibold text-sky-400">Illiquid Bond Desk</span>
        <nav className="flex gap-1">
          {NAV.map((n) => (
            <a
              key={n.route.page}
              href={hrefFor(n.route)}
              aria-current={current === n.route.page ? "page" : undefined}
              className={`rounded px-3 py-1 text-sm ${current === n.route.page ? "bg-slate-800 text-white" : "text-slate-400 hover:text-white"}`}
            >
              {n.label}
            </a>
          ))}
        </nav>
        <label className="ml-auto flex items-center gap-2 text-xs text-slate-400">
          Run
          <select
            aria-label="Active run"
            className="rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-slate-200"
            value={runId ?? ""}
            onChange={(e) => choose(e.target.value || null)}
          >
            {done.length === 0 && <option value="">no finished run</option>}
            {done.map((r) => (
              <option key={r.run_id} value={r.run_id}>
                {r.run_id} · {r.spec.scenario} · seed {r.spec.seed}
              </option>
            ))}
          </select>
          {busy > 0 && <span className="text-amber-300">{busy} running</span>}
        </label>
      </header>
      <main className="mx-auto max-w-[1600px] space-y-4 p-6">{children}</main>
    </div>
  );
}
