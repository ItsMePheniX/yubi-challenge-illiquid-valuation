import { useState, type FormEvent } from "react";
import { useCreateRun, useRunDetail } from "../api/hooks";
import { Empty, ErrorBox, Loading, Panel, Segmented } from "../components/ui";
import { fmtBp, fmtPct } from "../lib/format";
import { useActiveRun } from "../lib/run";

export const SCENARIOS = ["base", "rate_shock", "credit_stress", "downgrades", "sparse"];

export type RunFormValues =
  | { source: "synthetic"; scenario: string; seed: number; n_issuers?: number; n_days?: number; backtest: boolean }
  | { source: "upload"; bonds: File; trades: File; gsec_curve: File; valuation_date?: string; backtest: boolean };

/** Multipart body for POST /api/runs (field names match the API's form parameters). */
export function buildRunForm(v: RunFormValues): FormData {
  const fd = new FormData();
  fd.set("backtest", String(v.backtest));
  if (v.source === "synthetic") {
    fd.set("scenario", v.scenario);
    fd.set("seed", String(v.seed));
    if (v.n_issuers) fd.set("n_issuers", String(v.n_issuers));
    if (v.n_days) fd.set("n_days", String(v.n_days));
  } else {
    fd.set("bonds", v.bonds);
    fd.set("trades", v.trades);
    fd.set("gsec_curve", v.gsec_curve);
    if (v.valuation_date) fd.set("valuation_date", v.valuation_date);
  }
  return fd;
}

const input = "rounded border border-slate-700 bg-slate-950 px-2 py-1 text-sm";

function NewRun() {
  const create = useCreateRun();
  const [source, setSource] = useState<"synthetic" | "upload">("synthetic");
  const [scenario, setScenario] = useState("base");
  const [seed, setSeed] = useState(42);
  const [nIssuers, setNIssuers] = useState("");
  const [backtest, setBacktest] = useState(true);
  const [files, setFiles] = useState<Partial<Record<"bonds" | "trades" | "gsec_curve", File>>>({});
  const [valuationDate, setValuationDate] = useState("");

  const ready = source === "synthetic" || (files.bonds && files.trades && files.gsec_curve);
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (!ready) return;
    const values: RunFormValues = source === "synthetic"
      ? { source, scenario, seed, n_issuers: nIssuers ? Number(nIssuers) : undefined, backtest }
      : { source, bonds: files.bonds!, trades: files.trades!, gsec_curve: files.gsec_curve!, valuation_date: valuationDate || undefined, backtest };
    create.mutate(buildRunForm(values));
  };

  return (
    <Panel title="New run" right={<Segmented label="Run source" value={source} onChange={setSource}
      options={[{ value: "synthetic", label: "Synthetic scenario" }, { value: "upload", label: "Upload files" }]} />}>
      <form onSubmit={submit} className="flex flex-wrap items-end gap-4">
        {source === "synthetic" ? (
          <>
            <label className="text-xs text-slate-400">Scenario<br />
              <select aria-label="Scenario" className={input} value={scenario} onChange={(e) => setScenario(e.target.value)}>
                {SCENARIOS.map((s) => <option key={s} value={s}>{s}</option>)}
              </select>
            </label>
            <label className="text-xs text-slate-400">Seed<br />
              <input aria-label="Seed" type="number" min={0} className={`${input} w-24`} value={seed} onChange={(e) => setSeed(Number(e.target.value))} />
            </label>
            <label className="text-xs text-slate-400">Issuers (blank = default)<br />
              <input aria-label="Issuers" type="number" min={1} className={`${input} w-28`} value={nIssuers} onChange={(e) => setNIssuers(e.target.value)} />
            </label>
          </>
        ) : (
          <>
            {(["bonds", "trades", "gsec_curve"] as const).map((k) => (
              <label key={k} className="text-xs text-slate-400">{k}.csv<br />
                <input aria-label={`${k} file`} type="file" accept=".csv,.parquet" className="text-xs"
                  onChange={(e) => setFiles((f) => ({ ...f, [k]: e.target.files?.[0] }))} />
              </label>
            ))}
            <label className="text-xs text-slate-400">Valuation date (optional)<br />
              <input aria-label="Valuation date" type="date" className={input} value={valuationDate} onChange={(e) => setValuationDate(e.target.value)} />
            </label>
          </>
        )}
        <label className="flex items-center gap-2 text-xs text-slate-400">
          <input aria-label="Run backtest" type="checkbox" checked={backtest} onChange={(e) => setBacktest(e.target.checked)} /> walk-forward backtest
        </label>
        <button type="submit" disabled={!ready || create.isPending} className="rounded bg-sky-700 px-4 py-1.5 text-sm text-white disabled:opacity-40">
          {create.isPending ? "Starting…" : "Start run"}
        </button>
      </form>
      {create.error && <div className="mt-3"><ErrorBox error={create.error} /></div>}
      {create.data && <p className="mt-3 text-sm text-emerald-400">Started {create.data.run_id} ({create.data.state}).</p>}
    </Panel>
  );
}

function RunDetailPanel({ runId }: { runId: string }) {
  const detail = useRunDetail(runId);
  const { choose } = useActiveRun();
  if (detail.error) return <ErrorBox error={detail.error} />;
  if (!detail.data) return <Loading what="Loading run" />;
  const d = detail.data;
  const v = d.validation;
  return (
    <Panel title={`Run ${d.run_id}`} right={d.state === "done" && (
      <button type="button" onClick={() => choose(d.run_id)} className="rounded bg-slate-800 px-3 py-1 text-xs hover:bg-slate-700">Use this run</button>)}>
      <div className="grid gap-4 md:grid-cols-3">
        <div className="text-sm">
          <div>State: <b>{d.state}</b>{d.error && <span className="text-rose-300"> · {d.error}</span>}</div>
          <div>As of: {d.as_of ?? "—"} · valued {d.n_valued ?? "—"} · rejects {d.n_rejects ?? "—"}</div>
          {Object.keys(d.timings).length > 0 && (
            <div className="text-xs text-slate-500">{Object.entries(d.timings).map(([k, s]) => `${k} ${s.toFixed(1)}s`).join(" · ")}</div>
          )}
          {d.warnings.map((w) => <div key={w} className="text-xs text-amber-300">⚠ {w}</div>)}
        </div>
        <div className="text-sm">
          {d.headline.map((h) => (
            <div key={h.model}>Model {h.model}: MAE {fmtBp(h.mae)} bp · {h.levels.map((l) => `cov${Math.round(l.level * 100)} ${fmtPct(l.cov, 1)}`).join(" · ")}</div>
          ))}
        </div>
        <div className="text-xs text-slate-400">
          {v && Object.entries(v.by_reason).map(([reason, n]) => <div key={reason}>{reason}: {n}</div>)}
        </div>
      </div>
      {v && v.rejects.length > 0 && (
        <div className="mt-3 max-h-64 overflow-auto">
          <table aria-label="Rejects" className="w-full text-xs">
            <thead className="sticky top-0 bg-slate-900 text-slate-500"><tr><th className="text-left">File</th><th className="text-left">Row</th><th className="text-left">Record</th><th className="text-left">Reason</th></tr></thead>
            <tbody>
              {v.rejects.map((r, i) => (
                <tr key={i} className="border-t border-slate-800/60"><td>{r.file}</td><td>{r.row ?? "—"}</td><td className="font-mono">{r.record_id ?? "—"}</td><td>{r.reason}</td></tr>
              ))}
            </tbody>
          </table>
          {v.n_rejects > v.rejects.length && <p className="text-xs text-slate-500">Showing {v.rejects.length} of {v.n_rejects} rejects.</p>}
        </div>
      )}
    </Panel>
  );
}

export function Runs() {
  const { runs, runId: active } = useActiveRun();
  const [selected, setSelected] = useState<string | null>(null);
  const shown = selected ?? active ?? null;
  return (
    <div className="space-y-4">
      <NewRun />
      <Panel title="Runs">
        {runs.error ? <ErrorBox error={runs.error} /> : !runs.data ? <Loading /> : runs.data.length === 0 ? <Empty>No runs yet.</Empty> : (
          <table className="w-full text-sm">
            <thead className="text-slate-500"><tr><th className="text-left">Run</th><th className="text-left">State</th><th className="text-left">Source</th><th className="text-left">Scenario</th><th className="text-right">Seed</th><th className="text-right">Valued</th><th className="text-right">Rejects</th><th className="text-left">Created</th></tr></thead>
            <tbody>
              {runs.data.map((r) => (
                <tr key={r.run_id} onClick={() => setSelected(r.run_id)}
                  className={`cursor-pointer border-t border-slate-800/60 hover:bg-slate-800/60 ${shown === r.run_id ? "bg-slate-800/40" : ""}`}>
                  <td className="font-mono">{r.run_id}{r.run_id === active && <span className="ml-2 text-xs text-sky-400">active</span>}</td>
                  <td>{r.state}</td><td>{r.spec.source}</td><td>{r.spec.scenario}</td>
                  <td className="num">{r.spec.seed}</td><td className="num">{r.n_valued ?? "—"}</td><td className="num">{r.n_rejects ?? "—"}</td>
                  <td className="text-xs">{r.created_at ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Panel>
      {shown && <RunDetailPanel runId={shown} />}
    </div>
  );
}
