import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { MetricsOut, SummaryRow } from "../api/client";
import { useMetrics } from "../api/hooks";
import { CHART, Empty, ErrorBox, Loading, Panel, Segmented } from "../components/ui";
import { fmtBp, fmtFixed, fmtLevel, fmtPct } from "../lib/format";
import { NoRun } from "../components/NoRun";
import { useActiveRun } from "../lib/run";

const tooltip = { contentStyle: { background: "#0f172a", border: "1px solid #334155" } };
const at = (row: SummaryRow | undefined, level: number) => row?.levels.find((l) => Math.abs(l.level - level) < 1e-9);

/** Rows keyed by x with one column per model, the shape Recharts' grouped charts expect. */
function byModel<T>(rows: T[], x: (r: T) => string | number, y: (r: T) => number | null | undefined) {
  const out = new Map<string | number, Record<string, string | number | null>>();
  for (const r of rows) {
    const key = x(r);
    const entry = out.get(key) ?? { x: key };
    entry[(r as { model: string }).model] = y(r) ?? null;
    out.set(key, entry);
  }
  return [...out.values()];
}

function CompareTable({ m, level }: { m: MetricsOut; level: number }) {
  const all = (model: string) => m.summary.find((r) => r.model === model && r.bucket === "ALL");
  const truth = (model: string) => m.truth.find((r) => r.model === model && r.bucket === "ALL");
  const rows: [string, (model: string) => string][] = [
    ["MAE vs next trade (bp)", (x) => fmtBp(all(x)?.mae)],
    ["RMSE vs next trade (bp)", (x) => fmtBp(all(x)?.rmse)],
    ["MAE vs truth (bp)", (x) => fmtBp(truth(x)?.mae_truth)],
    [`Coverage ${fmtLevel(level)}`, (x) => fmtPct(at(all(x), level)?.cov, 1)],
    [`Coverage ${fmtLevel(level)} with ACI`, (x) => fmtPct(at(all(x), level)?.aci_cov, 1)],
    [`Mean width ${fmtLevel(level)} (bp)`, (x) => fmtBp(at(all(x), level)?.width)],
    ["Winkler score (bp)", (x) => fmtFixed(at(all(x), level)?.winkler, 1)],
    ["Pinball loss (bp)", (x) => fmtFixed(at(all(x), level)?.pinball, 2)],
    ["Observations", (x) => String(all(x)?.n ?? "—")],
  ];
  return (
    <table aria-label="A vs C" className="w-full text-sm">
      <thead className="text-slate-500"><tr><th className="text-left">Metric</th><th className="text-right">A · LightGBM</th><th className="text-right">C · Matrix</th></tr></thead>
      <tbody>
        {rows.map(([label, f]) => (
          <tr key={label} className="border-t border-slate-800/60"><td>{label}</td><td className="num">{f("A")}</td><td className="num">{f("C")}</td></tr>
        ))}
      </tbody>
    </table>
  );
}

export function ModelHealth() {
  const { runId } = useActiveRun();
  const metrics = useMetrics(runId);
  const [chosen, setLevel] = useState<number | null>(null);

  if (!runId) return <NoRun />;
  if (metrics.error) return <ErrorBox error={metrics.error} />;
  if (!metrics.data) return <Loading what="Loading metrics" />;

  const m = metrics.data;
  if (m.summary.length === 0) return <Empty>This run has no backtest, so there are no model-health metrics.</Empty>;
  const levels = m.summary[0].levels.map((l) => l.level);
  const level = chosen ?? m.level;
  const buckets = byModel(m.summary.filter((r) => r.bucket !== "ALL"), (r) => r.bucket, (r) => at(r, level)?.cov);
  const calibration = byModel(m.calibration, (r) => r.nominal, (r) => r.empirical);
  const rolling = m.rolling.filter((r) => r.model === "A");
  const hist = m.width_histogram.flatMap((h) =>
    h.counts.map((c, i) => ({ model: h.model, bin: `${Math.round(h.edges[i])}–${Math.round(h.edges[i + 1])}`, count: c })));
  const widths = byModel(hist, (r) => r.bin, (r) => r.count);
  // Zoom coverage axes onto the region around the target so a few points of miscalibration are visible.
  const covDomain: [number, number] = [Math.max(0, Math.floor((Math.min(level, m.level) - 0.15) * 20) / 20), 1];

  return (
    <div className="space-y-4">
      <Panel title="A vs C (all buckets)" right={<Segmented label="Coverage level" value={level} onChange={setLevel}
        options={levels.map((l) => ({ value: l, label: fmtLevel(l) }))} />}>
        <CompareTable m={m} level={level} />
      </Panel>
      <div className="grid gap-4 lg:grid-cols-2">
        <Panel title={`Coverage by liquidity bucket vs ${fmtLevel(level)} target`}>
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={buckets}>
              <CartesianGrid stroke={CHART.grid} /><XAxis dataKey="x" stroke={CHART.axis} /><YAxis domain={covDomain} allowDataOverflow stroke={CHART.axis} />
              <Tooltip {...tooltip} /><Legend />
              <ReferenceLine y={level} stroke={CHART.ref} strokeDasharray="4 4" />
              <Bar dataKey="A" fill={CHART.a} isAnimationActive={false} /><Bar dataKey="C" fill={CHART.c} isAnimationActive={false} />
            </BarChart>
          </ResponsiveContainer>
        </Panel>
        <Panel title="Calibration: empirical vs nominal coverage">
          <ResponsiveContainer width="100%" height={260}>
            <LineChart data={calibration}>
              <CartesianGrid stroke={CHART.grid} />
              <XAxis dataKey="x" type="number" domain={[0, 1]} stroke={CHART.axis} />
              <YAxis domain={[0, 1]} stroke={CHART.axis} />
              <Tooltip {...tooltip} /><Legend />
              <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke={CHART.ref} strokeDasharray="4 4" />
              <Line dataKey="A" stroke={CHART.a} isAnimationActive={false} /><Line dataKey="C" stroke={CHART.c} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </Panel>
        <Panel title={`Rolling ${fmtLevel(m.level)} coverage, model A: static conformal vs ACI`}>
          <ResponsiveContainer width="100%" height={260}>
            <LineChart data={rolling}>
              <CartesianGrid stroke={CHART.grid} /><XAxis dataKey="date" stroke={CHART.axis} minTickGap={40} />
              <YAxis domain={covDomain} allowDataOverflow stroke={CHART.axis} /><Tooltip {...tooltip} /><Legend />
              <ReferenceLine y={m.level} stroke={CHART.ref} strokeDasharray="4 4" />
              <Line dataKey="static" name="static" stroke={CHART.c} dot={false} isAnimationActive={false} />
              <Line dataKey="aci" name="ACI" stroke={CHART.a} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </Panel>
        <Panel title={`Band width distribution (${fmtLevel(m.level)}, bp)`}>
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={widths}>
              <CartesianGrid stroke={CHART.grid} /><XAxis dataKey="x" stroke={CHART.axis} tick={{ fontSize: 10 }} />
              <YAxis stroke={CHART.axis} /><Tooltip {...tooltip} /><Legend />
              <Bar dataKey="A" fill={CHART.a} isAnimationActive={false} /><Bar dataKey="C" fill={CHART.c} isAnimationActive={false} />
            </BarChart>
          </ResponsiveContainer>
          <p className="mt-2 text-xs text-slate-500">
            Both models share the same bin edges. Model C&apos;s matrix bands use one width per liquidity bucket, so its bars fall in only a few bins.
          </p>
        </Panel>
      </div>
    </div>
  );
}
