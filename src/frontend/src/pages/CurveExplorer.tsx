import { useState } from "react";
import { CartesianGrid, ComposedChart, Legend, Line, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis } from "recharts";
import { useCurve } from "../api/hooks";
import { CHART, ErrorBox, Loading, Panel } from "../components/ui";
import { NoRun } from "../components/NoRun";
import { useActiveRun } from "../lib/run";

const CURVE_LABELS: Record<string, string> = { NelsonSiegel: "Nelson–Siegel", Svensson: "Svensson" };
const curveLabel = (kind: string) => {
  const k = kind.replace(/Curve$/, "");
  return CURVE_LABELS[k] ?? k;
};

export function CurveExplorer() {
  const { runId } = useActiveRun();
  const [date, setDate] = useState<string | undefined>(undefined);
  const curve = useCurve(runId, date);

  if (!runId) return <NoRun />;
  if (curve.error) return <ErrorBox error={curve.error} />;
  if (!curve.data) return <Loading what="Loading curve" />;

  const c = curve.data;
  const dates = c.available_dates;
  const idx = Math.max(0, dates.indexOf(c.curve_date));
  const pct = (pts: typeof c.fitted) => pts.map((p) => ({ tenor: p.tenor_years, y: p.yield == null ? null : p.yield * 100 }));

  return (
    <Panel title="G-sec curve" right={<span className="text-xs text-slate-500">{curveLabel(c.kind)} fit on {c.curve_date}</span>}>
      <label className="mb-3 flex items-center gap-3 text-xs text-slate-400">
        Date
        <input aria-label="Curve date" type="range" min={0} max={dates.length - 1} step={1} value={idx}
          onChange={(e) => setDate(dates[Number(e.target.value)])} className="flex-1" />
        <span className="font-mono text-slate-200">{c.curve_date}</span>
      </label>
      <ResponsiveContainer width="100%" height={380}>
        <ComposedChart margin={{ top: 8, right: 16, bottom: 8, left: 8 }}>
          <CartesianGrid stroke={CHART.grid} />
          <XAxis dataKey="tenor" type="number" domain={[0, 30]} stroke={CHART.axis} label={{ value: "tenor (years)", position: "insideBottom", offset: -4, fill: CHART.axis }} />
          <YAxis dataKey="y" domain={["auto", "auto"]} stroke={CHART.axis} unit="%" width={60} />
          <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155" }} /><Legend />
          <Line data={pct(c.fitted)} dataKey="y" name="Fitted" stroke={CHART.a} dot={false} isAnimationActive={false} />
          <Scatter data={pct(c.points)} dataKey="y" name="Benchmarks" fill={CHART.obs} isAnimationActive={false} />
        </ComposedChart>
      </ResponsiveContainer>
    </Panel>
  );
}
