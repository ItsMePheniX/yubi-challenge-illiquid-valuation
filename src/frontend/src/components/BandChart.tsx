import { Area, CartesianGrid, ComposedChart, Legend, Line, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis } from "recharts";
import type { SeriesPoint } from "../lib/series";
import { CHART } from "./ui";

/** Model fair value line, shaded band and observed trade prints over time (spec §8, Bond Detail). */
export function BandChart({ data, levelLabel }: { data: SeriesPoint[]; levelLabel: string }) {
  return (
    <ResponsiveContainer width="100%" height={320}>
      <ComposedChart data={data} margin={{ top: 8, right: 16, bottom: 8, left: 8 }}>
        <CartesianGrid stroke={CHART.grid} />
        <XAxis dataKey="date" stroke={CHART.axis} tick={{ fontSize: 11 }} minTickGap={40} />
        <YAxis stroke={CHART.axis} tick={{ fontSize: 11 }} domain={["auto", "auto"]} width={64} />
        <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155" }} />
        <Legend />
        <Area dataKey="band" name={`${levelLabel} band`} stroke="none" fill={CHART.band} fillOpacity={0.2} isAnimationActive={false} />
        <Line dataKey="point" name="Model fair value" stroke={CHART.a} dot={false} isAnimationActive={false} connectNulls />
        <Scatter dataKey="observed" name="Trade prints" fill={CHART.obs} isAnimationActive={false} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}
