import type { ValuationOut } from "../api/client";
import { fmtBp } from "../lib/format";

/** Feature contributions (LightGBM pred_contrib, bp of spread over the anchor), largest magnitude first. */
export function DriverBars({ drivers, limit = 8 }: { drivers: ValuationOut["drivers"]; limit?: number }) {
  const top = [...drivers].sort((a, b) => Math.abs(b.contribution_bp) - Math.abs(a.contribution_bp)).slice(0, limit);
  const max = Math.max(1e-9, ...top.map((d) => Math.abs(d.contribution_bp)));
  if (top.length === 0) return <p className="text-sm text-slate-500">No feature contributions for this model.</p>;
  return (
    <ul className="space-y-1">
      {top.map((d) => (
        <li key={d.feature} className="grid grid-cols-[10rem_1fr_4rem] items-center gap-2 text-xs">
          <span className="truncate font-mono text-slate-400">{d.feature}</span>
          <div className="relative h-3 bg-slate-800">
            <div
              className={`absolute top-0 h-3 ${d.contribution_bp >= 0 ? "left-1/2 bg-rose-500/70" : "right-1/2 bg-emerald-500/70"}`}
              style={{ width: `${(Math.abs(d.contribution_bp) / max) * 50}%` }}
            />
          </div>
          <span className="num">{fmtBp(d.contribution_bp)}</span>
        </li>
      ))}
    </ul>
  );
}
