import type { ValuationOut } from "../api/client";
import { fmtBp, fmtLevel, fmtPct, fmtPrice } from "../lib/format";
import { Stat } from "./ui";

const MODEL_NAME: Record<string, string> = { A: "A · LightGBM + conformal", C: "C · Matrix baseline" };

export function ValuationCard({ v }: { v: ValuationOut }) {
  return (
    <div className="rounded border border-slate-800 p-3">
      <div className="mb-2 text-sm font-semibold text-slate-300">{MODEL_NAME[v.model] ?? v.model}</div>
      <div className="grid grid-cols-3 gap-3">
        <Stat label="Clean price" value={fmtPrice(v.clean_price)} sub={`dirty ${fmtPrice(v.dirty_price)}`} />
        <Stat label="G-spread bp" value={fmtBp(v.point_spread_bp)} sub={`anchor: ${v.anchor_source}`} />
        <Stat label="Yield" value={fmtPct(v.ytm, 3)} sub={`G-sec ${fmtPct(v.gsec_yield, 3)}`} />
      </div>
      <table className="mt-3 w-full text-xs">
        <thead className="text-slate-500">
          <tr>
            <th className="text-left">Band</th>
            <th className="text-right">Price lo – hi</th>
            <th className="text-right">Spread lo – hi (bp)</th>
          </tr>
        </thead>
        <tbody>
          {v.bands.map((b) => (
            <tr key={b.level}>
              <td>{fmtLevel(b.level)}</td>
              <td className="num">{fmtPrice(b.price_lo)} – {fmtPrice(b.price_hi)}</td>
              <td className="num">{fmtBp(b.spread_lo)} – {fmtBp(b.spread_hi)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="mt-2 text-xs text-slate-500">
        bucket {v.liquidity_bucket} · {v.days_since_trade == null ? "never traded" : `${v.days_since_trade} bd since last trade`}
      </div>
    </div>
  );
}
