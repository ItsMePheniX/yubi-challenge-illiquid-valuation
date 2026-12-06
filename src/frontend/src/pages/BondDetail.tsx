import { useMemo, useState } from "react";
import { useBond } from "../api/hooks";
import { BandChart } from "../components/BandChart";
import { DriverBars } from "../components/DriverBars";
import { Empty, ErrorBox, Loading, Panel, Segmented } from "../components/ui";
import { ValuationCard } from "../components/ValuationCard";
import { fmtBp, fmtLevel, fmtPct, fmtPrice } from "../lib/format";
import { hrefFor } from "../lib/route";
import { NoRun } from "../components/NoRun";
import { useActiveRun } from "../lib/run";
import { bandSeries, MODE_LABEL, type Mode } from "../lib/series";

export function BondDetail({ bondId }: { bondId: string }) {
  const { runId } = useActiveRun();
  const bond = useBond(runId, bondId);
  const [mode, setMode] = useState<Mode>("spread");
  const series = useMemo(() => bandSeries(mode, bond.data?.band_history ?? []), [mode, bond.data]);

  if (!runId) return <NoRun />;
  if (bond.error) return <ErrorBox error={bond.error} />;
  if (!bond.data) return <Loading what={`Loading ${bondId}`} />;

  const d = bond.data;
  const ts = d.term_sheet;
  const modelA = d.valuations.find((v) => v.model === "A");
  const levelLabel = d.band_history.length ? fmtLevel(d.band_history[0].level) : "";

  return (
    <div className="space-y-4">
      <Panel title={`${ts.bond_id} · ${ts.issuer_id}`} right={<a href={hrefFor({ page: "monitor" })} className="text-xs text-sky-400">← Market Monitor</a>}>
        <dl className="grid grid-cols-2 gap-x-6 gap-y-1 text-sm md:grid-cols-6">
          {[
            ["Sector", ts.sector],
            ["Rating", ts.rating],
            ["Seniority", ts.seniority],
            ["Coupon", `${fmtPct(ts.coupon_rate)} × ${ts.coupon_freq}/yr`],
            ["Issued", ts.issue_date],
            ["Maturity", ts.maturity_date],
            ["Day count", ts.day_count],
            ["Face", String(ts.face_value)],
            ["Issue size", `${ts.issue_size_cr} cr`],
            ["As of", d.as_of],
          ].map(([k, v]) => (
            <div key={k}>
              <dt className="text-xs text-slate-500">{k}</dt>
              <dd>{v}</dd>
            </div>
          ))}
        </dl>
      </Panel>

      <div className="grid gap-4 md:grid-cols-2">
        {d.valuations.map((v) => <ValuationCard key={v.model} v={v} />)}
      </div>

      <Panel
        title="Estimate and band history (walk-forward, model A)"
        right={<Segmented label="Chart units" value={mode} onChange={setMode} options={[
          { value: "spread", label: "Spread" },
          { value: "yield", label: "Yield" },
          { value: "price", label: "Price" },
        ]} />}
      >
        {series.length === 0 ? (
          <Empty>No walk-forward history: this run has no backtest, or the bond never traded in the backtest window.</Empty>
        ) : (
          <>
            <div className="mb-1 text-xs text-slate-500">{MODE_LABEL[mode]}</div>
            <BandChart data={series} levelLabel={levelLabel} />
          </>
        )}
      </Panel>

      <div className="grid gap-4 md:grid-cols-2">
        <Panel title="Feature contributions (model A, bp)">
          {modelA ? <DriverBars drivers={modelA.drivers} /> : <Empty>Model A did not value this bond.</Empty>}
        </Panel>
        <Panel title="Peer comparables">
          <table className="w-full text-xs">
            <thead className="text-slate-500">
              <tr><th className="text-left">Bond</th><th className="text-left">Issuer</th><th className="text-left">Rating</th><th className="text-left">Maturity</th><th className="text-right">Spread bp</th><th className="text-right">Price</th></tr>
            </thead>
            <tbody>
              {d.peers.map((p) => (
                <tr key={p.bond_id} className="border-t border-slate-800/60">
                  <td><a className="text-sky-400" href={hrefFor({ page: "bond", bondId: p.bond_id })}>{p.bond_id}</a></td>
                  <td>{p.issuer_id}</td>
                  <td>{p.rating}</td>
                  <td>{p.maturity_date ?? "—"}</td>
                  <td className="num">{fmtBp(p.point_spread_bp)}</td>
                  <td className="num">{fmtPrice(p.clean_price)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
      </div>

      <Panel title={`Trade history (${d.trade_history.length})`}>
        <div className="max-h-80 overflow-auto">
          <table className="w-full text-xs">
            <thead className="sticky top-0 bg-slate-900 text-slate-500">
              <tr><th className="text-left">Date</th><th className="text-left">Trade</th><th className="text-right">Price</th><th className="text-right">Yield</th><th className="text-right">Spread bp</th><th className="text-right">Size cr</th><th className="text-left">Flag</th></tr>
            </thead>
            <tbody>
              {[...d.trade_history].reverse().map((t) => (
                <tr key={t.trade_id} className={`border-t border-slate-800/60 ${t.outlier || t.dropped_reason ? "text-slate-500" : ""}`}>
                  <td>{t.trade_date}</td>
                  <td className="font-mono">{t.trade_id}</td>
                  <td className="num">{fmtPrice(t.clean_price)}</td>
                  <td className="num">{fmtPct(t.ytm, 3)}</td>
                  <td className="num">{fmtBp(t.spread_bp)}</td>
                  <td className="num">{t.quantity_cr ?? "—"}</td>
                  <td>{t.dropped_reason ?? (t.outlier ? "outlier" : "")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
}
