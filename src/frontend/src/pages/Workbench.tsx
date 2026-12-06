import { useEffect, useMemo, useState, type ReactNode } from "react";
import type { TermSheet } from "../api/client";
import { useFacets, usePrice, useRunDetail } from "../api/hooks";
import { DriverBars } from "../components/DriverBars";
import { ErrorBox, Loading, Panel } from "../components/ui";
import { ValuationCard } from "../components/ValuationCard";
import { addYears } from "../lib/format";
import { NoRun } from "../components/NoRun";
import { useActiveRun } from "../lib/run";
import { useDebounced } from "../lib/useDebounced";

// Rating ladder, best to worst (mirrors illiquid.data.schemas.RATINGS).
export const RATINGS = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-"];

type Form = {
  issuer_id: string;
  sector: string;
  ratingIdx: number;
  seniority: "secured" | "unsecured";
  couponPct: number;
  coupon_freq: 1 | 2 | 4;
  years: number;
  issue_size_cr: number;
};

const INITIAL: Form = {
  issuer_id: "NEW-ISSUER",
  sector: "",
  ratingIdx: 2,
  seniority: "unsecured",
  couponPct: 8,
  coupon_freq: 2,
  years: 5,
  issue_size_cr: 500,
};

const input = "w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-sm";

function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className="block text-xs text-slate-400">
      <span className="mb-1 block">{label}</span>
      {children}
    </label>
  );
}

/** Term sheet → price and band from the run's fitted models (POST /api/price, no refit). A new issue: issued on
 * the valuation date, maturing `years` later. */
export function Workbench({ debounceMs = 300 }: { debounceMs?: number }) {
  const { runId } = useActiveRun();
  const detail = useRunDetail(runId);
  const facets = useFacets(runId);
  const [form, setForm] = useState<Form>(INITIAL);
  const set = <K extends keyof Form>(k: K, v: Form[K]) => setForm((f) => ({ ...f, [k]: v }));

  const firstSector = facets.data?.sectors[0];
  useEffect(() => {
    if (firstSector && !form.sector) set("sector", firstSector);
  }, [firstSector, form.sector]);

  const asOf = detail.data?.as_of ?? null;
  const termSheet = useMemo<TermSheet | null>(() => {
    if (!asOf || !form.sector) return null;
    return {
      bond_id: "WHATIF",
      issuer_id: form.issuer_id.trim() || "NEW-ISSUER",
      sector: form.sector,
      rating: RATINGS[form.ratingIdx],
      seniority: form.seniority,
      issue_date: asOf,
      maturity_date: addYears(asOf, form.years),
      coupon_rate: form.couponPct / 100,
      coupon_freq: form.coupon_freq,
      day_count: "ACT/365F",
      face_value: 100,
      issue_size_cr: form.issue_size_cr,
    };
  }, [asOf, form]);
  const settled = useDebounced(termSheet, debounceMs);
  const price = usePrice(runId, settled);

  if (!runId) return <NoRun />;

  return (
    <div className="grid gap-4 lg:grid-cols-[22rem_1fr]">
      <Panel title="Term sheet">
        <div className="space-y-3">
          <Field label="Issuer id (an existing issuer uses its own history)">
            <input className={input} value={form.issuer_id} onChange={(e) => set("issuer_id", e.target.value)} />
          </Field>
          <Field label="Sector">
            <select aria-label="Sector" className={input} value={form.sector} onChange={(e) => set("sector", e.target.value)}>
              {facets.data?.sectors.map((s) => <option key={s} value={s}>{s}</option>)}
            </select>
          </Field>
          <Field label={`Rating: ${RATINGS[form.ratingIdx]}`}>
            <input aria-label="Rating" type="range" min={0} max={RATINGS.length - 1} step={1} value={form.ratingIdx}
              onChange={(e) => set("ratingIdx", Number(e.target.value))} className="w-full" />
          </Field>
          <Field label={`Maturity: ${form.years} years`}>
            <input aria-label="Maturity years" type="range" min={0.5} max={15} step={0.5} value={form.years}
              onChange={(e) => set("years", Number(e.target.value))} className="w-full" />
          </Field>
          <Field label={`Issue size: ${form.issue_size_cr} cr`}>
            <input aria-label="Issue size" type="range" min={25} max={5000} step={25} value={form.issue_size_cr}
              onChange={(e) => set("issue_size_cr", Number(e.target.value))} className="w-full" />
          </Field>
          <div className="grid grid-cols-2 gap-2">
            <Field label="Coupon %">
              <input aria-label="Coupon percent" type="number" min={0} max={30} step={0.05} className={input} value={form.couponPct}
                onChange={(e) => set("couponPct", Number(e.target.value))} />
            </Field>
            <Field label="Coupons / year">
              <select aria-label="Coupon frequency" className={input} value={form.coupon_freq}
                onChange={(e) => set("coupon_freq", Number(e.target.value) as Form["coupon_freq"])}>
                <option value={1}>1</option><option value={2}>2</option><option value={4}>4</option>
              </select>
            </Field>
          </div>
          <Field label="Seniority">
            <select aria-label="Seniority" className={input} value={form.seniority}
              onChange={(e) => set("seniority", e.target.value as Form["seniority"])}>
              <option value="unsecured">unsecured</option><option value="secured">secured</option>
            </select>
          </Field>
          {termSheet && <p className="text-xs text-slate-500">Issued {termSheet.issue_date}, matures {termSheet.maturity_date}.</p>}
        </div>
      </Panel>
      <div className="space-y-4">
        {price.error ? (
          <ErrorBox error={price.error} />
        ) : !price.data ? (
          <Loading what="Pricing" />
        ) : (
          <>
            <div className={`grid gap-4 md:grid-cols-2 ${price.isFetching ? "opacity-60" : ""}`}>
              {price.data.valuations.map((v) => <ValuationCard key={v.model} v={v} />)}
            </div>
            <Panel title="Feature contributions (model A, bp)">
              <DriverBars drivers={price.data.valuations.find((v) => v.model === "A")?.drivers ?? []} />
            </Panel>
          </>
        )}
      </div>
    </div>
  );
}
