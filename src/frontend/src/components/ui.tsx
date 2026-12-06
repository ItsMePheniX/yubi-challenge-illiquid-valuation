import type { ReactNode } from "react";
import { ApiFailure } from "../api/client";

export function Panel({ title, children, right }: { title?: string; children: ReactNode; right?: ReactNode }) {
  return (
    <section className="rounded-lg border border-slate-800 bg-slate-900/60 p-4">
      {(title || right) && (
        <div className="mb-3 flex items-center justify-between gap-4">
          {title && <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-400">{title}</h2>}
          {right}
        </div>
      )}
      {children}
    </section>
  );
}

export function Loading({ what = "Loading" }: { what?: string }) {
  return <p className="p-4 text-sm text-slate-500">{what}…</p>;
}

export function Empty({ children }: { children: ReactNode }) {
  return <p className="p-4 text-sm text-slate-500">{children}</p>;
}

export function ErrorBox({ error }: { error: unknown }) {
  const e = error instanceof ApiFailure ? error : null;
  return (
    <div role="alert" className="rounded border border-rose-800 bg-rose-950/50 p-3 text-sm text-rose-200">
      <span className="font-mono">{e ? e.code : "ERROR"}</span>: {error instanceof Error ? error.message : String(error)}
    </div>
  );
}

export function Segmented<T extends string | number>({ options, value, onChange, label }: {
  options: { value: T; label: string }[];
  value: T;
  onChange: (v: T) => void;
  label: string;
}) {
  return (
    <div role="group" aria-label={label} className="inline-flex overflow-hidden rounded border border-slate-700">
      {options.map((o) => (
        <button
          key={String(o.value)}
          type="button"
          aria-pressed={o.value === value}
          onClick={() => onChange(o.value)}
          className={`px-3 py-1 text-xs ${o.value === value ? "bg-sky-700 text-white" : "bg-slate-900 text-slate-300 hover:bg-slate-800"}`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Stat({ label, value, sub }: { label: string; value: ReactNode; sub?: ReactNode }) {
  return (
    <div>
      <div className="text-xs uppercase text-slate-500">{label}</div>
      <div className="num text-left text-lg text-slate-100">{value}</div>
      {sub && <div className="text-xs text-slate-500">{sub}</div>}
    </div>
  );
}

export const CHART = {
  grid: "#1e293b",
  axis: "#64748b",
  a: "#38bdf8",
  c: "#f59e0b",
  band: "#0ea5e9",
  obs: "#f43f5e",
  ref: "#94a3b8",
} as const;
