/** Display formatting only: no business logic lives in the browser (spec §8). */

type Num = number | null | undefined;

export const DASH = "—";

export const fmtFixed = (v: Num, digits: number): string => (v == null || Number.isNaN(v) ? DASH : v.toFixed(digits));
export const fmtBp = (v: Num): string => fmtFixed(v, 1);
export const fmtPrice = (v: Num): string => fmtFixed(v, 3);
export const fmtPct = (v: Num, digits = 2): string => (v == null ? DASH : `${(v * 100).toFixed(digits)}%`);
export const fmtLevel = (level: number): string => `${Math.round(level * 100)}%`;

/** Linear-interpolated quantile of an ascending-sorted array. */
export function quantile(sorted: number[], q: number): number {
  if (sorted.length === 0) return Number.NaN;
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

export type WidthClass = "tight" | "medium" | "wide" | "none";

/** Tertile cut points of the visible band widths, used to colour-code the blotter's width column. */
export function widthCuts(widths: Num[]): [number, number] | null {
  const xs = widths.filter((w): w is number => w != null && !Number.isNaN(w)).sort((a, b) => a - b);
  return xs.length === 0 ? null : [quantile(xs, 1 / 3), quantile(xs, 2 / 3)];
}

export function widthClass(width: Num, cuts: [number, number] | null): WidthClass {
  if (width == null || cuts === null) return "none";
  if (width <= cuts[0]) return "tight";
  return width <= cuts[1] ? "medium" : "wide";
}

export const WIDTH_STYLE: Record<WidthClass, string> = {
  tight: "text-emerald-400",
  medium: "text-amber-300",
  wide: "text-rose-400",
  none: "text-slate-500",
};

/** ISO date `years` after `iso` (whole months), for the workbench's maturity slider. */
export function addYears(iso: string, years: number): string {
  const d = new Date(`${iso}T00:00:00Z`);
  d.setUTCMonth(d.getUTCMonth() + Math.round(years * 12));
  return d.toISOString().slice(0, 10);
}
