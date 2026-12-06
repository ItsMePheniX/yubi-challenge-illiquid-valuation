import type { BandPoint } from "../api/client";

export type Mode = "spread" | "yield" | "price";

export const MODE_LABEL: Record<Mode, string> = { spread: "G-spread (bp)", yield: "Yield (%)", price: "Clean price (per 100)" };

export type SeriesPoint = { date: string; band: [number, number] | null; point: number | null; observed: number | null };

type Num = number | null;
const pct = (v: Num): Num => (v == null ? null : v * 100);

/** Pick the server-computed series for one display mode. Yields arrive as decimals and are shown in percent;
 * price bands are ordered low-to-high for drawing (the server's price_lo comes from spread_hi). */
export function bandSeries(mode: Mode, history: BandPoint[]): SeriesPoint[] {
  return history.map((h) => {
    const [lo, hi, point, observed]: Num[] =
      mode === "spread"
        ? [h.spread_lo, h.spread_hi, h.point_spread_bp, h.observed_spread_bp]
        : mode === "yield"
          ? [pct(h.ytm_lo), pct(h.ytm_hi), pct(h.point_ytm), pct(h.observed_ytm)]
          : [h.price_lo, h.price_hi, h.point_price, h.observed_price];
    return {
      date: h.date,
      band: lo != null && hi != null ? [Math.min(lo, hi), Math.max(lo, hi)] : null,
      point,
      observed,
    };
  });
}
