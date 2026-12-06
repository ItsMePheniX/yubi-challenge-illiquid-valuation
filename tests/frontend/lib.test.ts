import { describe, expect, test } from "vitest";
import { ApiFailure, api, unwrap } from "../../src/frontend/src/api/client";
import { addYears, fmtLevel, fmtPct, quantile, widthClass, widthCuts } from "../../src/frontend/src/lib/format";
import { hrefFor, parseHash } from "../../src/frontend/src/lib/route";
import { bandSeries } from "../../src/frontend/src/lib/series";
import { bondDetail } from "./fixtures";
import { json, mockApi } from "./helpers";

describe("api client", () => {
  test("unwrap returns data on 2xx", async () => {
    mockApi({ "GET /api/health": { status: "ok", version: "0.1.0" } });
    await expect(unwrap(api.GET("/api/health"))).resolves.toEqual({ status: "ok", version: "0.1.0" });
  });

  test("unwrap throws ApiFailure carrying the structured error body", async () => {
    mockApi({ "GET /api/runs/nope": () =>
      json(404, { code: "RUN_NOT_FOUND", message: "run nope does not exist", details: { run_id: "nope" } }) });
    const err = await unwrap(api.GET("/api/runs/{run_id}", { params: { path: { run_id: "nope" } } })).catch((e) => e);
    expect(err).toBeInstanceOf(ApiFailure);
    expect(err).toMatchObject({ status: 404, code: "RUN_NOT_FOUND", message: "run nope does not exist", details: { run_id: "nope" } });
  });

  test("array filters serialize as repeated query keys (FastAPI list params)", async () => {
    const { calls } = mockApi({ "GET /api/bonds": { items: [] } });
    await unwrap(api.GET("/api/bonds", { params: { query: { rating: ["AA", "A"], page_size: 5 } } }));
    const url = new URL(calls("GET", "/api/bonds")[0].url);
    expect(url.searchParams.getAll("rating")).toEqual(["AA", "A"]);
    expect(url.searchParams.get("page_size")).toBe("5");
  });
});

describe("format", () => {
  test("quantile interpolates", () => {
    expect(quantile([0, 10], 0.5)).toBe(5);
    expect(quantile([1, 2, 3], 1)).toBe(3);
  });

  test("width colour classes split visible widths into tertiles", () => {
    const cuts = widthCuts([10, 20, 30, 40, 50, 60, null]);
    expect(cuts).not.toBeNull();
    expect(widthClass(10, cuts)).toBe("tight");
    expect(widthClass(35, cuts)).toBe("medium");
    expect(widthClass(60, cuts)).toBe("wide");
    expect(widthClass(null, cuts)).toBe("none");
    expect(widthCuts([null])).toBeNull();
  });

  test("percent, level and date helpers", () => {
    expect(fmtPct(0.0812, 2)).toBe("8.12%");
    expect(fmtPct(null)).toBe("—");
    expect(fmtLevel(0.95)).toBe("95%");
    expect(addYears("2025-12-01", 5)).toBe("2030-12-01");
    expect(addYears("2025-12-01", 0.5)).toBe("2026-06-01");
  });
});

describe("routes", () => {
  test("hash routes round-trip", () => {
    expect(parseHash("")).toEqual({ page: "monitor" });
    expect(parseHash("#/runs")).toEqual({ page: "runs" });
    expect(parseHash("#/bond/B%2F1")).toEqual({ page: "bond", bondId: "B/1" });
    expect(parseHash("#/nonsense")).toEqual({ page: "monitor" });
    expect(parseHash(hrefFor({ page: "bond", bondId: "B/1" }))).toEqual({ page: "bond", bondId: "B/1" });
  });
});

describe("band series", () => {
  const h = bondDetail.band_history as Parameters<typeof bandSeries>[1];

  test("spread mode uses the spread band", () => {
    expect(bandSeries("spread", h)[0]).toEqual({ date: "2025-10-01", band: [150, 206], point: 178, observed: 175 });
  });

  test("yield mode converts decimals to percent", () => {
    const p = bandSeries("yield", h)[0];
    expect(p.band![0]).toBeCloseTo(7.82);
    expect(p.band![1]).toBeCloseTo(8.38);
    expect(p.point).toBeCloseTo(8.1);
  });

  test("price mode orders the band low to high", () => {
    const swapped = [{ ...h[0], price_lo: 102.6, price_hi: 99.9 }];
    expect(bandSeries("price", swapped)[0].band).toEqual([99.9, 102.6]);
  });

  test("missing band ends give no band", () => {
    expect(bandSeries("spread", [{ ...h[0], spread_hi: null }])[0].band).toBeNull();
  });
});
