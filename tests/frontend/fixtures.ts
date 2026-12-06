// Response fixtures shaped like the API's OpenAPI schemas (src/frontend/openapi.json).
export const RUN_ID = "20261205T120000000000-abc123";

export const runs = [
  { run_id: RUN_ID, state: "done", spec: { source: "synthetic", scenario: "base", seed: 42, n_issuers: null, n_days: null, valuation_date: null, backtest: true },
    created_at: "2026-12-05T12:00:00", started_at: "2026-12-05T12:00:01", finished_at: "2026-12-05T12:00:30", error: null,
    as_of: "2025-12-01", n_valued: 3, n_rejects: 1, warnings: [], timings: { fit: 10.5 } },
];

const levels = (cov: number) => [0.8, 0.9, 0.95].map((level) => ({ level, cov: cov * level, aci_cov: cov * level, width: 100 * level, winkler: 150, pinball: 3.2 }));

export const runDetail = {
  ...runs[0],
  validation: { n_rejects: 1, by_file: { trades: 1 }, by_reason: { negative_price: 1 }, rejects: [{ file: "trades", row: 7, record_id: "T7", reason: "negative_price" }] },
  headline: [
    { model: "A", bucket: "ALL", n: 500, mae: 29.8, rmse: 41.0, levels: levels(1) },
    { model: "C", bucket: "ALL", n: 500, mae: 41.5, rmse: 55.0, levels: levels(0.99) },
  ],
};

const row = (bond_id: string, rating: string, width: number) => ({
  bond_id, issuer_id: `ISS-${bond_id}`, sector: "NBFC", rating, maturity_date: "2030-06-30", coupon_rate: 0.085,
  last_trade_date: "2025-11-20", days_since_trade: 7, liquidity_bucket: "L2", anchor_source: "issuer",
  point_spread_bp: 180.5, spread_lo: 150, spread_hi: 150 + width, band_width_bp: width,
  clean_price: 101.234, price_lo: 99.5, price_hi: 102.75,
});

export const blotter = {
  run_id: RUN_ID, total: 3, page: 1, page_size: 1000, model: "A", level: 0.9,
  facets: { ratings: ["AAA", "AA", "A"], sectors: ["NBFC", "PSU"], buckets: ["L1", "L2", "L3", "L4"] },
  items: [row("B0001", "AAA", 40), row("B0002", "AA", 90), row("B0003", "A", 160)],
};

const valuation = (model: string, price: number) => ({
  model, point_spread_bp: 180.5, clean_price: price, dirty_price: price + 1.1, accrued: 1.1, ytm: 0.0812, gsec_yield: 0.0632,
  liquidity_bucket: "L2", days_since_trade: 7, anchor_source: "issuer",
  bands: [0.8, 0.9, 0.95].map((level) => ({ level, spread_lo: 150, spread_hi: 210, price_lo: 99.8, price_hi: 102.4 })),
  drivers: model === "A" ? [{ feature: "rating_spread", contribution_bp: 12.5 }, { feature: "tenor", contribution_bp: -4.25 }] : [],
  peer_ids: ["B0002"],
});

export const bondDetail = {
  run_id: RUN_ID, as_of: "2025-12-01",
  term_sheet: { bond_id: "B0001", issuer_id: "ISS-B0001", sector: "NBFC", rating: "AAA", seniority: "unsecured", issue_date: "2023-06-30",
    maturity_date: "2030-06-30", coupon_rate: 0.085, coupon_freq: 2, day_count: "ACT/365F", face_value: 100, issue_size_cr: 500 },
  valuations: [valuation("A", 101.234), valuation("C", 100.987)],
  peers: [{ bond_id: "B0002", issuer_id: "ISS-B0002", rating: "AA", maturity_date: "2029-01-01", point_spread_bp: 190, clean_price: 100.5, days_since_trade: 3 }],
  trade_history: [{ trade_id: "T1", trade_date: "2025-11-20", clean_price: 101.1, quoted_yield: null, quantity_cr: 5, ytm: 0.0815, spread_bp: 182, outlier: false, dropped_reason: null }],
  band_history: [
    { date: "2025-10-01", level: 0.9, observed_spread_bp: 175, observed_ytm: 0.081, observed_price: 101.4, point_spread_bp: 178, spread_lo: 150, spread_hi: 206,
      gsec_yield: 0.0632, point_ytm: 0.081, ytm_lo: 0.0782, ytm_hi: 0.0838, point_price: 101.3, price_lo: 99.9, price_hi: 102.6 },
  ],
};

export const priced = (rating: string) => ({ run_id: RUN_ID, as_of: "2025-12-01", term_sheet: { ...bondDetail.term_sheet, bond_id: "WHATIF", rating },
  valuations: [valuation("A", rating === "AA" ? 99.111 : 97.555), valuation("C", 98.0)] });

export const metrics = {
  run_id: RUN_ID, level: 0.9,
  summary: [
    ...runDetail.headline,
    { model: "A", bucket: "L1", n: 100, mae: 20, rmse: 25, levels: levels(1) },
    { model: "C", bucket: "L1", n: 100, mae: 30, rmse: 35, levels: levels(0.97) },
  ],
  calibration: [0.8, 0.9, 0.95].flatMap((nominal) => [{ model: "A", nominal, empirical: nominal, n: 500 }, { model: "C", nominal, empirical: nominal - 0.01, n: 500 }]),
  rolling: [{ model: "A", date: "2025-06-02", static: 0.88, aci: 0.9, n: 60 }],
  truth: [{ model: "A", bucket: "ALL", n: 500, mae_truth: 18.4, rmse_truth: 24, levels: [{ level: 0.9, cov: 0.91 }] },
          { model: "C", bucket: "ALL", n: 500, mae_truth: 33.3, rmse_truth: 44, levels: [{ level: 0.9, cov: 0.89 }] }],
  width_histogram: [{ model: "A", edges: [0, 50, 100], counts: [10, 5] }, { model: "C", edges: [0, 50, 100], counts: [4, 11] }],
};

export const curve = (date = "2025-12-01") => ({
  run_id: RUN_ID, date, curve_date: date, kind: "NelsonSiegel", available_dates: ["2025-11-28", "2025-12-01"],
  fitted: [{ tenor_years: 1, yield: 0.06 }, { tenor_years: 10, yield: 0.068 }],
  points: [{ tenor_years: 1, yield: 0.0601 }, { tenor_years: 10, yield: 0.0679 }],
});
