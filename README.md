# Illiquid Bond Valuation & Uncertainty Calibration

**Yubi Engineering Campus Challenge, Problem 2: Illiquid Asset Valuation & Uncertainty Calibration**

An inference engine that prices fixed-income instruments that rarely or never trade. For every live bond it returns a point estimate of the credit spread and price, plus calibrated prediction intervals at 80%, 90% and 95% that come with a finite-sample coverage guarantee (split conformal prediction). The engine ships as a CLI, a REST API and a React web app, all in one pinned Docker image.

---

## 1. Quick start (one command)

```bash
make run
```

This builds the pinned runtime image and runs the full pipeline end to end on sample evaluation data:

1. generates a synthetic Indian corporate bond market (300 issuers, ~865 live bonds, ~24k trades, 500 business days, seed 42),
2. fits the engine and values every live bond as of the valuation date,
3. runs a walk-forward backtest of the model against a matrix-pricing baseline,
4. writes all artefacts to `./outputs/` and prints a coverage/accuracy summary.

Measured wall time on a 4-core machine: **~25 s** (generate 1.2 s, value 9.0 s, backtest 14.5 s), well inside the 3-minute limit.

Without Docker (needs [uv](https://github.com/astral-sh/uv)):

```bash
make run-local
```

### Other commands

| Command | What it does |
|---|---|
| `make run` | Docker: generate + value + backtest on sample data, outputs in `./outputs/` |
| `make value DATA=/path/to/inputs` | Docker: value your own `bonds`, `trades`, `gsec_curve` files (CSV or Parquet) |
| `make serve` | Docker: API + web app on http://localhost:8000 (runs persist in a volume) |
| `make docker-test` | Docker: backend test suite (fast tier) + frontend test suite |
| `make docker-test-full` | Docker: everything, including slow stress and multi-seed tests |
| `make run-local` / `make serve-local` | Same as above, without Docker |
| `make test` / `make test-full` | Local backend + frontend tests (fast / full) |
| `make generate` | Write a synthetic market to `data/sample` |
| `make backtest-local` | Walk-forward backtest on `data/sample` |
| `make web-dev` | Vite dev server with hot reload (proxies `/api` to `:8000`) |
| `make gen-api` | Regenerate the OpenAPI contract and TypeScript client after an API change |

CLI (inside the image or via `uv run --project src/backend`):

```bash
illiquid generate --out data/sample --seed 42 --scenario base
illiquid value    --data data/sample --out outputs [--valuation-date YYYY-MM-DD] [--coverage 0.8 0.9 0.95]
illiquid backtest --data data/sample --out outputs/backtest [--warmup-bd 250] [--refit-every-bd 21]
illiquid run      --out outputs [--data DIR] [--scenario base|rate_shock|credit_stress|downgrades|sparse] [--seed N]
illiquid serve    --port 8000 --bootstrap [--static-dir src/frontend/dist]
illiquid openapi  --out openapi.json
```

---

## 2. Repository layout

```
yubi-challenge-illiquid-valuation/
├── README.md              # this file: execution flow and run commands
├── SUBMISSION.md          # technical write-up (template from the brief)
├── Dockerfile             # multi-stage: runtime, test, web, web-test, app (all base images pinned by digest)
├── Makefile               # one-command entry points
├── pytest.ini             # fast tier by default, `-m "slow or not slow"` for everything
├── src/
│   ├── backend/           # Python 3.12 package `illiquid`
│   │   ├── pyproject.toml
│   │   ├── uv.lock        # hash-pinned lockfile
│   │   └── illiquid/
│   │       ├── domain/    # bond maths: day counts, schedules, pricing, yield solver
│   │       ├── market/    # G-sec curve fitting (Nelson–Siegel, PCHIP, flat)
│   │       ├── data/      # loaders, row-level validation, synthetic market generator
│   │       ├── features/  # trade -> spread labels, outlier filter, point-in-time features, anchors
│   │       ├── models/    # quantile LightGBM, matrix baseline, conformal calibration, ACI
│   │       ├── engine/    # ValuationEngine (fit / value / value_adhoc), config, output assembly
│   │       ├── eval/      # walk-forward backtest, metrics, reports, truth firewall
│   │       ├── api/       # FastAPI service + file-based run store
│   │       ├── runner.py  # orchestration shared by CLI and API
│   │       └── cli.py     # `illiquid` entry point
│   └── frontend/          # React 18 + TypeScript + Vite web app, typed client generated from OpenAPI
└── tests/
    ├── backend/
    │   ├── unit/          # every module in isolation
    │   ├── property/      # Hypothesis property tests on pricing + QuantLib parity
    │   ├── invariants/    # system invariants (I8–I17)
    │   ├── statistical/   # coverage guarantees per liquidity bucket (I10, I11)
    │   ├── stress/        # all scenarios x 5 seeds, ACI recovery, 10k-bond throughput (slow)
    │   └── api/           # routes, store, service, static serving, OpenAPI contract
    └── frontend/          # Vitest + Testing Library page and lib tests
```

---

## 3. Architectural execution flow

```
 bonds.csv   trades.csv   gsec_curve.csv          (CSV or Parquet; synthetic or your own)
     │            │             │
     ▼            ▼             ▼
 ┌──────────────────────────────────────┐
 │ data/validation   row-level checks   │──► rejects.csv  (reason code per bad row, run never crashes)
 └──────────────────────────────────────┘
                    │
                    ▼   fit(as_of): trades < as_of, curve <= as_of   (no look-ahead by construction)
 ┌──────────────────────────────────────┐
 │ market/curve      per-date G-sec fit │   Nelson–Siegel (λ grid) → PCHIP → flat fallback
 └──────────────────────────────────────┘
                    │
                    ▼
 ┌──────────────────────────────────────┐
 │ features/labels   trade → G-spread   │   yield (quoted or solved from clean price) − curve yield
 │                   outlier filter     │──► outlier_prints.csv, dropped_trades.csv
 │                   bond-day medians   │   volume-weighted median per bond per day
 └──────────────────────────────────────┘
                    │
                    ▼
 ┌──────────────────────────────────────┐
 │ features/builder  point-in-time      │   anchor: own → issuer → peer → rating
 │                   features, buckets  │   liquidity bucket L1–L4 by days since last trade
 └──────────────────────────────────────┘
          │                         │
          ▼                         ▼
 ┌──────────────────┐     ┌────────────────────┐
 │ Model A          │     │ Model C (baseline) │
 │ anchor + quantile│     │ matrix pricing:    │
 │ LightGBM on the  │     │ rating × tenor ×   │
 │ residual (5/50/95│     │ sector peer median │
 └──────────────────┘     └────────────────────┘
          │                         │
          └───────────┬─────────────┘
                      ▼
 ┌──────────────────────────────────────┐
 │ models/conformal  CQR, Mondrian by   │   per-bucket finite-sample quantiles,
 │                   liquidity bucket   │   pooled fallback, nested levels
 └──────────────────────────────────────┘
                      │
                      ▼
 ┌──────────────────────────────────────┐
 │ engine/outputs    spread → price     │   exact cash-flow pricing at each interval bound
 └──────────────────────────────────────┘
                      │
                      ▼
 valuations.csv · valuations_baseline.csv · report.json
 backtest_* · calibration.csv · rolling_coverage.csv · truth_summary.csv
```

### Step by step

1. **Validation** (`data/validation.py`). Each row is checked and bad rows go to `rejects.csv` with a reason code (`MISSING_FIELD`, `BAD_DATE`, `MATURITY_BEFORE_ISSUE`, `UNKNOWN_RATING`, `UNKNOWN_DAY_COUNT`, `BAD_FREQUENCY`, `COUPON_OUT_OF_RANGE`, `PRICE_AND_YIELD_BOTH`, `UNKNOWN_BOND`, `TRADE_OUTSIDE_LIFE`, `DUPLICATE_ID`, `YIELD_OUT_OF_RANGE`, and more). Only a structurally unusable file (missing required columns) stops the run.
2. **Point-in-time truncation** (`engine/valuation.py`). `fit(as_of)` drops every trade on or after the valuation date and every curve point after it before anything else runs, so nothing downstream can see the future.
3. **Curve** (`market/curve.py`). Each date's G-sec points are fitted with Nelson–Siegel over a fixed 63-point λ grid (closed-form least squares per λ, so deterministic). Sparse or badly fitting dates fall back to monotone PCHIP interpolation, then a flat curve. Staleness over 5 business days raises a warning.
4. **Labels** (`features/labels.py`). Trades become G-spreads via a vectorised, safeguarded Newton yield solver. Outlier prints are flagged against the bond's own recent level net of the day's market move, using a 6×MAD rule (10 bp floor) computed from previous days only, in two passes. Clean prints are aggregated into a volume-weighted median per bond-day.
5. **Features and anchors** (`features/builder.py`, `features/peers.py`). Every feature for (bond, date *t*) uses observations strictly before *t*. The anchor follows a priority chain: **own** recent spreads → **issuer** residual (shrunk toward the sector mean) → **peer** rating × tenor level → **rating** expanding median. Peer and rating level tables are made monotone in rating with isotonic (cumulative max) smoothing. Liquidity bucket: L1 ≤ 5, L2 ≤ 30, L3 ≤ 90, L4 > 90 business days since the last trade.
6. **Model A** (`models/quantile_gbm.py`). Three LightGBM quantile regressors (5%, 50%, 95%) learn the residual *observed spread − anchor*. A time-split search over up to 12 configurations picks hyperparameters on median pinball loss. LightGBM runs with `deterministic=True`, fixed seed and fixed thread count.
7. **Model C** (`models/baseline.py`). Industry-standard matrix pricing: median spread of recent peers in the same rating × tenor × sector cell, then rating × tenor, then rating. It is the benchmark Model A has to beat.
8. **Conformal calibration** (`models/conformal.py`). Conformalized Quantile Regression (CQR) scores on a held-out 60 business day calibration window just before the valuation date. Quantiles are taken per liquidity bucket (Mondrian conformal), so illiquid bonds get wider bands instead of borrowing the liquid bonds' tightness. Buckets with fewer than 50 scores use the pooled scores. Levels are forced to nest (80% ⊆ 90% ⊆ 95%). When a bucket has too few scores for the finite-sample rank, the bound is inflated and the run reports that the guarantee is not met.
9. **Pricing the band** (`engine/outputs.py`, `domain/`). Spread bounds are turned into clean prices with exact cash-flow discounting, so the price band is consistent with the bond's own schedule, day count and accrued interest.
10. **Backtest** (`eval/backtest.py`). Walk-forward: 250 business day warm-up, refit every 21 business days, train on data before *r − 60*, calibrate on [*r − 60*, *r*), test on [*r*, *r + 21*). Reports static CQR intervals plus online Adaptive Conformal Inference (ACI, Gibbs & Candès 2021) intervals that adapt to regime shifts.

---

## 4. What is implemented against the brief

### Problem 2 requirements

| Requirement in the brief | Implementation |
|---|---|
| Price non-actively traded fixed-income instruments | Every live bond is valued, including ones with no trade history. The anchor chain falls back from own trades to issuer, peer and rating levels. `value_adhoc` / `POST /api/price` values a brand-new term sheet that is not in the bond master, using the fitted models with no refit. |
| Point estimates | `point_spread_bp`, `clean_price`, `dirty_price`, `accrued`, `ytm`, `gsec_yield` per bond. |
| Rigorous, mathematically sound confidence metrics | Split conformal CQR with a finite-sample marginal coverage guarantee, conditional per liquidity bucket (Mondrian). Spread and price intervals at 80/90/95% (configurable via `--coverage`). The report states whether the finite-sample guarantee holds for each bucket and level. |
| Calibration validated empirically | Walk-forward backtest with coverage per bucket and level, calibration curve at 50–95% nominal, rolling coverage, Winkler interval score, pinball loss, and error against synthetic ground truth. |
| Robust to regime change | ACI online recalibration; stress scenarios `rate_shock`, `credit_stress`, `downgrades`, `sparse`. |
| Explainability | `top_drivers` per bond (LightGBM SHAP-style contributions), `anchor_source`, `peer_bonds`, `liquidity_bucket`, `days_since_trade`. |

### Domain conventions handled

- Day counts: ACT/365F, ACT/ACT (ICMA), 30/360 (with common aliases accepted).
- Coupon frequencies 1, 2, 4; schedules generated backward from maturity with a short first stub; zero-coupon bonds.
- Clean, dirty and accrued; yield ↔️ price both ways with a safeguarded Newton solver that returns NaN instead of a wrong answer when a price is unsolvable.
- Trades quoted by price or by yield.
- Indian rating ladder AAA to BBB−, secured and unsecured seniority, sector, issue size.

### Mandatory deliverables and mandates

| Brief item | Status |
|---|---|
| `README.md` with execution flow and run commands | This file |
| `SUBMISSION.md` (800 words max, template from the brief) | See `SUBMISSION.md` |
| `Dockerfile` or pinned lockfile | Both: multi-stage `Dockerfile` (Python, uv and Node base images pinned by sha256 digest, system package pinned to an exact version) plus `src/backend/uv.lock` (hashes) and `src/frontend/package-lock.json` with exact versions |
| `src/` modular codebase | 11 backend subpackages with one responsibility each; one `ValuationEngine` used by CLI, API and tests |
| `tests/` covering unit, edge-case and invariant conditions | Unit, property-based (Hypothesis), invariant, statistical, stress, API and frontend suites (section 5) |
| **1. One-command execution under 3 min** | `make run`, ~25 s measured |
| **2. Strict dependency pinning** | `uv sync --frozen` in Docker, `npm ci`, digest-pinned images, `UV_PYTHON_DOWNLOADS=never`, `PYTHONHASHSEED=0` |
| **3. Empirical proof via invariant verification** | Invariants I1–I4, I7–I17 as automated tests (section 5) |
| **4. Dynamic and adversarial generalisation** | No lookup tables or hardcoded values: everything is fitted from the input files at `as_of`. `make value DATA=...` runs on any out-of-sample data. Synthetic generator draws new world parameters per seed, five stress scenarios, injected bad prints and malformed rows. |
| **5. Codebase freeze** | Commit SHA to be frozen at submission |

---

## 5. Invariants and tests

The fast tier runs by default (`make test`); `make test-full` adds the slow stress and multi-seed tests.

| ID | Invariant | Test |
|---|---|---|
| I1 | Price strictly decreasing in yield | `property/test_pricing_properties.py` |
| I2 | Price → yield → price round-trips | `property/test_pricing_properties.py` |
| I3 | Zero-coupon closed form; par bond prices at 100 on a coupon date; PV equals manual cash-flow sum | `property/test_pricing_properties.py` |
| I4 | Dirty = clean + accrued, accrued within bounds | `property/test_pricing_properties.py` |
| I7 | Numerical parity with QuantLib across random bonds and yields | `property/test_quantlib_parity.py` |
| I8 | Point estimate lies inside every interval; price band consistent with spread band | `invariants/test_system_invariants.py` |
| I9 | Intervals nest across levels (80 ⊆ 90 ⊆ 95) | `invariants/test_system_invariants.py` |
| I10 | Coverage per liquidity bucket ≥ binomial 99% lower bound around nominal | `statistical/test_coverage_fast.py` (1 seed), `test_coverage.py` (3 seeds, slow) |
| I11 | Interval width increases with illiquidity | `statistical/` |
| I12 | Spread monotone in rating for otherwise identical bonds, including under traded issuers | `invariants/test_system_invariants.py` |
| I13 | Future data cannot change today's valuations (no look-ahead), also for backtest rows | `invariants/test_system_invariants.py`, `test_backtest_point_in_time.py` |
| I14 | Engine never opens synthetic ground truth (runtime check and static scan of the engine packages) | `invariants/test_system_invariants.py` |
| I15 | Identical inputs give byte-identical outputs | `invariants/test_system_invariants.py` |
| I16 | Row order of inputs does not change results | `invariants/test_system_invariants.py` |
| I17 | Every requested bond gets finite outputs | `invariants/test_system_invariants.py` |

Edge and adversarial cases covered in `unit/test_engine_edge_cases.py`, `unit/test_validation.py`, `unit/test_labels.py` and others: malformed and duplicate rows, trades outside a bond's life, price and yield both or neither given, stale curves, very short history (75/25 fallback split), too few training rows (anchor-only model), unseen issuers and sectors in ad-hoc term sheets, unsolvable prices, extreme bonds in the yield solver, fat-finger prints that must not poison later good prints.

Stress suite (`stress/test_scenarios.py`, slow): all five scenarios × 5 seeds require Model A to beat Model C on error against both observed and true spreads; after a rate or credit shock, ACI coverage must return to its pre-shock noise level within 20 business days; 10,000+ live bonds must be valued in under 10 seconds.

Measured locally (fast tier): unit + property + smoke **214 passed** in 73 s; invariants + statistical **20 passed** in 62 s.

---

## 6. Benchmark results

`make run`, base scenario, seed 42, 4 cores. 10,656 out-of-sample test observations from the walk-forward backtest. Spreads in bp; `MAEtrue` is error against the synthetic latent true spread.

| Model | Bucket | n | MAE | cov 80 | cov 90 | cov 95 | ACI 90 | width 90 | MAE true |
|---|---|---|---|---|---|---|---|---|---|
| A | L1 | 5427 | 22.7 | 0.800 | 0.901 | 0.950 | 0.900 | 95.8 | 21.8 |
| A | L2 | 3598 | 32.3 | 0.802 | 0.901 | 0.950 | 0.900 | 133.6 | 31.5 |
| A | L3 | 1071 | 44.9 | 0.800 | 0.894 | 0.950 | 0.896 | 179.3 | 44.8 |
| A | L4 | 560 | 54.2 | 0.780 | 0.896 | 0.941 | 0.896 | 228.2 | 54.0 |
| **A** | **ALL** | **10656** | **29.8** | **0.800** | **0.900** | **0.949** | **0.900** | **123.9** | **29.1** |
| C | ALL | 10656 | 41.5 | 0.792 | 0.898 | 0.948 | 0.900 | 187.3 | 40.9 |

- Coverage hits nominal at every level and holds per bucket, including the least liquid L4.
- Model A cuts point error by ~28% versus matrix pricing and gives intervals ~34% narrower at the same coverage.
- Interval width grows monotonically with illiquidity (96 → 228 bp at 90%), as it should.
- Fit on 18,213 training and 2,484 calibration bond-days; 139 outlier prints flagged out of 24,069.

Environment parameters, input file hashes, engine config and its hash are written to `report.json` on every run.

---

## 7. Inputs and outputs

### Inputs (`--data DIR`, CSV or Parquet)

| File | Required columns |
|---|---|
| `bonds` | `bond_id, issuer_id, sector, rating, seniority, issue_date, maturity_date, coupon_rate, coupon_freq, day_count, face_value, issue_size_cr` |
| `trades` | `trade_id, bond_id, trade_date, quantity_cr` and exactly one of `clean_price` / `yield` |
| `gsec_curve` | `date, tenor_years, yield` |

Synthetic runs also write `truth.parquet` and `metadata.json`. Only `eval/truth.py` may read ground truth (enforced by I14).

### Outputs (`--out DIR`)

| File | Content |
|---|---|
| `valuations.csv` | Model A: point spread, spread and price bounds per level, clean/dirty/accrued, YTM, G-sec yield, liquidity bucket, days since trade, anchor source, top drivers, peer bonds |
| `valuations_baseline.csv` | Same columns for Model C |
| `report.json` | Fit diagnostics, conformal summary per bucket, warnings, backtest summary, timings, environment, input hashes, config hash |
| `rejects.csv`, `dropped_trades.csv`, `outlier_prints.csv` | Audit trail for rejected rows and filtered prints |
| `backtest_predictions.parquet`, `backtest_summary.csv`, `calibration.csv`, `rolling_coverage.csv`, `backtest_refits.csv`, `truth_summary.csv` | Backtest artefacts |

---

## 8. API and web app

`make serve` starts FastAPI and the built web app on port 8000. With `--bootstrap`, a base demo run starts automatically if the store is empty.

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Liveness |
| `POST /api/runs` | Start a run from a synthetic scenario or uploaded files (multipart), returns 202 |
| `GET /api/runs`, `GET /api/runs/{run_id}` | Run status, model card, diagnostics |
| `GET /api/bonds` | Paginated, filterable blotter (rating, sector, bucket) |
| `GET /api/bonds/{bond_id}` | Single bond: term sheet, valuation, intervals, drivers, peers |
| `POST /api/price` | Ad-hoc term-sheet valuation (what-if) |
| `GET /api/metrics` | Backtest metrics for the model health page |
| `GET /api/curve` | Fitted G-sec curve for a date |

Runs are stored on disk (`<runs-dir>/<run_id>/`) and executed one at a time on a background worker. Fitted engines are cached in memory (LRU) and refitted deterministically after a restart. The OpenAPI document is snapshotted at `src/frontend/openapi.json` and a test fails if the API and the frontend contract drift apart.

Web app pages (hash-routed, static bundle):

- **Market Monitor**: virtualised blotter of every bond with filters by rating, sector and liquidity bucket, and a level toggle.
- **Bond Detail**: valuation card, interval band chart, top drivers, peer bonds.
- **Workbench**: price a new term sheet against the fitted model.
- **Model Health**: coverage per bucket and level, calibration curve, rolling coverage, Model A vs C.
- **Curve Explorer**: fitted G-sec curve per date and the fitting method used.
- **Runs**: start a new run from a scenario or uploaded files and switch between runs.

---

## 9. Configuration

All tunables live in one frozen, hashed `EngineConfig` (`src/backend/illiquid/engine/config.py`), validated on construction: coverage levels, quantiles, calibration window (60 bd), minimum calibration and training rows, peer and issuer windows, issuer shrinkage, outlier thresholds, liquidity bucket edges (5/30/90 bd), tenor bucket edges, thread count, grid size. The config hash appears in every report so any two runs can be compared.

---

## 10. Tech stack

- **Backend**: Python 3.12, NumPy, pandas, SciPy, LightGBM, Pydantic, FastAPI, Uvicorn, PyArrow
- **Testing**: pytest, Hypothesis, QuantLib (parity oracle, dev only), httpx; Vitest, Testing Library, jsdom
- **Frontend**: React 18, TypeScript, Vite, TanStack Query/Table/Virtual, Recharts, Tailwind, openapi-typescript + openapi-fetch
- **Build**: uv (locked), npm (locked), multi-stage Docker with digest-pinned bases
