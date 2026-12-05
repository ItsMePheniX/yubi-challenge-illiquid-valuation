"""Pydantic request/response models: the API contract (Plan 4 generates TypeScript types from the OpenAPI)."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field


class ErrorBody(BaseModel):
    """Every non-2xx response body (spec §7)."""
    code: str
    message: str
    details: dict[str, Any] = {}


class Health(BaseModel):
    status: str
    version: str


RunState = Literal["queued", "running", "done", "failed"]


class RunSpecOut(BaseModel):
    source: str
    scenario: str
    seed: int
    n_issuers: int | None = None
    n_days: int | None = None
    valuation_date: str | None = None
    backtest: bool


class RunStatus(BaseModel):
    run_id: str
    state: RunState
    spec: RunSpecOut
    created_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    as_of: str | None = None
    n_valued: int | None = None
    n_rejects: int | None = None
    warnings: list[str] = []
    timings: dict[str, float] = {}


class RejectOut(BaseModel):
    file: str
    row: int | None = None
    record_id: str | None = None
    reason: str


class ValidationSummary(BaseModel):
    n_rejects: int
    by_file: dict[str, int]
    by_reason: dict[str, int]
    rejects: list[RejectOut]


class LevelStats(BaseModel):
    level: float
    cov: float | None
    aci_cov: float | None = None
    width: float | None
    winkler: float | None
    pinball: float | None


class SummaryRow(BaseModel):
    model: str
    bucket: str
    n: int
    mae: float | None
    rmse: float | None
    levels: list[LevelStats]


class TruthLevel(BaseModel):
    level: float
    cov: float | None


class TruthRow(BaseModel):
    model: str
    bucket: str
    n: int
    mae_truth: float | None
    rmse_truth: float | None
    levels: list[TruthLevel]


class CalibrationRow(BaseModel):
    model: str
    nominal: float
    empirical: float | None
    n: int


class RollingRow(BaseModel):
    model: str
    date: str = Field(description="ISO date of the business day ending the rolling window")
    static: float | None
    aci: float | None
    n: int


class RunDetail(RunStatus):
    validation: ValidationSummary | None = None
    headline: list[SummaryRow] = []


class RunCreated(BaseModel):
    run_id: str
    state: RunState


class Band(BaseModel):
    level: float
    spread_lo: float | None
    spread_hi: float | None
    price_lo: float | None
    price_hi: float | None


class Driver(BaseModel):
    feature: str
    contribution_bp: float


class ValuationOut(BaseModel):
    model: str
    point_spread_bp: float | None
    clean_price: float | None
    dirty_price: float | None
    accrued: float | None
    ytm: float | None
    gsec_yield: float | None
    liquidity_bucket: str
    days_since_trade: float | None = Field(description="business days since the last clean trade")
    anchor_source: str
    bands: list[Band]
    drivers: list[Driver]
    peer_ids: list[str]


class Facets(BaseModel):
    ratings: list[str]
    sectors: list[str]
    buckets: list[str]


class BlotterRow(BaseModel):
    bond_id: str
    issuer_id: str
    sector: str
    rating: str
    maturity_date: str
    coupon_rate: float
    last_trade_date: str | None = Field(description="date of the last clean (non-outlier) trade before as_of")
    days_since_trade: float | None = Field(description="business days since the last clean trade")
    liquidity_bucket: str
    anchor_source: str
    point_spread_bp: float | None
    spread_lo: float | None
    spread_hi: float | None
    band_width_bp: float | None
    clean_price: float | None
    price_lo: float | None
    price_hi: float | None


class BlotterPage(BaseModel):
    run_id: str
    total: int
    page: int
    page_size: int
    model: str
    level: float
    facets: Facets
    items: list[BlotterRow]


class TermSheet(BaseModel):
    bond_id: str = "WHATIF"
    issuer_id: str
    sector: str
    rating: str
    seniority: Literal["secured", "unsecured"] = "unsecured"
    issue_date: date
    maturity_date: date
    coupon_rate: float = Field(ge=0.0, le=0.30)
    coupon_freq: Literal[1, 2, 4] = 2
    day_count: str = "ACT/365F"
    face_value: float = Field(100.0, gt=0.0)
    issue_size_cr: float = Field(gt=0.0)


class TermSheetOut(BaseModel):
    bond_id: str
    issuer_id: str
    sector: str
    rating: str
    seniority: str
    issue_date: date
    maturity_date: date
    coupon_rate: float
    coupon_freq: int
    day_count: str
    face_value: float
    issue_size_cr: float


class PeerOut(BaseModel):
    bond_id: str
    issuer_id: str
    rating: str
    maturity_date: str | None
    point_spread_bp: float | None
    clean_price: float | None
    days_since_trade: float | None


class TradeOut(BaseModel):
    trade_id: str
    trade_date: str
    clean_price: float | None
    quoted_yield: float | None
    quantity_cr: float | None
    ytm: float | None
    spread_bp: float | None
    outlier: bool
    dropped_reason: str | None


class BandPoint(BaseModel):
    """Walk-forward model estimate on one past date, in spread, yield and clean-price terms. Prices fall as
    spreads rise, so price_lo comes from spread_hi and price_hi from spread_lo (same convention as Band)."""
    date: str
    level: float
    observed_spread_bp: float | None
    observed_ytm: float | None
    observed_price: float | None
    point_spread_bp: float | None
    spread_lo: float | None
    spread_hi: float | None
    gsec_yield: float | None
    point_ytm: float | None
    ytm_lo: float | None
    ytm_hi: float | None
    point_price: float | None
    price_lo: float | None
    price_hi: float | None


class BondDetail(BaseModel):
    run_id: str
    as_of: str
    term_sheet: TermSheetOut
    valuations: list[ValuationOut]
    peers: list[PeerOut]
    trade_history: list[TradeOut]
    band_history: list[BandPoint]


class PriceOut(BaseModel):
    run_id: str
    as_of: str
    term_sheet: TermSheetOut
    valuations: list[ValuationOut]


class WidthHistogram(BaseModel):
    model: str
    edges: list[float]
    counts: list[int]


class MetricsOut(BaseModel):
    run_id: str
    level: float
    summary: list[SummaryRow]
    calibration: list[CalibrationRow]
    rolling: list[RollingRow]
    truth: list[TruthRow]
    width_histogram: list[WidthHistogram]


class CurvePoint(BaseModel):
    tenor_years: float
    yield_: float | None = Field(alias="yield")

    model_config = {"populate_by_name": True}


class CurveOut(BaseModel):
    run_id: str
    date: str
    curve_date: str
    kind: str
    available_dates: list[str]
    fitted: list[CurvePoint]
    points: list[CurvePoint]
