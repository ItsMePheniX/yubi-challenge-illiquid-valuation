"""Market routes (spec §7): blotter, bond detail, what-if pricing, model health and the G-sec curve."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Query, Request

from illiquid.api import service
from illiquid.api.deps import ERROR_RESPONSES, get_store, resolve_run
from illiquid.api.errors import ApiError
from illiquid.api.schemas import BlotterPage, BondDetail, CurveOut, MetricsOut, PriceOut, TermSheet

router = APIRouter(prefix="/api", tags=["market"], responses=ERROR_RESPONSES)


def _bad_input(exc: Exception) -> ApiError:
    return ApiError(400, "BAD_INPUT", str(exc))


@router.get("/bonds", response_model=BlotterPage)
def list_bonds(
    request: Request,
    run_id: str | None = None,
    q: str | None = None,
    rating: Annotated[list[str] | None, Query()] = None,
    sector: Annotated[list[str] | None, Query()] = None,
    bucket: Annotated[list[str] | None, Query()] = None,
    model: Literal["A", "C"] = "A",
    level: float = 0.9,
    sort: str = "bond_id",
    desc: bool = False,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=1000)] = 100,
) -> BlotterPage:
    rd = resolve_run(get_store(request), run_id)
    try:
        out = service.blotter(rd, q=q, ratings=rating, sectors=sector, buckets=bucket, model=model, level=level,
                              sort=sort, desc=desc, page=page, page_size=page_size)
    except ValueError as exc:
        raise _bad_input(exc) from None
    return BlotterPage(**out)


@router.get("/bonds/{bond_id}", response_model=BondDetail)
def bond_detail(request: Request, bond_id: str, run_id: str | None = None) -> BondDetail:
    rd = resolve_run(get_store(request), run_id)
    try:
        return BondDetail(**service.bond_detail(rd, bond_id))
    except KeyError:
        raise ApiError(404, "BOND_NOT_FOUND", f"bond {bond_id} is not valued in run {rd.run_id}",
                       {"bond_id": bond_id, "run_id": rd.run_id}) from None


@router.post("/price", response_model=PriceOut)
def price(request: Request, term_sheet: TermSheet, run_id: str | None = None) -> PriceOut:
    rd = resolve_run(get_store(request), run_id)
    try:
        return PriceOut(**service.price_term_sheet(rd, term_sheet.model_dump(mode="json")))
    except ValueError as exc:
        raise _bad_input(exc) from None


@router.get("/metrics", response_model=MetricsOut)
def metrics(request: Request, run_id: str | None = None) -> MetricsOut:
    return MetricsOut(**service.metrics(resolve_run(get_store(request), run_id)))


@router.get("/curve", response_model=CurveOut)
def curve(request: Request, run_id: str | None = None, date: str | None = None) -> CurveOut:
    rd = resolve_run(get_store(request), run_id)
    try:
        return CurveOut(**service.curve(rd, date))
    except ValueError as exc:
        raise _bad_input(exc) from None
