"""Run lifecycle routes (spec §7): start runs from a synthetic scenario or uploaded files, list and inspect them."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, Form, Request, UploadFile

from illiquid.api import service
from illiquid.api.deps import ERROR_RESPONSES, get_store, status_or_404
from illiquid.api.errors import ApiError
from illiquid.api.schemas import RunCreated, RunDetail, RunStatus, ValidationSummary
from illiquid.api.store import MAX_DAYS, MAX_ISSUERS, SEED_MAX, RunSpec

router = APIRouter(prefix="/api", tags=["runs"], responses={k: v for k, v in ERROR_RESPONSES.items() if k != 409})


@router.post("/runs", response_model=RunCreated, status_code=202)
async def create_run(
    request: Request,
    scenario: Annotated[str, Form()] = "base",
    seed: Annotated[int, Form(ge=0, le=SEED_MAX)] = 42,
    n_issuers: Annotated[int | None, Form(ge=1, le=MAX_ISSUERS)] = None,
    n_days: Annotated[int | None, Form(ge=1, le=MAX_DAYS)] = None,
    valuation_date: Annotated[str | None, Form()] = None,
    backtest: Annotated[bool, Form()] = True,
    bonds: Annotated[UploadFile | None, File()] = None,
    trades: Annotated[UploadFile | None, File()] = None,
    gsec_curve: Annotated[UploadFile | None, File()] = None,
) -> RunCreated:
    store = get_store(request)
    given = {k: f for k, f in (("bonds", bonds), ("trades", trades), ("gsec_curve", gsec_curve)) if f is not None}
    uploads = {k: (f.filename or f"{k}.csv", await f.read()) for k, f in given.items()}
    spec = RunSpec(source="upload" if uploads else "synthetic", scenario=scenario, seed=seed, n_issuers=n_issuers,
                   n_days=n_days, valuation_date=valuation_date or None, backtest=backtest)
    try:
        run_id = store.create(spec, uploads or None)
    except ValueError as exc:
        raise ApiError(400, "BAD_INPUT", str(exc)) from None
    return RunCreated(run_id=run_id, state="queued")


@router.get("/runs", response_model=list[RunStatus])
def list_runs(request: Request) -> list[RunStatus]:
    return [RunStatus(**st) for st in get_store(request).list()]


@router.get("/runs/{run_id}", response_model=RunDetail)
def run_detail(request: Request, run_id: str) -> RunDetail:
    store = get_store(request)
    st = status_or_404(store, run_id)
    extra: dict = {}
    if st["state"] == "done":
        art = store.artifacts(run_id)  # outputs/ only: run detail never forces an engine refit
        if art.rejects is not None:
            extra["validation"] = ValidationSummary(**service.validation_summary(art.rejects))
        extra["headline"] = service.headline(art.summary)
    return RunDetail(**st, **extra)
