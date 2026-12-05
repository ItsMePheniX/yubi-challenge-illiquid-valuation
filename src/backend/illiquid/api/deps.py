"""Shared route helpers: store lookup and run resolution with structured errors."""

from __future__ import annotations

from fastapi import Request

from illiquid.api.errors import ApiError
from illiquid.api.schemas import ErrorBody
from illiquid.api.store import RunData, RunStore


def get_store(request: Request) -> RunStore:
    store = request.app.state.store
    if store is None:
        raise ApiError(503, "NO_STORE", "the API was started without a run store")
    return store


def status_or_404(store: RunStore, run_id: str) -> dict:
    try:
        return store.status(run_id)
    except KeyError:
        raise ApiError(404, "RUN_NOT_FOUND", f"run {run_id} not found", {"run_id": run_id}) from None


def resolve_run(store: RunStore, run_id: str | None) -> RunData:
    if run_id is None:
        run_id = store.latest_done()
        if run_id is None:
            act = store.active()
            if act is not None:  # e.g. the bootstrap run: tell the client to wait, not to start another run
                raise ApiError(409, "RUN_NOT_READY", f"no finished run yet; run {act['run_id']} is {act['state']}",
                               {"run_id": act["run_id"], "state": act["state"], "error": None})
            raise ApiError(404, "NO_RUNS", "no finished run yet; start one with POST /api/runs")
    st = status_or_404(store, run_id)
    if st["state"] != "done":
        raise ApiError(409, "RUN_NOT_READY", f"run {run_id} is {st['state']}",
                       {"run_id": run_id, "state": st["state"], "error": st["error"]})
    return store.data(run_id)


# Documented on every API route so the OpenAPI (and the TypeScript generated from it) carries the real error shape.
# Declaring 422 replaces FastAPI's default HTTPValidationError schema, which this API never returns.
ERROR_RESPONSES: dict = {
    400: {"model": ErrorBody, "description": "BAD_INPUT: the request is well-formed but its values are unusable"},
    404: {"model": ErrorBody, "description": "RUN_NOT_FOUND, BOND_NOT_FOUND or NO_RUNS"},
    409: {"model": ErrorBody, "description": "RUN_NOT_READY: the run is queued, running or failed"},
    422: {"model": ErrorBody, "description": "VALIDATION_ERROR: the request does not match the schema"},
    500: {"model": ErrorBody, "description": "INTERNAL: unexpected server error"},
    503: {"model": ErrorBody, "description": "NO_STORE: the API was started without a run store"},
}
