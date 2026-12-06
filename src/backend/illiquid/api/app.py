"""FastAPI application factory (spec §7). Routes are thin wrappers over api.service and api.store."""

from __future__ import annotations

import logging
from importlib.metadata import version
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from illiquid.api.errors import ApiError, error_body
from illiquid.api.routes_market import router as market_router
from illiquid.api.routes_runs import router as runs_router
from illiquid.api.schemas import Health

log = logging.getLogger("illiquid.api")


def create_app(store=None, static_dir: Path | None = None) -> FastAPI:
    # Operation ids are the route function names (list_bonds, bond_detail, price, ...) for clean generated clients.
    app = FastAPI(title="Illiquid bond valuation API", version=version("illiquid"),
                  generate_unique_id_function=lambda route: route.name)
    app.state.store = store

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(status_code=exc.status, content=error_body(exc.code, exc.message, exc.details))

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content=error_body(
            "VALIDATION_ERROR", "request validation failed", {"errors": jsonable_encoder(exc.errors())}))

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = "NOT_FOUND" if exc.status_code == 404 else "HTTP_ERROR"
        return JSONResponse(status_code=exc.status_code, content=error_body(code, str(exc.detail)))

    @app.exception_handler(Exception)
    async def _internal(_: Request, exc: Exception) -> JSONResponse:
        log.error("unhandled API error", exc_info=exc)
        return JSONResponse(status_code=500, content=error_body("INTERNAL", "internal server error"))

    @app.get("/api/health", response_model=Health)
    def health() -> Health:
        return Health(status="ok", version=version("illiquid"))

    app.include_router(runs_router)
    app.include_router(market_router)
    if static_dir is not None:
        if not (Path(static_dir) / "index.html").is_file():
            raise FileNotFoundError(f"{static_dir} has no index.html; build the web app first (make web-build)")
        # Mounted last, so /api/* routes win. The web app uses hash routing, so no server-side fallback route is
        # needed; unknown paths still get the structured 404 from the HTTPException handler above.
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="web")
    return app
