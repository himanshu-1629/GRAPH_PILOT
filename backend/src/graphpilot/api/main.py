"""FastAPI application factory for GraphPilot Gate 7."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from graphpilot.api.config import API_VERSION, PROJECT_NAME, ApiSettings
from graphpilot.api.lifespan import build_lifespan
from graphpilot.api.routers import (
    benchmarks,
    graphs,
    health,
    intelligence,
    maxcut,
    metadata,
    noise,
    qaoa,
)
from graphpilot.api.schemas.errors import ApiErrorDetail, ApiErrorResponse


API_DESCRIPTION = """
Typed FastAPI integration layer over the verified GraphPilot quantum/classical and ML core.

**Four distinct output types — never confused:**
1. **Classical exact Max-Cut result** (`/api/v1/maxcut/exact`): exhaustive brute-force reference (max 12 nodes).
2. **Ideal simulated QAOA expected objective** (`/api/v1/qaoa/optimize`, `mode="ideal"`): exact local statevector expectation.
3. **Finite-shot sampled QAOA result** (`/api/v1/qaoa/optimize`, `mode="sampled"`): local Qiskit Aer shot counts with declared `shots` and `seed`.
4. **ML-predicted candidate score** (`/api/v1/ml/rank-candidates`): offline prediction from the frozen Gate 5 ExtraTrees surrogate (`is_prediction=true`, `simulator_evaluated=false`).

All quantum execution is local CPU simulation — **not** physical QPU hardware.
""".strip()


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    cfg = settings or ApiSettings()
    app = FastAPI(
        title=PROJECT_NAME,
        version=API_VERSION,
        description=API_DESCRIPTION,
        lifespan=build_lifespan(cfg),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        details = [
            ApiErrorDetail(
                field=".".join(str(part) for part in err.get("loc", ())),
                message=str(err.get("msg", "Invalid input")),
            ).model_dump()
            for err in exc.errors()
        ]
        payload = ApiErrorResponse(
            error_code="validation_error",
            message="Request validation failed.",
            details=details,
        )
        return JSONResponse(status_code=422, content=payload.model_dump())

    @app.exception_handler(HTTPException)
    async def http_error_handler(_: Request, exc: HTTPException) -> JSONResponse:
        code = "service_unavailable" if exc.status_code == 503 else "bad_request"
        payload = ApiErrorResponse(
            error_code=code,
            message=str(exc.detail),
            details=[],
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(Exception)
    async def unhandled_error_handler(_: Request, __: Exception) -> JSONResponse:
        payload = ApiErrorResponse(
            error_code="internal_error",
            message="An unexpected internal error occurred.",
            details=[],
        )
        return JSONResponse(status_code=500, content=payload.model_dump())

    app.include_router(health.router)
    app.include_router(metadata.router)
    app.include_router(graphs.router)
    app.include_router(maxcut.router)
    app.include_router(qaoa.router)
    app.include_router(intelligence.router)
    app.include_router(benchmarks.router)
    app.include_router(noise.router)
    return app


app = create_app()
