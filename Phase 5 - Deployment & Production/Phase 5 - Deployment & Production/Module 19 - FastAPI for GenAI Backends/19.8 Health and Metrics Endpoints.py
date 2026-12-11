# 19.8 Health and Metrics Endpoints
# Diterapkan di proyek modular pada: src/routers/health.py
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import APIRouter, FastAPI, Request
from pydantic import BaseModel


def _load_env() -> None:
    load_dotenv()
    if not os.environ.get("OPENROUTER_API_KEY"):
        for parent in Path(__file__).resolve().parents:
            env_file = parent / ".env"
            if env_file.is_file():
                load_dotenv(env_file)
                break


_load_env()
router = APIRouter()


class HealthResponse(BaseModel):
    status: str
    uptime_s: float
    version: str
    checks: dict


@router.get("/health", response_model=HealthResponse)
async def health(req: Request) -> HealthResponse:
    start_time = getattr(req.app.state, "start_time", time.time())
    uptime = round(time.time() - start_time, 1)

    checks: dict[str, str] = {}
    if os.environ.get("OPENROUTER_API_KEY"):
        checks["openrouter"] = "ok"
    else:
        checks["openrouter"] = "degraded: OPENROUTER_API_KEY not set"

    return HealthResponse(
        status="ok" if all(v == "ok" for v in checks.values()) else "degraded",
        uptime_s=uptime,
        version=os.environ.get("APP_VERSION", "1.0.0"),
        checks=checks,
    )


@router.get("/metrics")
async def metrics(req: Request) -> dict:
    """
    Basic metrics endpoint.
    For production use prometheus-fastapi-instrumentator.
    """
    start_time = getattr(req.app.state, "start_time", time.time())
    return {
        "uptime_seconds": round(time.time() - start_time, 1),
        "requests_total": getattr(req.app.state, "requests_total", 0),
        "requests_errored": getattr(req.app.state, "requests_errored", 0),
        "tokens_total": getattr(req.app.state, "tokens_total", 0),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.start_time = time.time()
    app.state.requests_total = 10
    app.state.requests_errored = 0
    app.state.tokens_total = 2450
    yield


if __name__ == "__main__":
    from fastapi.testclient import TestClient

    app = FastAPI(lifespan=lifespan)
    app.include_router(router)
    with TestClient(app) as client:
        print("/health ->", client.get("/health").json())
        print("/metrics ->", client.get("/metrics").json())
