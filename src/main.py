"""
main.py
-------
API Gateway for FieldOps-Agentic Engine.

Exposes:
    POST /api/v1/dispatch   -> accepts a transcribed technician query,
                                checks Redis cache, and on a miss routes
                                the query through the LangGraph engine,
                                caching the result (successful runs only).
    GET  /healthz           -> liveness/readiness probe for Docker/K8s.

Run directly:
    uvicorn src.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError

from src.agent import run_agent
from src.cache.redis_client import dispatch_cache
from src.config import settings
from src.graph_db.neo4j_client import neo4j_client
from src.schemas import NextBestAction

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Manage shared resource lifecycle (Neo4j driver) across app lifetime."""
    logger.info("Starting FieldOps API Gateway...")
    try:
        neo4j_client.connect()
    except Exception:  # noqa: BLE001 - startup must not fail if Neo4j is down
        logger.warning("Neo4j not reachable at startup; will retry on first query.")
    yield
    logger.info("Shutting down FieldOps API Gateway...")
    neo4j_client.close()


app = FastAPI(
    title="FieldOps-Agentic Engine",
    description="Voice-activated decision system for field network technicians.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class DispatchRequest(BaseModel):
    """Payload sent from the edge voice service after transcription."""

    query_text: str = Field(
        ..., min_length=1, max_length=2000,
        description="Transcribed technician voice query.",
    )
    technician_id: str | None = Field(
        default=None, description="Optional technician identifier for audit logging.",
    )


class DispatchResponse(NextBestAction):
    """Structured Next-Best-Action response plus gateway metadata."""

    cache_hit: bool
    latency_ms: float


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/healthz", tags=["ops"])
async def health_check() -> JSONResponse:
    """Basic liveness probe; also surfaces downstream dependency health."""
    redis_ok = await run_in_threadpool(dispatch_cache.health_check)
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={"status": "ok", "redis_connected": redis_ok},
    )


@app.post(
    "/api/v1/dispatch",
    response_model=DispatchResponse,
    tags=["dispatch"],
    summary="Dispatch a technician query through cache + LangGraph engine",
)
async def dispatch(request: DispatchRequest) -> DispatchResponse:
    """
    Receive a transcribed query, check the Redis cache (hashed on query
    text), and on a miss run it through the LangGraph multi-agent engine,
    caching the structured result for future identical queries.

    The agent, Neo4j driver and Redis client are all synchronous, so every
    blocking call runs in Starlette's worker threadpool to keep the event
    loop free for other requests. Fallback / degraded results (any node
    reported an error) are returned to the caller but never cached.
    """
    start = time.perf_counter()

    if not request.query_text.strip():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="query_text cannot be empty.")

    cached = await run_in_threadpool(dispatch_cache.get, request.query_text)
    if cached is not None:
        try:
            elapsed_ms = (time.perf_counter() - start) * 1000
            response = DispatchResponse(**cached, cache_hit=True, latency_ms=round(elapsed_ms, 2))
            logger.info("Cache HIT for query (technician_id=%s)", request.technician_id)
            return response
        except (TypeError, ValidationError):
            logger.warning("Cached payload failed validation; ignoring and re-running agent.")

    logger.info("Cache MISS; routing through LangGraph agent (technician_id=%s)", request.technician_id)
    try:
        result = await run_in_threadpool(run_agent, request.query_text)
    except Exception as exc:
        logger.exception("Agent execution failed.")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Agent engine failure: {exc}",
        ) from exc

    # Validate before caching so a malformed decision is never persisted.
    elapsed_ms = (time.perf_counter() - start) * 1000
    try:
        response = DispatchResponse(**result.decision, cache_hit=False, latency_ms=round(elapsed_ms, 2))
    except (TypeError, ValidationError) as exc:
        logger.exception("Agent returned a malformed decision payload.")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Agent engine returned a malformed decision.",
        ) from exc

    if result.cacheable:
        await run_in_threadpool(
            dispatch_cache.set,
            request.query_text,
            result.decision,
            settings.redis_cache_ttl_seconds,
        )
    else:
        logger.warning("Not caching degraded agent result: %s", result.error)

    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.main:app", host=settings.gateway_host, port=settings.gateway_port, reload=True)
