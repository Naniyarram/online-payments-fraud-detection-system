import os
from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException

from src.api import routers

health_router = APIRouter(tags=["Health"])


@health_router.get("/health")
def health_check():
    """
    Liveness probe.
    If this endpoint returns anything other than 200, the process is dead.
    """
    return {
        "status": "healthy",
        "service": "Enterprise Fraud Intelligence API",
        "version": "1.0.0",
        "environment": os.getenv("APP_ENV", "development"),
        "timestamp": datetime.now(UTC).isoformat(),
    }


@health_router.get("/ready")
def readiness_check():
    """
    Readiness probe.
    Checks whether the ML artifacts loaded during startup are actually
    available. If they aren't, the service is alive but can't serve
    predictions, so we return 503.
    """
    model_loaded = routers.MODEL is not None
    pipeline_loaded = routers.PIPELINE is not None

    if not model_loaded or not pipeline_loaded:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "not_ready",
                "model_loaded": model_loaded,
                "pipeline_loaded": pipeline_loaded,
                "service": "Enterprise Fraud Intelligence API",
            },
        )

    return {
        "status": "ready",
        **routers.METADATA,
        "model_loaded": model_loaded,
        "pipeline_loaded": pipeline_loaded,
        "service": "Enterprise Fraud Intelligence API",
    }
