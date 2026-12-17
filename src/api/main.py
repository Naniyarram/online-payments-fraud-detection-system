import os
import secrets
import time
from collections import deque
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.health import health_router
from src.api.routers import load_artifacts, router
from src.utils.logger import get_logger

load_dotenv()
logger = get_logger(__name__)
MAX_BODY = 65536


@asynccontextmanager
async def lifespan(app: FastAPI):
    key = os.getenv("API_KEY", "")
    if os.getenv("APP_ENV", "development") != "development" and len(key) < 32:
        raise RuntimeError("Set a strong API_KEY of at least 32 characters")
    app.state.key = key.encode()
    app.state.limit = int(os.getenv("RATE_LIMIT", "60"))
    if app.state.limit < 1:
        raise ValueError("RATE_LIMIT must be positive")
    app.state.calls = deque()
    load_artifacts()
    yield


app = FastAPI(
    title="Fraud Intelligence API",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
app.include_router(router)
app.include_router(health_router)


@app.exception_handler(RequestValidationError)
async def invalid_input(request, exc):
    return JSONResponse({"detail": "Invalid request payload"}, status_code=422)


@app.middleware("http")
async def guard(request: Request, call_next):
    start = time.monotonic()
    try:
        if request.method == "POST":
            key = app.state.key
            if key and not secrets.compare_digest(
                request.headers.get("x-api-key", "").encode(), key
            ):
                return JSONResponse({"detail": "Unauthorized"}, 401)
            calls = app.state.calls
            while calls and calls[0] <= start - 60:
                calls.popleft()
            if len(calls) >= app.state.limit:
                return JSONResponse(
                    {"detail": "Rate limited"}, 429, headers={"Retry-After": "60"}
                )
            calls.append(start)
            if (
                request.headers.get("content-type", "").split(";")[0].strip().lower()
                != "application/json"
            ):
                return JSONResponse({"detail": "Expected JSON"}, 415)
        response = await call_next(request)
    except Exception as exc:  # noqa: BLE001 - redact unexpected errors at the API boundary
        logger.error("Request failed (%s)", type(exc).__name__)
        response = JSONResponse({"detail": "Internal server error"}, 500)
    route = request.scope.get("route")
    logger.info(
        "route=%s status=%d duration_ms=%.1f",
        getattr(route, "path", "unknown"),
        response.status_code,
        (time.monotonic() - start) * 1000,
    )
    response.headers["Cache-Control"] = "no-store"
    return response


class BodyLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if len(body) + len(message["body"]) > MAX_BODY:
                return await JSONResponse({"detail": "Payload too large"}, 413)(
                    scope, receive, send
                )
            body.extend(message["body"])
            if not message.get("more_body"):
                break

        async def replay():
            nonlocal body
            if body is None:
                return await receive()
            data, body = bytes(body), None
            return {"type": "http.request", "body": data}

        await self.app(scope, replay, send)


app.add_middleware(BodyLimit)
origins = [s.strip() for s in os.getenv("CORS_ORIGINS", "").split(",") if s.strip()]
if "*" in origins:
    raise ValueError("CORS requires explicit origins")
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["POST", "GET"],
    allow_headers=["Content-Type", "X-API-Key"],
)


@app.get("/")
def root():
    return {"service": "Fraud Intelligence Platform API", "status": "online"}
