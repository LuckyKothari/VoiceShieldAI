"""VocalShield AI FastAPI Main Entrypoint."""

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from apps.dashboard.router import router as dashboard_router
from apps.simulator.router import router as simulator_router
from services.api.config import get_settings
from services.api.dependencies import get_fusion_engine
from services.api.routers.analysis import router as analysis_router
from services.api.routers.bank_api import router as bank_api_router
from services.api.routers.health import router as health_router
from services.api.routers.threats import router as threats_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("vocalshield")

STATIC_DIR = Path(__file__).resolve().parent.parent.parent / "apps" / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan context for model pre-warming and resource teardown."""
    settings = get_settings()
    logger.info("Initializing %s v%s in %s mode", settings.app_name, settings.app_version, settings.environment)
    logger.info("Privacy Invariant Check: Zero raw media persistence enforced = %s", settings.enforce_zero_raw_storage)

    # Pre-warm singleton neural model caches in memory
    logger.info("Pre-warming MultiModalFusionEngine neural models...")
    _ = get_fusion_engine()
    logger.info("All neural models loaded and cached in memory.")

    yield
    logger.info("Shutting down %s...", settings.app_name)


def create_app() -> FastAPI:
    """Application factory for VocalShield AI."""
    settings = get_settings()

    app = FastAPI(
        title="VocalShield AI API",
        description="The antivirus for the human voice and face — Real-time deepfake & voice-clone detection engine.",
        version=settings.app_version,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/api/v1/openapi.json",
        lifespan=lifespan,
    )

    # CORS Middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount Static Assets
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    # Global Exception Handler
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled error processing request %s: %s", request.url.path, str(exc), exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"error": "InternalServerError", "message": "An unexpected error occurred during processing."},
        )

    # Routers
    app.include_router(dashboard_router)
    app.include_router(simulator_router)
    app.include_router(health_router)
    app.include_router(analysis_router)
    app.include_router(threats_router)
    app.include_router(bank_api_router)

    return app


app = create_app()
