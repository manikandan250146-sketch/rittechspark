from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import router as api_router
from app.config import logger, settings
from app.db.database import init_db
from app.sample_builder import ensure_sample_dataset


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_directories()
    init_db()
    ensure_sample_dataset()
    logger.info("FLOODGUARD AI backend initialized (DB=%s)", settings.db_file)
    yield


app = FastAPI(
    title="FLOODGUARD AI — Disaster Assessment & Emergency Response API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list + ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/uploads", StaticFiles(directory=str(settings.uploads_path)), name="uploads")
app.mount("/outputs", StaticFiles(directory=str(settings.outputs_path)), name="outputs")
app.mount("/samples", StaticFiles(directory=str(settings.samples_path)), name="samples")

app.include_router(api_router)
