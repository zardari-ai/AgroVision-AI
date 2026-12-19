"""FastAPI application entry point for AgroVision AI."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from logging.handlers import RotatingFileHandler

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend import config as cfg
from backend.api.routes import router
from backend.database import db as db_mod

logger = logging.getLogger("agrovision.api")


def setup_logging() -> None:
    cfg.ensure_dirs()
    log_file = cfg.path_of("logs_dir") / "agrovision.log"
    root = logging.getLogger()
    if not any(isinstance(h, RotatingFileHandler) for h in root.handlers):
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        file_handler = RotatingFileHandler(log_file, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        file_handler.setFormatter(formatter)
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        root.addHandler(file_handler)
        root.addHandler(stream_handler)
        root.setLevel(logging.INFO)
    for noisy in ("urllib3", "PIL", "multipart", "python_multipart"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg.ensure_dirs()
    db_path = db_mod.init_db()
    logger.info("AgroVision AI API started | db=%s | confidence threshold=%.2f",
                db_path, cfg.CONFIG["inference"]["confidence_threshold"])
    yield
    logger.info("AgroVision AI API stopped")


def create_app() -> FastAPI:
    setup_logging()
    app = FastAPI(
        title="AgroVision AI API",
        description="Deep Learning-Based Plant Disease Detection and Explainable AI System - backend API.",
        version=cfg.CONFIG["project"]["version"],
        lifespan=lifespan,
    )
    origins = cfg.CONFIG["api"].get("cors_origins", [])
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)

    for route, key in (("/media", "data_dir"), ("/plots", "plots_dir"), ("/reports", "reports_dir")):
        directory = cfg.path_of(key)
        directory.mkdir(parents=True, exist_ok=True)
        app.mount(route, StaticFiles(directory=str(directory)), name=key)

    @app.get("/", include_in_schema=False)
    def root():
        return {
            "app": cfg.CONFIG["project"]["name"],
            "version": cfg.CONFIG["project"]["version"],
            "docs": "/docs",
            "health": "/api/health",
        }

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal server error. Check logs/agrovision.log."})

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.api.main:app", host=cfg.CONFIG["api"]["host"], port=int(cfg.CONFIG["api"]["port"]),
                reload=False)
