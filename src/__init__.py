import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from src.config import get_config
from src.controllers import router

config = get_config()


def create_app() -> FastAPI:
    app = FastAPI(
        title="API Clasificación Cáncer de Pulmón CT-Scan",
        version="1.0.0",
        description="API REST para clasificación de enfermedades de cáncer de pulmón en imágenes CT-Scan usando modelos VGG16 y ResNet50",
        debug=config.DEBUG,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "*"],
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"],
        allow_headers=["*"],
        expose_headers=["*"],
        max_age=60 * 60 * 24,
    )

    app.add_middleware(GZipMiddleware, minimum_size=1024)
    app.include_router(router, prefix="/api/v1")

    return app
