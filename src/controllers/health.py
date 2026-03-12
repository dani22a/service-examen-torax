from fastapi import APIRouter

from src.helpers.response import success_response
from src.models.classifier import classifier

router = APIRouter()


@router.get("/health", status_code=200)
async def health_check():
    """Verifica que el servicio esté activo y los modelos cargados."""
    return success_response(
        {
            "status": "ok",
            "modelos_disponibles": classifier.modelos_disponibles,
        },
        "Servicio operativo",
        status_code=200,
    )
