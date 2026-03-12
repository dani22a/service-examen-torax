from fastapi import APIRouter

from src.controllers.evaluation import router as evaluation_router
from src.controllers.health import router as health_router

router = APIRouter()

router.include_router(health_router, tags=["health"])
router.include_router(
    evaluation_router,
    prefix="/evaluation",
    tags=["evaluation"],
)
