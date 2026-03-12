from fastapi import APIRouter, File, HTTPException, UploadFile

from src.helpers.response import success_response
from src.models.classifier import classifier

router = APIRouter()


def _validate_image(content_type: str | None) -> None:
    if not content_type or not content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Formato de imagen inválido. Envíe un archivo de imagen (jpg, png, etc.)",
        )


@router.post("/predict/vgg16", status_code=200)
async def predict_vgg16(file: UploadFile = File(...)):
    """
    Clasificación de cáncer de pulmón en CT-Scan usando el modelo VGG16.
    Clases: adenocarcinoma, large.cell.carcinoma, normal, squamous.cell.carcinoma
    """
    _validate_image(file.content_type)
    img_bytes = await file.read()

    if "vgg16" not in classifier.modelos_disponibles:
        raise HTTPException(
            status_code=503,
            detail="Modelo VGG16 no disponible. Verifique que el archivo vvg16.h5 exista en model/",
        )

    result = classifier.predict_vgg16_bytes(img_bytes)
    return success_response(result, "Predicción VGG16 exitosa", status_code=200)


@router.post("/predict/resnet", status_code=200)
async def predict_resnet(file: UploadFile = File(...)):
    """
    Clasificación de cáncer de pulmón en CT-Scan usando el modelo ResNet50.
    Clases: adenocarcinoma, large.cell.carcinoma, normal, squamous.cell.carcinoma
    """
    _validate_image(file.content_type)
    img_bytes = await file.read()

    if "resnet" not in classifier.modelos_disponibles:
        raise HTTPException(
            status_code=503,
            detail="Modelo ResNet no disponible. Verifique que model_ResNet50_acc_max.pt exista en model/",
        )

    result = classifier.predict_resnet_bytes(img_bytes)
    return success_response(result, "Predicción ResNet exitosa", status_code=200)


@router.post("/predict", status_code=200)
async def predict_all(file: UploadFile = File(...)):
    """
    Clasificación con ambos modelos (VGG16 y ResNet).
    Retorna resultados de cada modelo y un resumen comparativo (consenso, modelo más confiado).
    """
    _validate_image(file.content_type)
    img_bytes = await file.read()

    if not classifier.modelos_disponibles:
        raise HTTPException(
            status_code=503,
            detail="Ningún modelo disponible. Verifique que los archivos de modelo existan en model/",
        )

    result = classifier.predict_all_models_bytes(img_bytes)
    return success_response(result, "Evaluación exitosa", status_code=200)


@router.get("/models", status_code=200)
async def get_available_models():
    """Lista los modelos cargados y disponibles para predicción."""
    return success_response(
        {"modelos": classifier.modelos_disponibles},
        "Modelos disponibles",
        status_code=200,
    )


@router.get("/classes", status_code=200)
async def get_classes():
    """Retorna las clases de clasificación del dataset."""
    return success_response(
        {"clases": classifier.class_names},
        "Clases de clasificación",
        status_code=200,
    )
