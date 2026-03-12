from fastapi import APIRouter, File, HTTPException, UploadFile

from src.constants.general import MODELS_METRICS, MODELS_OBJECTIVE_TEXT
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


@router.get("/trained-models", status_code=200)
async def get_trained_models_view():
    """
    Vista informativa de los modelos entrenados.

    Retorna el objetivo del sistema y las métricas de los modelos VGG16 y ResNet50.
    Esta información es estática (proveniente de la fase de evaluación) y pensada
    para que el frontend pueda mostrar una tabla como la del informe.
    """
    # Filtramos por los modelos que realmente están cargados, pero dejamos las
    # métricas listas para que sólo se necesite colocar los archivos de modelo (.h5 / .pt).
    modelos_disponibles = classifier.modelos_disponibles

    modelos_info = []
    for key, info in MODELS_METRICS.items():
        modelos_info.append(
            {
                "id": key,
                "nombre": info.get("nombre"),
                "framework": info.get("framework"),
                "archivo_esperado": info.get("archivo_esperado"),
                "esta_cargado": key in modelos_disponibles,
                "metrics": info.get("metrics", {}),
            }
        )

    payload = {
        "objetivo": MODELS_OBJECTIVE_TEXT,
        "modelos": modelos_info,
    }

    return success_response(
        payload,
        "Información de modelos entrenados",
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
