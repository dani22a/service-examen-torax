from pathlib import Path

MODEL_DIR = Path(__file__).parent.parent.parent / "model"

# VGG16: formato Keras .h5 (keras.models.load_model)
MODEL_PATH_VGG16 = MODEL_DIR / "vvg16.h5"

# ResNet50: formato PyTorch .pt (torch.load state_dict)
MODEL_PATH_RESNET = MODEL_DIR / "model_ResNet50_acc_max.pt"

# Clases según el dataset Chest CT-Scan (orden alfabético como en flow_from_directory)
CLASS_NAMES = [
    "adenocarcinoma",
    "large.cell.carcinoma",
    "normal",
    "squamous.cell.carcinoma",
]

IMG_SIZE = 224

# Métricas de los modelos entrenados usadas en la documentación/vista informativa.
# No se recalculan en tiempo real, son valores obtenidos en la fase de evaluación.
MODELS_METRICS = {
    "vgg16": {
        "nombre": "VGG16",
        "archivo_esperado": str(MODEL_PATH_VGG16.name),
        "framework": "keras",
        "metrics": {
            "accuracy": 0.7762,
            "precision": 0.6038,
            "recall": 0.3048,
            "auc": 0.7508,
            "f1_score": 0.4067,
        },
    },
    "resnet": {
        "nombre": "ResNet50",
        "archivo_esperado": str(MODEL_PATH_RESNET.name),
        "framework": "pytorch",
        "metrics": {
            "accuracy": 0.597222,
            "precision": 0.725926,
            "recall": 0.631494,
            "f1_score": 0.760523,
        },
    },
}

MODELS_OBJECTIVE_TEXT = (
    "Desarrollar un sistema de clasificación de imágenes médicas mediante "
    "Deep Learning para categorizar automáticamente tomografías de tórax "
    "en 4 clases (3 tipos de cáncer y 1 estado normal)."
)
