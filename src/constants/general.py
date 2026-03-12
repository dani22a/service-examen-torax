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
