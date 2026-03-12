"""
Clasificador de cáncer de pecho en CT-Scan.
- VGG16: modelo Keras en formato .h5
- ResNet50: modelo PyTorch en formato .pt (state_dict)
"""
import io
import logging
from typing import Optional

import numpy as np
from PIL import Image

from src.constants.general import (
    CLASS_NAMES,
    IMG_SIZE,
    MODEL_PATH_RESNET,
    MODEL_PATH_VGG16,
)

logger = logging.getLogger(__name__)


def _vgg16_preprocess(pil_img: Image.Image) -> np.ndarray:
    """Preprocesamiento VGG16: resize 224x224, rescale 1/255."""
    img_resized = pil_img.resize((IMG_SIZE, IMG_SIZE)).convert("RGB")
    img_array = np.array(img_resized, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array


def _resnet_preprocess(pil_img: Image.Image):
    """Preprocesamiento ResNet: resize 224x224, normalización ImageNet."""
    import torch
    from torchvision import transforms

    transform = transforms.Compose([
        transforms.Resize(size=(IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    img_rgb = pil_img.convert("RGB")
    tensor = transform(img_rgb)[:3, :, :].unsqueeze(0)
    return tensor


class ChestCancerClassifier:
    def __init__(self):
        self.class_names = CLASS_NAMES
        self.img_size = IMG_SIZE
        self._vgg16_model = None
        self._resnet_model = None
        self._device = "cpu"

        self._load_vgg16()
        self._load_resnet()

    def _load_vgg16(self) -> None:
        try:
            if MODEL_PATH_VGG16.exists():
                import tensorflow as tf
                from tensorflow.keras.layers import Flatten

                # Flatten que acepta lista (bug Keras 3 con Sequential+base_model)
                class FlattenListCompat(Flatten):
                    def call(self, inputs):
                        x = inputs[0] if isinstance(inputs, (list, tuple)) else inputs
                        return super().call(x)

                    def compute_output_spec(self, inputs):
                        x = inputs[0] if isinstance(inputs, (list, tuple)) else inputs
                        return super().compute_output_spec(x)

                self._vgg16_model = tf.keras.models.load_model(
                    str(MODEL_PATH_VGG16),
                    custom_objects={"Flatten": FlattenListCompat},
                    compile=False,
                )
                logger.info("Modelo VGG16 cargado correctamente")
            else:
                logger.warning(f"Modelo VGG16 no encontrado en {MODEL_PATH_VGG16}")
        except Exception as e:
            logger.error(f"Error cargando VGG16: {e}")

    def _load_resnet(self) -> None:
        try:
            if MODEL_PATH_RESNET.exists():
                import torch
                import timm

                self._device = "cuda" if torch.cuda.is_available() else "cpu"
                model = timm.create_model("resnet50", pretrained=False)
                model.fc = torch.nn.Sequential(
                    torch.nn.Linear(2048, 256),
                    torch.nn.Dropout(0.2),
                    torch.nn.ReLU(),
                    torch.nn.Linear(256, 64),
                    torch.nn.Dropout(0.2),
                    torch.nn.ReLU(),
                    torch.nn.Linear(64, 32),
                    torch.nn.Dropout(0.2),
                    torch.nn.ReLU(),
                    torch.nn.Linear(32, 4),
                    torch.nn.Softmax(dim=1),
                )
                state_dict = torch.load(
                    MODEL_PATH_RESNET,
                    map_location=self._device,
                )
                model.load_state_dict(state_dict)
                model.eval()
                self._resnet_model = model.to(self._device)
                logger.info("Modelo ResNet50 cargado correctamente")
            else:
                logger.warning(f"Modelo ResNet no encontrado en {MODEL_PATH_RESNET}")
        except Exception as e:
            logger.error(f"Error cargando ResNet: {e}")

    def _predict_vgg16(self, pil_img: Image.Image) -> Optional[dict]:
        if self._vgg16_model is None:
            return None

        img_array = _vgg16_preprocess(pil_img)
        predictions = self._vgg16_model.predict(img_array, verbose=0)
        predicted_class = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][predicted_class])

        return {
            "modelo": "vgg16",
            "clase_predicha": self.class_names[predicted_class],
            "confianza": confidence,
            "todas_predicciones": {
                self.class_names[i]: float(predictions[0][i])
                for i in range(len(self.class_names))
            },
        }

    def _predict_resnet(self, pil_img: Image.Image) -> Optional[dict]:
        if self._resnet_model is None:
            return None

        import torch

        tensor = _resnet_preprocess(pil_img)
        if self._device == "cuda":
            tensor = tensor.cuda()

        with torch.no_grad():
            self._resnet_model.eval()
            pred = self._resnet_model(tensor)

        idx = torch.argmax(pred)

        predicted_class = int(idx.item())
        confidence = float(pred[0][idx].item())

        return {
            "modelo": "resnet",
            "clase_predicha": self.class_names[predicted_class],
            "confianza": confidence,
            "todas_predicciones": {
                self.class_names[i]: float(pred[0][i].item())
                for i in range(len(self.class_names))
            },
        }

    def predict_vgg16_bytes(self, img_bytes: bytes) -> dict:
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        result = self._predict_vgg16(pil_img)
        if result is None:
            raise RuntimeError("Modelo VGG16 no disponible")
        return result

    def predict_resnet_bytes(self, img_bytes: bytes) -> dict:
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        result = self._predict_resnet(pil_img)
        if result is None:
            raise RuntimeError("Modelo ResNet no disponible")
        return result

    def predict_all_models_bytes(self, img_bytes: bytes) -> dict:
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        resultados = {}
        if self._vgg16_model:
            vgg_result = self._predict_vgg16(pil_img)
            if vgg_result:
                resultados["vgg16"] = vgg_result
        if self._resnet_model:
            resnet_result = self._predict_resnet(pil_img)
            if resnet_result:
                resultados["resnet"] = resnet_result

        if not resultados:
            raise RuntimeError("Ningún modelo está disponible")

        clases = [r["clase_predicha"] for r in resultados.values()]
        confianzas = {name: r["confianza"] for name, r in resultados.items()}
        modelo_mas_confiado = max(confianzas, key=confianzas.get)
        consenso = len(set(clases)) == 1

        return {
            "resultados": resultados,
            "resumen_comparativo": {
                "consenso": consenso,
                "clase_consenso": clases[0] if consenso else None,
                "modelo_mas_confiado": modelo_mas_confiado,
                "confianza_maxima": confianzas[modelo_mas_confiado],
            },
        }

    def predict_bytes(self, img_bytes: bytes, model_name: str = "vgg16") -> dict:
        """Predicción con un modelo específico."""
        if model_name == "vgg16":
            return self.predict_vgg16_bytes(img_bytes)
        if model_name == "resnet":
            return self.predict_resnet_bytes(img_bytes)
        raise ValueError(f"Modelo no soportado: {model_name}. Use 'vgg16' o 'resnet'")

    @property
    def modelos_disponibles(self) -> list[str]:
        disponibles = []
        if self._vgg16_model:
            disponibles.append("vgg16")
        if self._resnet_model:
            disponibles.append("resnet")
        return disponibles


classifier = ChestCancerClassifier()
