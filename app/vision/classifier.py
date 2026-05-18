from __future__ import annotations

from pathlib import Path
from typing import Dict, Union

from PIL import Image

from app.training.train_classifier import build_tiny_glyph_classifier, load_image_tensor


class GlyphClassifier:
    def __init__(self, model_path: Union[str, Path], device_name: str = "auto") -> None:
        try:
            import torch
            from torch import nn
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch nao esta instalado. Rode `uv sync --extra dev --extra ml`."
            ) from exc

        self.torch = torch
        self.device = self._choose_device(device_name)
        checkpoint = torch.load(str(model_path), map_location=self.device)
        self.class_names = list(checkpoint["class_names"])
        self.image_size = int(checkpoint.get("image_size", 64))
        self.model = build_tiny_glyph_classifier(nn, num_classes=len(self.class_names)).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

    def classify_crop(self, image: Union[str, Path, Image.Image]) -> Dict[str, object]:
        tensor = load_image_tensor(image, self.image_size, self.torch).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            logits = self.model(tensor)
            probabilities = self.torch.softmax(logits, dim=1)[0]
            confidence, index = self.torch.max(probabilities, dim=0)
        return {
            "class_name": self.class_names[int(index.item())],
            "confidence": float(confidence.item()),
            "scores": {
                class_name: float(probabilities[class_index].item())
                for class_index, class_name in enumerate(self.class_names)
            },
        }

    def _choose_device(self, device_name: str):
        if device_name == "cpu":
            return self.torch.device("cpu")
        if device_name == "cuda":
            if not self.torch.cuda.is_available():
                raise RuntimeError("CUDA foi solicitado, mas nao esta disponivel.")
            return self.torch.device("cuda")
        return self.torch.device("cuda" if self.torch.cuda.is_available() else "cpu")
