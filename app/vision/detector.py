from __future__ import annotations

from typing import List

from app.models import Detection


class TorchDetector:
    def __init__(self, model_path: str) -> None:
        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch nao esta instalado. Instale com `python -m pip install -e .[ml]`."
            ) from exc
        self.model_path = model_path

    def detect_page(self, image) -> List[Detection]:
        raise NotImplementedError("Inferencia PyTorch ainda nao foi conectada neste MVP.")
